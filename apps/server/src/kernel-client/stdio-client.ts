import { spawn, type ChildProcess, type SpawnOptions } from 'node:child_process';
import { delimiter, join } from 'node:path';
import { createInterface } from 'node:readline';
import { validator, type GraphDiff, type GraphIR, type KernelRequest, type Manifest } from '@tensorloom/protocol';

const validateRpc = validator('kernel-rpc');
const validateManifest = validator('manifest');
const validateGraph = validator('graph-ir');
const validateDiff = validator('graph-diff');
type WithoutEnvelope<R> = R extends KernelRequest ? Omit<R, 'jsonrpc' | 'id'> : never;
type Request = WithoutEnvelope<Exclude<KernelRequest, { method: 'diff_graphs' }>>
  | { method: 'diff_graphs'; params: { base: GraphIR; target: GraphIR } };
type Pending = { resolve: (value: unknown) => void; reject: (error: Error) => void; timer: NodeJS.Timeout };

export interface KernelClient {
  ping(): Promise<{ status: 'ok' }>;
  loadManifest(path: string): Promise<Manifest>;
  analyzeModel(path: string, viewId?: string): Promise<GraphIR>;
  diffGraphs(base: GraphIR, target: GraphIR): Promise<GraphDiff>;
  profileModel(path: string, options?: { device?: 'auto' | 'cpu' | 'cuda' | 'cuda:0'; warmup?: number; steps?: number }): Promise<ProfileResult>;
  close(): void;
}

export interface ProfileMetrics {
  forward_ms: number;
  backward_ms: number;
  memory_mb: number;
  grad_norm: number;
  module_definition_id?: string;
}

export interface ProfileResult {
  device: 'cpu' | 'cuda:0';
  torch_version: string;
  total_forward_ms: number;
  peak_memory_mb: number;
  modules: Record<string, ProfileMetrics>;
  call_occurrences: Record<string, ProfileMetrics & { module_definition_id: string }>;
}

export class KernelRpcError extends Error {
  constructor(readonly code: number, message: string, readonly data: unknown) {
    super(message);
  }
}

export class LocalStdioKernelClient implements KernelClient {
  private child?: ChildProcess;
  private nextId = 0;
  private pending = new Map<number, Pending>();
  private closed = false;
  private fingerprint?: GraphIR['runtime_fingerprint'];

  constructor(private readonly workspaceRoot: string) {}

  async ping(): Promise<{ status: 'ok' }> {
    const result = await this.request({ method: 'ping' });
    if (typeof result === 'object' && result !== null && 'status' in result && result.status === 'ok') {
      return { status: 'ok' };
    }
    throw new Error('Expected a kernel ping result');
  }

  async runtimeFingerprint() {
    if (!this.fingerprint) await this.ping();
    return this.fingerprint;
  }

  async loadManifest(manifestPath: string): Promise<Manifest> {
    const result = await this.request({ method: 'load_manifest', params: { manifest_path: manifestPath } });
    if (!validateManifest(result)) throw new Error('Expected a kernel manifest result');
    return result;
  }

  async analyzeModel(manifestPath: string, viewId?: string) {
    const result = await this.request({ method: 'analyze_model', params: {
      manifest_path: manifestPath, ...(viewId === undefined ? {} : { view_id: viewId }),
    } });
    if (!validateGraph(result)) throw new Error('Expected a kernel GraphIR result');
    return result;
  }

  async diffGraphs(base: GraphIR, target: GraphIR): Promise<GraphDiff> {
    const result = await this.request({ method: 'diff_graphs', params: { base, target } });
    if (!validateDiff(result)) throw new Error('Expected a kernel graph diff result');
    return result;
  }

  async profileModel(manifestPath: string, options: { device?: 'auto' | 'cpu' | 'cuda' | 'cuda:0'; warmup?: number; steps?: number } = {}) {
    const result = await this.request({ method: 'profile_model', params: { manifest_path: manifestPath, ...options } });
    if (typeof result !== 'object' || result === null || !('device' in result) || !('modules' in result)) {
      throw new Error('Expected a kernel profile result');
    }
    return result as ProfileResult;
  }

  close() {
    this.closed = true;
    if (this.child) this.stop(this.child, new Error('Kernel client closed'));
  }

  private stop(child: ChildProcess, error: Error) {
    if (this.child !== child) return;
    this.child = undefined;
    this.fingerprint = undefined;
    for (const pending of this.pending.values()) {
      clearTimeout(pending.timer);
      pending.reject(error);
    }
    this.pending.clear();
    child.kill();
  }

  protected spawnKernel(): { command: string; args: string[]; options: SpawnOptions } {
    const python = process.env.TENSORLOOM_PYTHON || '/home/fzg/miniconda3/envs/model/bin/python';
    const pythonPath = [join(this.workspaceRoot, 'kernel', 'src'), process.env.PYTHONPATH].filter(Boolean).join(delimiter);
    return { command: python, args: ['-m', 'tensorloom_kernel', '--runtime-fingerprint'], options: {
      cwd: this.workspaceRoot,
      env: { ...process.env, PYTHONPATH: pythonPath },
      stdio: ['pipe', 'pipe', 'inherit'],
    } };
  }

  protected start() {
    const { command, args, options } = this.spawnKernel();
    const child = spawn(command, args, options);
    this.child = child;
    child.on('error', (error) => this.stop(child, error));
    child.stdin!.on('error', (error) => this.stop(child, error));
    child.stdout!.on('error', (error) => this.stop(child, error));
    child.on('close', (code, signal) => this.stop(child, new Error(`Kernel exited (${code ?? signal})`)));
    let awaitingFingerprint = args.includes('--runtime-fingerprint');
    createInterface({ input: child.stdout!, crlfDelay: Infinity }).on('line', (line) => {
      if (this.child !== child) return;
      try {
        const response: unknown = JSON.parse(line);
        if (awaitingFingerprint) {
          if (typeof response !== 'object' || response === null ||
              !('python' in response) || typeof response.python !== 'string' ||
              !('torch' in response) || typeof response.torch !== 'string' ||
              !('capture_backend' in response) || typeof response.capture_backend !== 'string') {
            throw new Error('Invalid kernel runtime fingerprint');
          }
          this.fingerprint = response as GraphIR['runtime_fingerprint'];
          awaitingFingerprint = false;
          return;
        }
        if (!validateRpc(response) || 'method' in response || typeof response.id !== 'number') {
          throw new Error('Invalid kernel JSON-RPC response');
        }
        const pending = this.pending.get(response.id);
        if (!pending) throw new Error(`Unexpected kernel request ID ${response.id}`);
        this.pending.delete(response.id);
        clearTimeout(pending.timer);
        if ('error' in response) {
          pending.reject(new KernelRpcError(response.error.code, response.error.message, response.error.data));
        } else {
          pending.resolve(response.result);
        }
      } catch (error) {
        this.stop(child, error instanceof Error ? error : new Error(String(error)));
      }
    });
    return child;
  }

  private async request(request: Request): Promise<unknown> {
    if (this.closed) throw new Error('Kernel client closed');
    const id = ++this.nextId;
    const message = { jsonrpc: '2.0', id, ...request };
    if (!validateRpc(message)) throw new Error('Invalid kernel JSON-RPC request');
    const child = this.child ?? this.start();
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => this.stop(child, new Error(`Kernel request timed out: ${request.method}`)), 120_000);
      this.pending.set(id, { resolve, reject, timer });
      child.stdin!.write(`${JSON.stringify(message)}\n`, (error) => {
        if (error) this.stop(child, error);
      });
    });
  }
}
