import { execFile } from 'node:child_process';
import { promisify } from 'node:util';

const exec = promisify(execFile);
const gpuCacheMs = 30_000;
const defaultPython = '/home/fzg/miniconda3/envs/model/bin/python';

interface GpuTelemetry {
  available: boolean;
  deviceName: string | null;
  vramUsedGb: number | null;
  vramTotalGb: number | null;
  torchVersion: string | null;
}

const gpuProbe = `
import json
import torch

info = dict(available=False, deviceName=None, vramUsedGb=None, vramTotalGb=None,
            torchVersion=str(torch.__version__))
try:
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        free, total = torch.cuda.mem_get_info(0)
        info.update(available=True, deviceName=name, vramUsedGb=(total-free)/1024**3,
                    vramTotalGb=total/1024**3)
except Exception:
    pass
print(json.dumps(info))
`;

async function probeGpu(python: string): Promise<GpuTelemetry> {
  try {
    const { stdout } = await exec(python, ['-c', gpuProbe], { timeout: 10_000, killSignal: 'SIGKILL' });
    return JSON.parse(stdout) as GpuTelemetry;
  } catch {
    return { available: false, deviceName: null, vramUsedGb: null, vramTotalGb: null, torchVersion: null };
  }
}

async function gitTelemetry(cwd: string) {
  const options = { cwd, timeout: 3_000, killSignal: 'SIGKILL' as const,
    env: { ...process.env, GIT_OPTIONAL_LOCKS: '0' } };
  const [head, status] = await Promise.allSettled([
    exec('git', ['rev-parse', '--abbrev-ref', 'HEAD'], options),
    exec('git', ['status', '--porcelain'], options),
  ]);
  if (head.status === 'rejected' && status.status === 'rejected') return { branch: null, dirty: false };
  // An unborn branch has a symbolic HEAD but no commit for rev-parse to resolve.
  const ref = head.status === 'fulfilled' ? head.value :
    await exec('git', ['symbolic-ref', '--short', 'HEAD'], options).catch(() => undefined);
  return { branch: ref?.stdout.trim() || null, dirty: status.status === 'fulfilled' && Boolean(status.value.stdout.trim()) };
}

export function createSystemTelemetry() {
  let cached: { python: string; expiresAt: number; result: Promise<GpuTelemetry> } | undefined;
  return async (cwd: string) => {
    const python = process.env.TENSORLOOM_PYTHON || defaultPython;
    if (cached?.python !== python || Date.now() >= cached.expiresAt) {
      const entry = { python, expiresAt: Infinity, result: probeGpu(python) };
      cached = entry;
      void entry.result.then(() => { entry.expiresAt = Date.now() + gpuCacheMs; });
    }
    const [git, gpu] = await Promise.all([gitTelemetry(cwd), cached.result]);
    const command = process.env.TENSORLOOM_AGENT_CMD || null;
    return { git, gpu, agent: { configured: Boolean(command), command } };
  };
}
