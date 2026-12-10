import { type SpawnOptions } from 'node:child_process';
import { LocalStdioKernelClient } from './stdio-client.js';
import type { Manifest } from '@tensorloom/protocol';

export interface SshStdioKernelClientOptions {
  sshHost: string;
  sshPort?: number;
  remotePython?: string;
  remoteCwd?: string;
  sshCommand?: string;
}

function shellQuote(value: string, name: string) {
  if (!value || /[\x00-\x1f\x7f]/.test(value)) throw new Error(`Invalid ${name}`);
  return `'${value.replaceAll("'", "'\\''")}'`;
}

export class SshStdioKernelClient extends LocalStdioKernelClient {
  constructor(workspaceRoot: string, private readonly options: SshStdioKernelClientOptions) {
    super(workspaceRoot);
  }

  protected override spawnKernel(): { command: string; args: string[]; options: SpawnOptions } {
    shellQuote(this.options.sshHost, 'ssh host');
    const python = shellQuote(this.options.remotePython ?? 'python', 'remote Python');
    const cwd = this.options.remoteCwd ? `cd ${shellQuote(this.options.remoteCwd, 'remote cwd')} && ` : '';
    const remoteCmd = `${cwd}${python} -m tensorloom_kernel`;
    const command = this.options.sshCommand ?? process.env.TENSORLOOM_SSH_CMD ?? 'ssh';
    const args = this.options.sshCommand || process.env.TENSORLOOM_SSH_CMD
      ? [this.options.sshHost, remoteCmd]
      : ['-T', '-o', 'BatchMode=yes', ...(this.options.sshPort ? ['-p', String(this.options.sshPort)] : []), this.options.sshHost, remoteCmd];
    return { command, args,
      options: { stdio: ['pipe', 'pipe', 'inherit'] } };
  }
}

export function createKernelClientForManifest(manifest: Manifest, workspaceRoot: string) {
  const host = manifest.env?.ssh_host;
  return host ? new SshStdioKernelClient(workspaceRoot, { sshHost: host, remotePython: manifest.env?.python })
    : new LocalStdioKernelClient(workspaceRoot);
}
