import { spawn } from 'node:child_process';
import type { Session } from '../session/store.js';
import { CoordinatorError } from './error.js';

export function autofixRequest(input: unknown) {
  if (!input || typeof input !== 'object' || Array.isArray(input)) {
    throw new CoordinatorError(400, 'INVALID_AUTOFIX', 'Expected an Auto-Fix request object');
  }
  const { message, edgeId, nodeId, maxRetries = 2 } = input as Record<string, unknown>;
  if (typeof message !== 'string' || !message.trim() ||
      (edgeId !== undefined && (typeof edgeId !== 'string' || !edgeId.trim())) ||
      (nodeId !== undefined && (typeof nodeId !== 'string' || !nodeId.trim())) ||
      typeof maxRetries !== 'number' || !Number.isInteger(maxRetries) || maxRetries < 1) {
    throw new CoordinatorError(400, 'INVALID_AUTOFIX', 'Expected a message, optional edgeId and nodeId strings, and a positive integer maxRetries');
  }
  return { message, edgeId, nodeId, maxRetries: Math.min(maxRetries, 3) };
}

export function autofixPrompt(session: Session, { edgeId, nodeId, message }: ReturnType<typeof autofixRequest>) {
  return {
    task: 'Fix the reported model issue. Edit Python model sources or the model manifest within sourceRoot. Use previousError to address verification failures.',
    manifestPath: session.manifestPath,
    sessionId: session.sessionId,
    baseRevision: session.revision,
    edgeId,
    nodeId,
    message,
  };
}

interface AgentPayload {
  manifestPath: string;
  sourceRoot: string;
  prompt: ReturnType<typeof autofixPrompt>;
  attempt: number;
  previousError: string | null;
}

export function runAutofixAgent(command: string, payload: AgentPayload) {
  return new Promise<void>((resolve, reject) => {
    // Only the server-configured command goes through the shell. Request data goes over stdin.
    const child = spawn(command, { cwd: payload.sourceRoot, shell: true, detached: true,
      stdio: ['pipe', 'ignore', 'pipe'] });
    let stderr = '';
    let failure: Error | undefined;
    const killGroup = () => {
      if (child.pid === undefined) return;
      try { process.kill(-child.pid, 'SIGKILL'); }
      catch (error) {
        if ((error as NodeJS.ErrnoException).code !== 'ESRCH') failure ??= error as Error;
      }
    };
    const timer = setTimeout(() => {
      failure = new Error('Auto-Fix agent timed out');
      killGroup();
    }, 120_000);
    child.stderr.setEncoding('utf8').on('data', (chunk: string) => { stderr = (stderr + chunk).slice(-8192); });
    child.on('error', (error) => { failure ??= error; });
    child.stdin.on('error', (error) => { failure ??= error; });
    child.on('exit', killGroup);
    child.on('close', (code, signal) => {
      clearTimeout(timer);
      if (failure) reject(failure);
      else if (code === 0) resolve();
      else reject(new Error(`Auto-Fix agent exited (${code ?? signal})${stderr.trim() ? `: ${stderr.trim()}` : ''}`));
    });
    child.stdin.end(`${JSON.stringify(payload)}\n`);
  });
}
