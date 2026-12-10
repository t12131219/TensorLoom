import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { CoordinatorError } from './error.js';
import type { PatchIntent, patchTargets } from './intent.js';
import type { SourceFiles } from './source.js';

const script = fileURLToPath(new URL('../../src/coordinator/local-patcher.py', import.meta.url));

export async function planLocalPatch(
  intent: PatchIntent, targets: ReturnType<typeof patchTargets>, files: SourceFiles, baseFiles: SourceFiles,
): Promise<SourceFiles> {
  const python = process.env.TENSORLOOM_PYTHON || '/home/fzg/miniconda3/envs/model/bin/python';
  const result = await new Promise<string>((resolve, reject) => {
    const child = spawn(python, [script], { stdio: ['pipe', 'pipe', 'pipe'], timeout: 30_000 });
    let output = '';
    let diagnostics = '';
    child.stdout.setEncoding('utf8').on('data', (chunk) => { output += chunk; });
    child.stderr.setEncoding('utf8').on('data', (chunk) => { diagnostics += chunk; });
    child.once('error', reject);
    child.stdin.on('error', reject);
    child.once('close', (code) => {
      if (code === 0) resolve(output);
      else reject(new Error(`Local patch planner failed (${code}): ${diagnostics.trim()}`));
    });
    child.stdin.end(JSON.stringify({ targets, files, baseFiles, operations: intent.staging_ops }));
  });
  const response: { files: SourceFiles } | { error: string; code: string } = JSON.parse(result);
  if ('error' in response) throw new CoordinatorError(response.code === 'STALE_AST_HASH' ? 409 : 422, response.code, response.error);
  return response.files;
}
