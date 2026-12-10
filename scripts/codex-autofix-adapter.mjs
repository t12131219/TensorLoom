#!/usr/bin/env node
/**
 * TensorLoom Auto-Fix Adapter for local OpenAI Codex CLI (`codex exec`).
 * Set TENSORLOOM_AGENT_CMD="node /home/fzg/Projects/VisualProgram/scripts/codex-autofix-adapter.mjs"
 * to enable 1-click AI-driven surgical code fixes with FakeTensor retry verification.
 */
import { spawnSync } from 'node:child_process';
import { readFileSync } from 'node:fs';

const raw = readFileSync(0, 'utf8').trim();
if (!raw) {
  console.error('Expected JSON autofix payload on stdin');
  process.exit(2);
}

const payload = JSON.parse(raw);
const { manifestPath, sourceRoot, prompt, attempt = 1, previousError } = payload;

const codexBin = process.env.TENSORLOOM_CODEX_BIN || 'codex';
const model = process.env.TENSORLOOM_CODEX_MODEL || 'gpt-6.2-sol';
const effort = process.env.TENSORLOOM_CODEX_EFFORT || 'low';

const instructions = [
  prompt,
  '',
  `Manifest: ${manifestPath}`,
  `Attempt: ${attempt}`,
  previousError ? `Previous FakeTensor verification error to fix:\n${previousError}` : '',
  'Constraints: Make the minimal surgical edit to the PyTorch source files in this workspace so FakeTensor verification succeeds. Do not delete unrelated files or break existing model interfaces.',
]
  .filter(Boolean)
  .join('\n');

if (process.env.TENSORLOOM_ADAPTER_DRY_RUN === '1') {
  console.log(JSON.stringify({ ok: true, codexBin, model, effort, sourceRoot, attempt }));
  process.exit(0);
}

const result = spawnSync(
  codexBin,
  [
    'exec',
    '--model',
    model,
    '-c',
    `model_reasoning_effort="${effort}"`,
    '--sandbox',
    'workspace-write',
    '--cd',
    sourceRoot,
    instructions,
  ],
  { stdio: 'inherit', env: process.env },
);

process.exit(result.status ?? 1);
