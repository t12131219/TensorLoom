const assert = require('node:assert/strict');
const { execFileSync } = require('node:child_process');
const { cp, mkdtemp, readFile, rm, writeFile } = require('node:fs/promises');
const { tmpdir } = require('node:os');
const { join, resolve } = require('node:path');
const { test } = require('node:test');

const root = resolve(__dirname, '../../..');

async function setup(t) {
  const { createApp } = await import('../dist/api/app.js');
  const { SqliteSessionStore } = await import('../dist/session/sqlite-store.js');
  const directory = await mkdtemp(join(tmpdir(), 'tensorloom-v2-'));
  const sourceRoot = join(directory, 'fixture');
  const manifestPath = join(sourceRoot, 'model_graph.yaml');
  const source = join(sourceRoot, 'model.py');
  const store = new SqliteSessionStore(':memory:');
  const app = createApp({ store });
  const oldCommand = process.env.TENSORLOOM_AGENT_CMD;
  delete process.env.TENSORLOOM_AGENT_CMD;
  t.after(async () => {
    if (oldCommand === undefined) delete process.env.TENSORLOOM_AGENT_CMD;
    else process.env.TENSORLOOM_AGENT_CMD = oldCommand;
    await app.close();
    await rm(directory, { recursive: true, force: true });
  });
  await cp(join(root, 'fixtures/models/tiny_conv_net'), sourceRoot, { recursive: true });
  const response = await app.inject({ method: 'POST', url: '/api/sessions', payload: { manifestPath } });
  assert.equal(response.statusCode, 201, response.body);
  const session = response.json();
  const url = `/api/sessions/${session.sessionId}`;
  const autofix = (payload) => app.inject({ method: 'POST', url: `${url}/autofix`, payload });
  const shim = async (script) => {
    const path = join(directory, 'agent');
    await writeFile(path, `#!${process.execPath}\n${script}`, { mode: 0o700 });
    process.env.TENSORLOOM_AGENT_CMD = path;
    return path;
  };
  return { app, store, sourceRoot, manifestPath, source, session, url, autofix, shim };
}

test('telemetry reports session Git status, host PyTorch/CUDA, and agent configuration', async (t) => {
  const { app, sourceRoot, session, shim } = await setup(t);
  const url = `/api/telemetry?sessionId=${session.sessionId}`;
  const first = await app.inject(url);
  assert.equal(first.statusCode, 200, first.body);
  const { git, gpu, agent } = first.json();
  assert.deepEqual(git, { branch: null, dirty: false });
  assert.deepEqual(agent, { configured: false, command: null });
  const python = process.env.TENSORLOOM_PYTHON || '/home/fzg/miniconda3/envs/model/bin/python';
  const host = JSON.parse(execFileSync(python, ['-c',
    'import json, torch; print(json.dumps([str(torch.__version__), torch.cuda.is_available()]))'], { encoding: 'utf8' }));
  assert.equal(gpu.torchVersion, host[0]);
  assert.equal(gpu.available, host[1]);
  if (gpu.available) {
    assert.equal(typeof gpu.deviceName, 'string');
    assert.ok(gpu.vramUsedGb >= 0 && gpu.vramUsedGb <= gpu.vramTotalGb);
    assert.ok(gpu.vramTotalGb > 0);
  } else {
    assert.equal(gpu.deviceName, null);
    assert.equal(gpu.vramUsedGb, null);
    assert.equal(gpu.vramTotalGb, null);
  }
  execFileSync('git', ['init', '--quiet', '--initial-branch=telemetry-test'], { cwd: sourceRoot });
  execFileSync('git', ['-c', 'user.name=Telemetry Test', '-c', 'user.email=test@example.invalid',
    'commit', '--quiet', '--allow-empty', '-m', 'Initial commit'], { cwd: sourceRoot });
  const command = await shim('');
  const second = (await app.inject(url)).json();
  assert.deepEqual(second.git, { branch: 'telemetry-test', dirty: true });
  assert.deepEqual(second.gpu, gpu);
  assert.deepEqual(second.agent, { configured: true, command });
  const workspace = await app.inject('/api/telemetry');
  assert.equal(workspace.statusCode, 200, workspace.body);
  assert.equal((await app.inject('/api/telemetry?sessionId=unknown')).statusCode, 404);
});

test('Auto-Fix returns a structured prompt without editing when no agent is configured', async (t) => {
  const { autofix, manifestPath, session, source } = await setup(t);
  const original = await readFile(source);
  const request = { edgeId: 'edge-1', nodeId: 'node-1', message: 'Fix the convolution' };
  const response = await autofix(request);
  assert.equal(response.statusCode, 200, response.body);
  const { status, prompt, sessionId } = response.json();
  assert.equal(status, 'prompt_ready');
  assert.equal(sessionId, session.sessionId);
  const { task, ...fields } = prompt;
  assert.equal(typeof task, 'string');
  assert.deepEqual(fields, { manifestPath, sessionId, baseRevision: 1, ...request });
  assert.equal((await autofix({ ...request, maxRetries: 0 })).statusCode, 400);
  assert.deepEqual(await readFile(source), original);
});

test('Auto-Fix retries a FakeTensor failure, broadcasts the candidate, and rolls back byte-for-byte', async (t) => {
  const { app, store, session, manifestPath, source, sourceRoot, url, autofix, shim } = await setup(t);
  const original = await readFile(source);
  await shim(`
const assert = require('node:assert/strict');
const { readFileSync, writeFileSync } = require('node:fs');
const payload = JSON.parse(readFileSync(0, 'utf8'));
assert.equal(process.cwd(), payload.sourceRoot);
assert.equal(payload.manifestPath, ${JSON.stringify(manifestPath)});
assert.equal(payload.prompt.sessionId, ${JSON.stringify(session.sessionId)});
assert.equal(payload.prompt.baseRevision, 1);
const model = readFileSync('model.py', 'utf8');
if (payload.attempt === 1) {
  assert.equal(payload.previousError, null);
  writeFileSync('model.py', model.replace('kernel_size=3', 'kernel_size=100'));
} else {
  assert.equal(payload.attempt, 2);
  assert.match(payload.previousError, /capture failed/i);
  assert.match(model, /kernel_size=100/);
  writeFileSync('model.py', model.replace('kernel_size=100', 'kernel_size=5'));
}
`);
  const address = await app.listen({ host: '127.0.0.1', port: 0 });
  const socket = new WebSocket(address.replace(/^http/, 'ws') + `${url}/ws`);
  const events = [];
  socket.addEventListener('message', (event) => events.push(JSON.parse(event.data)));
  const waitFor = async (type) => {
    for (let check = 0; check < 100; check++) {
      const event = events.find((event) => event.type === type);
      if (event) return event;
      await new Promise((resolve) => setTimeout(resolve, 25));
    }
    assert.fail(`Missing WebSocket event ${type}`);
  };
  try {
    await waitFor('snapshot');
    const response = await autofix({ message: 'Use a 5x5 convolution' });
    assert.equal(response.statusCode, 200, response.body);
    const { status, revision, candidate } = response.json();
    assert.equal(status, 'verified');
    assert.equal(revision, 2);
    assert.equal(candidate.revision, revision);
    assert.equal(candidate.verification.status, 'passed');
    assert.match(candidate.graphIr.runtime_fingerprint.capture_backend, /^FakeTensorMode\/meta\/[a-f0-9]{64}$/);
    assert.ok(candidate.graphDiff.summary.modified > 0);
    assert.ok(candidate.sourceDiff[0].hunks.some(({ lines }) =>
      lines.some(({ kind, text }) => kind === 'add' && text.includes('kernel_size=5'))));
    assert.deepEqual((await waitFor('diff_ready')).payload, candidate);
    assert.equal(store.getRollbackSnapshot(session.sessionId, revision)['model.py'], original.toString());
    const rollback = await app.inject({ method: 'POST', url: `${url}/rollback` });
    assert.equal(rollback.statusCode, 200, rollback.body);
    assert.equal(rollback.json().revision, 1);
    assert.deepEqual(await readFile(source), original);

    await shim(`
const { readFileSync, unlinkSync, writeFileSync } = require('node:fs');
const { attempt } = JSON.parse(readFileSync(0, 'utf8'));
if (attempt === 1) unlinkSync('model_graph.yaml');
writeFileSync('model.py', Buffer.from([0xff]));
writeFileSync('added.py', String(attempt));
throw new Error('agent failure on attempt ' + attempt);
`);
    const originalManifest = await readFile(manifestPath);
    const failure = await autofix({ message: 'Cannot be fixed', maxRetries: 10 });
    assert.equal(failure.statusCode, 422, failure.body);
    assert.equal(failure.json().status, 'failed');
    assert.match(failure.json().error, /agent failure on attempt 3/);
    assert.equal(failure.json().restored, true);
    assert.deepEqual(await readFile(source), original);
    assert.deepEqual(await readFile(manifestPath), originalManifest);
    await assert.rejects(readFile(join(sourceRoot, 'added.py')), { code: 'ENOENT' });
    assert.equal((await app.inject(`${url}/snapshot`)).json().revision, 1);
  } finally {
    socket.close();
  }
});


test('Auto-Fix retries zero-exit attempts without source changes and publishes no candidate', async (t) => {
  const { autofix, session, shim, source, sourceRoot, store } = await setup(t);
  const original = await readFile(source);
  await shim(`
const { readFileSync, writeFileSync } = require('node:fs');
const { attempt, previousError } = JSON.parse(readFileSync(0, 'utf8'));
writeFileSync('feedback.json', JSON.stringify({ attempt, previousError }));
`);
  const response = await autofix({ message: 'Fix the model', maxRetries: 2 });
  assert.equal(response.statusCode, 422, response.body);
  assert.equal(response.json().status, 'failed');
  assert.match(response.json().error, /^NO_SOURCE_CHANGES/);
  const feedback = JSON.parse(await readFile(join(sourceRoot, 'feedback.json'), 'utf8'));
  assert.equal(feedback.attempt, 2);
  assert.match(feedback.previousError, /^NO_SOURCE_CHANGES/);
  assert.deepEqual(await readFile(source), original);
  assert.deepEqual(store.listRevisions(session.sessionId).map(({ revision }) => revision), [1]);
});
