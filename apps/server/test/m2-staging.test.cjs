const assert = require('node:assert/strict');
const { randomUUID } = require('node:crypto');
const { cp, mkdtemp, readFile, rm, writeFile } = require('node:fs/promises');
const { tmpdir } = require('node:os');
const { join, resolve } = require('node:path');
const { test } = require('node:test');
const { Client } = require('@modelcontextprotocol/sdk/client/index.js');
const { StdioClientTransport } = require('@modelcontextprotocol/sdk/client/stdio.js');

const root = resolve(__dirname, '../../..');

async function setup(t, persisted = false) {
  const { createApp } = await import('../dist/api/app.js');
  const { SqliteSessionStore } = await import('../dist/session/sqlite-store.js');
  const directory = await mkdtemp(join(tmpdir(), 'tensorloom-m2-'));
  const fixture = join(directory, 'fixture');
  await cp(join(root, 'fixtures/models/tiny_conv_net'), fixture, { recursive: true });
  const manifestPath = join(fixture, 'model_graph.yaml');
  const source = join(fixture, 'model.py');
  const db = persisted ? join(directory, 'state.db') : ':memory:';
  const app = createApp({ store: new SqliteSessionStore(db) });
  t.after(async () => {
    await app.close();
    await rm(directory, { recursive: true, force: true });
  });
  return { app, db, manifestPath, source };
}

async function createSession(app, manifestPath) {
  const response = await app.inject({ method: 'POST', url: '/api/sessions', payload: { manifestPath } });
  assert.equal(response.statusCode, 201, response.body);
  return response.json();
}

function intentFor(session, value, key = 'out_channels') {
  const def = session.graphIr.module_definitions.find((item) => item.kind === 'Conv2d');
  const call = session.graphIr.call_occurrences.find((item) => item.module_definition_id === def.id);
  return {
    intent_id: randomUUID(), base_revision: String(session.revision), source_digest: session.sourceDigest,
    mode: 'edit_existing', staging_ops: [{ op: 'set_init_kwarg', node_id: call.id, key, value, expected_ast_hash: call.ast_hash }],
    frontend_shape_warnings: [], verify_with: ['analyze_model', 'diff_graphs'],
  };
}

async function waitFor(events, predicate) {
  for (let i = 0; i < 100; i++) {
    const event = events.find(predicate);
    if (event) return event;
    await new Promise((resolve) => setTimeout(resolve, 25));
  }
  assert.fail(`Event missing. Received ${events.map((event) => event.type).join(', ')}`);
}

async function subscribe(t, app, url) {
  const address = await app.listen({ host: '127.0.0.1', port: 0 });
  const socket = new WebSocket(address.replace(/^http/, 'ws') + url);
  const events = [];
  socket.addEventListener('message', (event) => events.push(JSON.parse(event.data)));
  t.after(() => socket.close());
  await waitFor(events, (event) => event.type === 'snapshot');
  return events;
}

test('SQLite persists session, revisions, staging, and rollback through reopen', async (t) => {
  const { app, db, manifestPath, source } = await setup(t, true);
  const { SqliteSessionStore } = await import('../dist/session/sqlite-store.js');
  const session = await createSession(app, manifestPath);
  const url = `/api/sessions/${session.sessionId}`;
  const intent = intentFor(session, 16);
  const original = await readFile(source, 'utf8');
  assert.equal((await app.inject({ method: 'PUT', url: `${url}/staging`, payload: intent })).statusCode, 200);
  const result = await app.inject({ method: 'POST', url: `${url}/apply` });
  assert.equal(result.statusCode, 200, result.body);
  await app.close();
  const reopened = new SqliteSessionStore(db);
  try {
    assert.equal(reopened.getSession(session.sessionId).revision, 2);
    assert.deepEqual(reopened.listRevisions(session.sessionId).map((revision) => revision.revision), [1, 2]);
    assert.deepEqual(reopened.getRevision(session.sessionId, 2).graphDiff, result.json().graphDiff);
    assert.equal(reopened.getLatestStagingBatch(session.sessionId).status, 'verified');
    assert.deepEqual(reopened.getStagingBatch(intent.intent_id).intent, intent);
    assert.equal(reopened.getRollbackSnapshot(session.sessionId, 2)['model.py'], original);
  } finally {
    reopened.close();
  }
});

test('POST sessions refreshes stale sources and old kernel captures in SQLite', async (t) => {
  const { DatabaseSync } = require('node:sqlite');
  const { app, db, manifestPath, source } = await setup(t, true);
  const first = await createSession(app, manifestPath);
  assert.deepEqual(await createSession(app, manifestPath), first);
  const original = await readFile(source, 'utf8');
  await writeFile(source, original.replace('kernel_size=3', 'kernel_size=5'));
  const refreshed = await createSession(app, manifestPath);
  assert.equal(refreshed.sessionId, first.sessionId);
  assert.equal(refreshed.revision, 2);
  assert.equal(refreshed.verification.status, 'approved');
  assert.notEqual(refreshed.sourceDigest, first.sourceDigest);
  assert.notEqual(refreshed.graphIr.ir_hash, first.graphIr.ir_hash);
  assert.deepEqual(refreshed.graphIr.call_occurrences[0].outputs[0].shape, [1, 4, 6, 6]);

  const old = structuredClone(refreshed.graphIr);
  old.runtime_fingerprint.capture_backend = 'FakeTensorMode/meta';
  old.ir_hash = 'a'.repeat(64);
  const writer = new DatabaseSync(db);
  try {
    writer.prepare('UPDATE revisions SET ir_hash = ?, graph_ir_json = ? WHERE session_id = ? AND revision = ?')
      .run(old.ir_hash, JSON.stringify(old), refreshed.sessionId, refreshed.revision);
  } finally {
    writer.close();
  }
  const recaptured = await createSession(app, manifestPath);
  assert.equal(recaptured.revision, 3);
  assert.equal(recaptured.verification.status, 'approved');
  assert.equal(recaptured.sourceDigest, refreshed.sourceDigest);
  assert.deepEqual(recaptured.graphIr, refreshed.graphIr);

  const url = `/api/sessions/${recaptured.sessionId}`;
  const intent = intentFor(recaptured, 16);
  assert.equal((await app.inject({ method: 'PUT', url: `${url}/staging`, payload: intent })).statusCode, 200);
  const applied = await app.inject({ method: 'POST', url: `${url}/apply` });
  assert.equal(applied.statusCode, 200, applied.body);
  assert.equal((await createSession(app, manifestPath)).verification.status, 'passed');
  await writeFile(source, original);
  const pending = await app.inject({ method: 'POST', url: '/api/sessions', payload: { manifestPath } });
  assert.equal(pending.statusCode, 409, pending.body);
  assert.equal(pending.json().code, 'CANDIDATE_PENDING');
  assert.equal((await app.inject(`${url}/snapshot`)).json().revision, applied.json().revision);
});

test('HTTP staging, FakeTensor apply, guards, WebSocket synchronization and rollback', async (t) => {
  const { app, manifestPath, source } = await setup(t);
  const session = await createSession(app, manifestPath);
  const url = `/api/sessions/${session.sessionId}`;
  const events = await subscribe(t, app, `${url}/ws`);
  assert.equal(events[0].sessionId, session.sessionId);
  const components = (await app.inject(`${url}/components`)).json();
  assert.equal(components.presets.length, 6);
  assert.ok(components.custom.some((component) => component.label === 'TinyConvNet'));
  const original = await readFile(source);
  const intent = intentFor(session, 16);
  const stage = (payload) => app.inject({ method: 'PUT', url: `${url}/staging`, payload });
  const apply = (intentId) => app.inject({ method: 'POST', url: `${url}/apply`, ...(intentId ? { payload: { intentId } } : {}) });
  assert.equal((await stage({ ...intent, unexpected: true })).statusCode, 400);
  assert.equal((await stage(intent)).json().status, 'draft');
  const staged = await waitFor(events, (event) => event.type === 'staging_updated');
  assert.equal(staged.payload.intentId, intent.intent_id);
  const [applied, retry] = await Promise.all([apply(), apply(intent.intent_id)]);
  assert.equal(applied.statusCode, 200, applied.body);
  assert.deepEqual(retry.json(), applied.json());
  const candidate = applied.json();
  assert.equal(candidate.revision, 2);
  assert.equal(candidate.verification.status, 'passed');
  assert.match(candidate.graphIr.runtime_fingerprint.capture_backend, /^FakeTensorMode\/meta\/[a-f0-9]{64}$/);
  assert.ok(candidate.graphDiff.summary.modified > 0);
  const conv = candidate.graphIr.call_occurrences.find((node) => node.id === intent.staging_ops[0].node_id);
  assert.deepEqual(conv.outputs[0].shape, [1, 16, 8, 8]);
  const edits = candidate.sourceDiff[0].hunks.flatMap((hunk) => hunk.lines.filter((line) => line.kind !== 'context'));
  assert.deepEqual(edits, [
    { kind: 'remove', oldLine: 7, newLine: null, text: '        self.conv = nn.Conv2d(3, channels, kernel_size=3, padding=1)' },
    { kind: 'add', oldLine: null, newLine: 7, text: '        self.conv = nn.Conv2d(3, 16, kernel_size=3, padding=1)' },
  ]);
  const diff = await waitFor(events, (event) => event.type === 'diff_ready');
  assert.equal(diff.revision, 2);
  assert.equal(events.filter((event) => event.type === 'diff_ready').length, 1);
  assert.equal((await stage({ ...intent, intent_id: randomUUID() })).statusCode, 200);
  const stale = await apply();
  assert.equal(stale.statusCode, 409);
  assert.equal(stale.json().code, 'STALE_BASE_REVISION');
  const rollback = await app.inject({ method: 'POST', url: `${url}/rollback` });
  assert.equal(rollback.statusCode, 200, rollback.body);
  assert.equal(rollback.json().revision, 1);
  assert.deepEqual(await readFile(source), original);
  await waitFor(events, (event) => event.type === 'revision_updated' && event.revision === 1);

  const wrongHash = intentFor(session, 5, 'kernel_size');
  wrongHash.staging_ops[0].expected_ast_hash = 'a'.repeat(64);
  await stage(wrongHash);
  const staleAst = await apply();
  assert.equal(staleAst.statusCode, 409);
  assert.equal(staleAst.json().code, 'STALE_AST_HASH');
  const failsVerification = intentFor(session, 100, 'kernel_size');
  await stage(failsVerification);
  const failed = await apply();
  assert.equal(failed.statusCode, 422, failed.body);
  assert.equal(failed.json().code, 'VERIFICATION_FAILED');
  assert.deepEqual(await readFile(source), original);
  const failedBatch = (await app.inject(`${url}/staging`)).json();
  assert.equal(failedBatch.status, 'failed');
  assert.match(failedBatch.errorMessage, /capture failed/);
});

test('stdio MCP shares staging, candidate revisions, and WebSocket events with HTTP', async (t) => {
  const { app, db, manifestPath, source } = await setup(t, true);
  const transport = new StdioClientTransport({ command: process.execPath,
    args: [resolve(__dirname, '../dist/mcp/index.js')], env: { ...process.env, TENSORLOOM_DB_PATH: db,
      TENSORLOOM_STUDIO_URL: 'https://studio.example/workspace?theme=dark&session=old#graph' } });
  const client = new Client({ name: 'tensorloom-tests', version: '1.0.0' });
  t.after(() => client.close());
  await client.connect(transport);
  const call = async (name, args) => {
    const result = await client.callTool({ name, arguments: args });
    assert.ok(!result.isError, JSON.stringify(result.content));
    return result.structuredContent;
  };
  const { tools } = await client.listTools();
  assert.deepEqual(tools.map(({ name }) => name).sort(), [
    'tl_get_graph_snapshot',
    'tl_get_staging_intent',
    'tl_inspect_model',
    'tl_list_components',
    'tl_open_studio',
    'tl_verify_and_diff',
  ]);
  const inspected = await call('tl_inspect_model', { manifest_path: manifestPath });
  assert.match(inspected.ir_hash, /^[0-9a-f]{64}$/);
  const studio = await call('tl_open_studio', { session_id: inspected.session_id });
  assert.equal(studio.studioUrl, `https://studio.example/workspace?theme=dark&session=${inspected.session_id}#graph`);
  const url = `/api/sessions/${inspected.session_id}`;
  const session = (await app.inject(`${url}/snapshot`)).json();
  const events = await subscribe(t, app, `${url}/ws`);
  const components = await call('tl_list_components', { session_id: inspected.session_id });
  assert.equal(components.presets.length, 6);
  assert.ok(components.custom.some((component) => component.label === 'TinyConvNet'));
  const intent = intentFor(session, 5, 'kernel_size');
  await app.inject({ method: 'PUT', url: `${url}/staging`, payload: intent });
  const pending = await call('tl_get_staging_intent', { session_id: inspected.session_id });
  assert.deepEqual(pending.intent, intent);
  const target = pending.targets[intent.staging_ops[0].node_id];
  assert.equal(target.ast_hash, intent.staging_ops[0].expected_ast_hash);
  assert.equal(target.source_anchor.file, 'model.py');
  const original = await readFile(source, 'utf8');
  const invalid = original.replace('kernel_size=3', 'kernel_size=100');
  await writeFile(source, invalid);
  const failed = await client.callTool({ name: 'tl_verify_and_diff',
    arguments: { session_id: inspected.session_id, intent_id: intent.intent_id } });
  assert.equal(failed.isError, true);
  assert.match(failed.content[0].text, /VERIFICATION_FAILED/);
  assert.equal(await readFile(source, 'utf8'), invalid);
  assert.equal((await app.inject(`${url}/snapshot`)).json().revision, session.revision);
  await writeFile(source, original.replace('kernel_size=3', 'kernel_size=5'));
  const verified = await call('tl_verify_and_diff', { session_id: inspected.session_id, intent_id: intent.intent_id });
  assert.equal(verified.verification.status, 'passed');
  assert.ok(verified.summary.modified > 0);
  await waitFor(events, (event) => event.type === 'diff_ready' && event.revision === verified.revision);
  const approve = await app.inject({ method: 'POST', url: `${url}/approve` });
  assert.equal(approve.statusCode, 200, approve.body);
  assert.equal(approve.json().verification.status, 'approved');
  assert.equal((await app.inject(`${url}/staging`)).json(), null);
  await waitFor(events, (event) => event.type === 'revision_updated' && event.revision === verified.revision);
  assert.equal((await call('tl_get_staging_intent', { session_id: inspected.session_id })).intent, null);
  const reverified = await call('tl_verify_and_diff', { session_id: inspected.session_id });
  assert.equal(reverified.revision, verified.revision + 1);
  assert.deepEqual(reverified.summary, { added: 0, removed: 0, modified: 0, renamed: 0 });
  assert.equal((await app.inject(`${url}/snapshot`)).json().revision, reverified.revision);
});

test('local patcher checks the live constructor and supports replacement, removal and edge hooks', async (t) => {
  const { app, manifestPath, source } = await setup(t);
  const session = await createSession(app, manifestPath);
  const url = `/api/sessions/${session.sessionId}`;
  const original = await readFile(source, 'utf8');
  const apply = async (operation) => {
    const intent = intentFor(session, 16);
    if (operation) intent.staging_ops = [operation];
    const stage = await app.inject({ method: 'PUT', url: `${url}/staging`, payload: intent });
    assert.equal(stage.statusCode, 200, stage.body);
    return app.inject({ method: 'POST', url: `${url}/apply` });
  };
  const rollback = async () => {
    const result = await app.inject({ method: 'POST', url: `${url}/rollback` });
    assert.equal(result.statusCode, 200, result.body);
    assert.equal(await readFile(source, 'utf8'), original);
  };
  await writeFile(source, original.replace('kernel_size=3', 'kernel_size=5'));
  const stale = await apply();
  assert.equal(stale.statusCode, 409, stale.body);
  assert.equal(stale.json().code, 'STALE_AST_HASH');
  await writeFile(source, original);
  const relu = session.graphIr.module_definitions.find((item) => item.kind === 'ReLU');
  const replacement = await apply({ op: 'replace_module', node_id: relu.id, target: 'nn.Identity', init_kwargs: {} });
  assert.equal(replacement.statusCode, 200, replacement.body);
  assert.match(await readFile(source, 'utf8'), /self\.relu = nn\.Identity\(\)/);
  await rollback();
  const removal = await apply({ op: 'remove_node', node_id: relu.id });
  assert.equal(removal.statusCode, 200, removal.body);
  assert.ok(!removal.json().graphIr.module_definitions.some((item) => item.kind === 'ReLU'));
  await rollback();
  const edge = session.graphIr.edges[0];
  const hook = await apply({ op: 'add_edge', edge: { ...edge, id: 'hook' } });
  assert.equal(hook.statusCode, 200, hook.body);
  assert.match(await readFile(source, 'utf8'), /# TensorLoom edge hook:/);
  await rollback();
});
