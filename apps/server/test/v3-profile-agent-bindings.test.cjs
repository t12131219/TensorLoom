const assert = require('node:assert/strict');
const { cp, mkdtemp, readFile, rm, writeFile } = require('node:fs/promises');
const { tmpdir } = require('node:os');
const { join, resolve } = require('node:path');
const { randomUUID } = require('node:crypto');
const { test } = require('node:test');

const root = resolve(__dirname, '../../..');

async function setup(t) {
  const { createApp } = await import('../dist/api/app.js');
  const { SqliteSessionStore } = await import('../dist/session/sqlite-store.js');
  const directory = await mkdtemp(join(tmpdir(), 'tensorloom-v3-'));
  const fixture = join(directory, 'fixture');
  await cp(join(root, 'fixtures/models/tiny_conv_net'), fixture, { recursive: true });
  const app = createApp({ store: new SqliteSessionStore(':memory:') });
  t.after(async () => { await app.close(); await rm(directory, { recursive: true, force: true }); });
  const created = await app.inject({ method: 'POST', url: '/api/sessions', payload: { manifestPath: join(fixture, 'model_graph.yaml') } });
  assert.equal(created.statusCode, 201, created.body);
  return { app, directory, fixture, session: created.json() };
}

test('profile route returns per-module forward, memory, and gradient metrics', async (t) => {
  const { app, session } = await setup(t);
  const response = await app.inject({ method: 'POST', url: `/api/sessions/${session.sessionId}/profile`, payload: { device: 'cpu', warmup: 0, steps: 1 } });
  assert.equal(response.statusCode, 200, response.body);
  const { profile } = response.json();
  assert.equal(profile.device, 'cpu');
  assert.ok(profile.total_forward_ms >= 0);
  assert.ok(Object.values(profile.modules).some((metrics) => metrics.forward_ms >= 0 && metrics.memory_mb >= 0 && metrics.grad_norm >= 0));
});

test('complex apply delegates to the configured agent and supports rollback', async (t) => {
  const { app, directory, fixture, session } = await setup(t);
  const source = join(fixture, 'model.py');
  const original = await readFile(source);
  const agent = join(directory, 'agent.cjs');
  await writeFile(agent, `const { readFileSync, writeFileSync } = require('node:fs');
const payload = JSON.parse(readFileSync(0, 'utf8'));
if (payload.prompt.intent.staging_ops[0].op !== 'add_node') process.exit(2);
writeFileSync('model.py', readFileSync('model.py', 'utf8').replace('kernel_size=3', 'kernel_size=5'));\n`);
  process.env.TENSORLOOM_AGENT_CMD = `${process.execPath} ${agent}`;
  t.after(() => delete process.env.TENSORLOOM_AGENT_CMD);
  const intent = { intent_id: randomUUID(), base_revision: String(session.revision), source_digest: session.sourceDigest,
    mode: 'edit_existing', staging_ops: [{ op: 'add_node', node_id: 'agent-added', target: 'torch.nn.ReLU', init_kwargs: {} }],
    frontend_shape_warnings: [], verify_with: ['analyze_model', 'diff_graphs'] };
  const staged = await app.inject({ method: 'PUT', url: `/api/sessions/${session.sessionId}/staging`, payload: intent });
  assert.equal(staged.statusCode, 200, staged.body);
  const applied = await app.inject({ method: 'POST', url: `/api/sessions/${session.sessionId}/apply` });
  assert.equal(applied.statusCode, 200, applied.body);
  assert.equal(applied.json().verification.status, 'passed');
  assert.deepEqual((await app.inject({ method: 'POST', url: `/api/sessions/${session.sessionId}/rollback` })).json().revision, 1);
  assert.deepEqual(await readFile(source), original);
});

test('widget bindings persist and report AST drift', async (t) => {
  const { app, fixture, session } = await setup(t);
  const definition = session.graphIr.module_definitions.find((item) => item.kind === 'Conv2d');
  const node = session.graphIr.call_occurrences.find((item) => item.module_definition_id === definition.id);
  const overlay = { schema_version: 1, nodes: {}, semantic_groups: [], widget_bindings: {
    [node.id]: { widget_id: 'custom.panel', ast_hash: node.ast_hash, schema: { type: 'object', properties: {} } },
  } };
  const url = `/api/sessions/${session.sessionId}/overlay`;
  assert.equal((await app.inject({ method: 'PUT', url, payload: overlay })).statusCode, 200);
  assert.deepEqual((await app.inject(url)).json().overlay.widget_bindings, overlay.widget_bindings);
  const source = join(fixture, 'model.py');
  await writeFile(source, (await readFile(source, 'utf8')).replace('kernel_size=3', 'kernel_size=5'));
  const staleOverlay = { ...overlay, widget_bindings: { [node.id]: { ...overlay.widget_bindings[node.id], ast_hash: 'a'.repeat(64) } } };
  await app.inject({ method: 'PUT', url, payload: staleOverlay });
  const stale = await app.inject(url);
  assert.ok(stale.json().staleEntries.some((entry) => entry.reason === 'ast_hash_changed'));
});
