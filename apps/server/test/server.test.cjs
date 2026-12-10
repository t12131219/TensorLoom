const assert = require('node:assert/strict');
const { readFile, mkdtemp, cp, rm, symlink, writeFile } = require('node:fs/promises');
const { tmpdir } = require('node:os');
const { join, resolve } = require('node:path');
const { test } = require('node:test');
const { validator } = require('@tensorloom/protocol');

const root = resolve(__dirname, '../../..');
const fixtures = ['llama_gqa_moe', 'mini_transformer', 'nanogpt_real', 'opaque_dynamic_net', 'ppo_actor_critic', 'tiny_conv_net'];
const validateGraph = validator('graph-ir');

async function createSession(url, manifestPath) {
  const response = await fetch(`${url}/api/sessions`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ manifestPath }),
  });
  const body = await response.json();
  assert.equal(response.status, 201, JSON.stringify(body));
  return body;
}

function sourceUrl(url, sessionId, path, start = 1, end = start) {
  return `${url}/api/sessions/${sessionId}/source?${new URLSearchParams({ path, start, end })}`;
}

test('read-only HTTP sessions for all benchmark fixtures', async (t) => {
  const { createApp } = await import('../dist/api/app.js');
  const { SqliteSessionStore } = await import('../dist/session/sqlite-store.js');
  const app = createApp({ store: new SqliteSessionStore(':memory:') });
  t.after(() => app.close());
  const url = await app.listen({ host: '127.0.0.1', port: 0 });
  const health = await fetch(`${url}/api/health`);
  assert.equal(health.status, 200);
  assert.deepEqual(await health.json(), { ok: true, kernel_ping: { status: 'ok' } });
  const catalog = await (await fetch(`${url}/api/fixtures`)).json();
  assert.deepEqual(catalog.map(({ id }) => id), fixtures);
  assert.equal((await fetch(`${url}/api/sessions/missing/snapshot`)).status, 404);

  for (const { id, manifestPath } of catalog) {
    await t.test(id, async () => {
      const created = await createSession(url, manifestPath);
      const response = await fetch(`${url}/api/sessions/${created.sessionId}/snapshot`);
      assert.equal(response.status, 200);
      const snapshot = await response.json();
      assert.deepEqual(snapshot, created);
      assert.equal(snapshot.revision, 1);
      assert.ok(validateGraph(snapshot.graphIr), JSON.stringify(validateGraph.errors));
      if (id === 'ppo_actor_critic') assert.equal(snapshot.graphIr.views.length, 3);
      if (id === 'mini_transformer') assert.equal(snapshot.graphIr.folding_groups[0].label, '×4');
      const call = snapshot.graphIr.call_occurrences.find((call) => id === 'opaque_dynamic_net' ? call.opaque : call.source_anchor.file === 'model.py');
      assert.ok(call);
      const { file, line, start_line = line, end_line } = call.source_anchor;
      const source = await fetch(sourceUrl(url, snapshot.sessionId, file, start_line, end_line));
      assert.equal(source.status, 200);
      const excerpt = await source.json();
      const actual = (await readFile(join(root, 'fixtures/models', id, file), 'utf8')).split('\n');
      assert.ok(excerpt.startLine <= start_line && excerpt.endLine >= end_line);
      assert.deepEqual(excerpt.lines, actual.slice(excerpt.startLine - 1, excerpt.endLine));
      assert.equal((await fetch(sourceUrl(url, snapshot.sessionId, '../../../package.json'))).status, 403);
      assert.equal((await fetch(sourceUrl(url, snapshot.sessionId, join(root, 'package.json')))).status, 403);
      assert.equal((await fetch(sourceUrl(url, snapshot.sessionId, file, '1.5'))).status, 400);
    });
  }

  await t.test('custom manifest paths and symlinks', async (t) => {
    const directory = await mkdtemp(join(tmpdir(), 'tensorloom-source-'));
    t.after(() => rm(directory, { recursive: true, force: true }));
    const modelRoot = join(directory, 'model');
    await cp(join(root, 'fixtures/models/tiny_conv_net'), modelRoot, { recursive: true });
    const outside = join(directory, 'outside.py');
    await writeFile(outside, 'outside');
    await symlink(outside, join(modelRoot, 'outside-link.py'));
    await symlink('model.py', join(modelRoot, 'inside-link.py'));
    const session = await createSession(url, join(modelRoot, 'model_graph.yaml'));
    assert.equal((await fetch(sourceUrl(url, session.sessionId, 'outside-link.py'))).status, 403);
    assert.equal((await fetch(sourceUrl(url, session.sessionId, 'inside-link.py'))).status, 200);
  });
});

test('stdio bridge correlates manifest and ping requests and validates graph diffs', async (t) => {
  const { LocalStdioKernelClient } = await import('../dist/kernel-client/stdio-client.js');
  const kernel = new LocalStdioKernelClient(root);
  t.after(() => kernel.close());
  const path = join(root, 'fixtures/models/ppo_actor_critic/model_graph.yaml');
  const [manifest, ping] = await Promise.all([kernel.loadManifest(path), kernel.ping()]);
  assert.deepEqual(ping, { status: 'ok' });
  assert.equal(manifest.views.length, 3);
  const graph = await kernel.analyzeModel(path, 'rollout');
  assert.deepEqual(graph.views.map(({ id }) => id), ['rollout']);
  assert.deepEqual(graph.views[0].call_occurrence_ids.toSorted(), ['rollout/actor#1', 'rollout/critic#1', 'rollout/env#1']);
  assert.equal(graph.call_occurrences.length, 3);
  assert.equal(graph.edges.length, 4);
  assert.deepEqual(await kernel.runtimeFingerprint(), graph.runtime_fingerprint);
  const diff = await kernel.diffGraphs(graph, graph);
  assert.equal(diff.base_ir_hash, graph.ir_hash);
  assert.deepEqual(diff.summary, { added: 0, removed: 0, modified: 0, renamed: 0 });
});
