const assert = require('node:assert/strict');
const { mkdtemp, readFile, rm, stat, symlink } = require('node:fs/promises');
const { tmpdir } = require('node:os');
const { join } = require('node:path');
const { test } = require('node:test');
const { validator } = require('@tensorloom/protocol');

const validateGraph = validator('graph-ir');
const convModel = {
  name: 'DemoConv', inputShape: [2, 3, 8, 8], blocks: [
    { id: 'conv', kind: 'Conv2d', params: { in_channels: 3, out_channels: 4, kernel_size: 3, padding: 1 } },
    { id: 'relu', kind: 'ReLU', params: {} },
    { id: 'flatten', kind: 'Flatten', params: {} },
    { id: 'fc', kind: 'Linear', params: { in_features: 256, out_features: 5 } },
  ],
};

async function fixture(t) {
  const { createApp } = await import('../dist/api/app.js');
  const { SqliteSessionStore } = await import('../dist/session/sqlite-store.js');
  const root = await mkdtemp(join(tmpdir(), 'tensorloom-scaffold-'));
  const app = createApp({ store: new SqliteSessionStore(':memory:'), scaffold: {
    outputRoot: root, customBlocks: { custom_relu: 'torch.nn:ReLU' },
  } });
  t.after(async () => { await app.close(); await rm(root, { recursive: true, force: true }); });
  return { app, root, post: payload => app.inject({ method: 'POST', url: '/api/scaffold', payload }) };
}

test('POST /api/scaffold generates clean PyTorch and returns FakeTensor GraphIR', async t => {
  const { app, root, post } = await fixture(t);
  const response = await post(convModel);
  assert.equal(response.statusCode, 201, response.body);
  const { session, manifestPath, generatedFiles } = response.json();
  const modelPath = join(root, convModel.name, 'model.py');
  assert.equal(manifestPath, join(root, convModel.name, 'model_graph.yaml'));
  assert.deepEqual(generatedFiles, [modelPath, manifestPath]);
  const source = await readFile(modelPath, 'utf8');
  assert.match(source, /class Model\(nn.Module\):/);
  assert.match(source, /self\.block_conv = nn\.Conv2d\(/);
  assert.doesNotMatch(source, /tensorloom/);
  assert.deepEqual(JSON.parse(await readFile(manifestPath, 'utf8')).views[0].nodes[0].dummy_inputs,
    [{ shape: [2, 3, 8, 8], dtype: 'float32' }]);
  const graph = session.graphIr;
  assert.ok(validateGraph(graph), JSON.stringify(validateGraph.errors));
  assert.match(graph.runtime_fingerprint.capture_backend, /fake/i);
  assert.equal(graph.metrics_coverage.shapes, 'complete');
  assert.deepEqual(graph.diagnostics, []);
  assert.deepEqual(graph.call_occurrences.at(-1).outputs[0].shape, [2, 5]);
  assert.equal((await app.inject({ url: `/api/sessions/${session.sessionId}/snapshot` })).statusCode, 200);
  assert.equal((await post(convModel)).statusCode, 409);
  assert.equal(await readFile(modelPath, 'utf8'), source);
});

test('scaffold captures catalog presets and an explicitly registered custom kind', async t => {
  const { root, post } = await fixture(t);
  const response = await post({ name: 'TokenModel', outputDir: 'token_model', inputShape: [2, 4, 8], blocks: [
    { id: 'norm', kind: 'rmsnorm', params: { normalized_shape: 8 } },
    { id: 'attn', kind: 'attention_gqa', params: { embed_dim: 8, num_heads: 4, num_kv_heads: 2 } },
    { id: 'dense', kind: 'swiglu_mlp', params: { in_features: 8, hidden_features: 16 } },
    { id: 'moe', kind: 'moe_router', params: { in_features: 8, num_experts: 3, top_k: 2, shared_experts: 1 } },
    { id: 'rearrange', kind: 'einops_reshape', params: { pattern: 'b ... (h d) -> b h (...) d', h: 2 } },
    { id: 'custom', kind: 'custom_relu', params: {} },
  ] });
  assert.equal(response.statusCode, 201, response.body);
  const { session, manifestPath } = response.json();
  assert.equal(manifestPath, join(root, 'token_model', 'model_graph.yaml'));
  assert.deepEqual(session.graphIr.call_occurrences.at(-1).outputs[0].shape, [2, 2, 4, 4]);
});

test('scaffold rejects traversal, symlinks, and unverified captures without leaving partial projects', async t => {
  const { root, post } = await fixture(t);
  assert.equal((await post({ ...convModel, name: '../escape' })).statusCode, 400);
  assert.equal((await post({ ...convModel, outputDir: '../escape' })).statusCode, 400);
  await symlink(tmpdir(), join(root, 'link'), 'dir');
  assert.equal((await post({ ...convModel, outputDir: 'link/escape' })).statusCode, 400);
  const broken = await post({ ...convModel, inputShape: [2, 2, 8, 8] });
  assert.equal(broken.statusCode, 422, broken.body);
  assert.equal(broken.json().code, 'VERIFICATION_FAILED');
  await assert.rejects(stat(join(root, convModel.name)), { code: 'ENOENT' });
  assert.equal((await post(convModel)).statusCode, 201);
});
