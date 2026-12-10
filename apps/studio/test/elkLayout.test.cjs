const assert = require('node:assert/strict');
const { execFileSync } = require('node:child_process');
const { join, resolve } = require('node:path');
const { test } = require('node:test');
const { validator } = require('@tensorloom/protocol');

const root = resolve(__dirname, '../../..');
const validateGraph = validator('graph-ir');

function analyzeFixtures() {
  const python = process.env.TENSORLOOM_PYTHON || '/home/fzg/miniconda3/envs/model/bin/python';
  const requests = ['mini_transformer', 'ppo_actor_critic'].map((id) => JSON.stringify({
    jsonrpc: '2.0', id, method: 'analyze_model', params: { manifest_path: `fixtures/models/${id}/model_graph.yaml` },
  }));
  const output = execFileSync(python, ['-m', 'tensorloom_kernel'], {
    cwd: root, env: { ...process.env, PYTHONPATH: join(root, 'kernel/src') },
    input: `${requests.join('\n')}\n`, encoding: 'utf8', timeout: 120_000,
  });
  return output.trim().split('\n').map((line) => {
    const message = JSON.parse(line);
    assert.ok(validateGraph(message.result), JSON.stringify(message.error ?? validateGraph.errors));
    return message.result;
  });
}

function positions(layout) {
  return Buffer.from(JSON.stringify(layout.nodes.map(({ id, position }) => ({ id, position }))));
}

test('mini_transformer produces byte-identical ELK positions folded and expanded', async () => {
  const { computeDeterministicLayout } = await import('../dist/layout-test/layout/elkLayout.js');
  const [graph, ppo] = analyzeFixtures();
  const [group] = graph.folding_groups;
  assert.equal(group.label, '×4');
  const shuffled = { ...graph, call_occurrences: [...graph.call_occurrences].reverse(), edges: [...graph.edges].reverse() };
  const folded = await computeDeterministicLayout(graph);
  assert.deepEqual(positions(folded), positions(await computeDeterministicLayout(graph)));
  assert.deepEqual(positions(folded), positions(await computeDeterministicLayout(shuffled)));
  assert.ok(folded.nodes.some(({ id }) => id === group.id));
  assert.ok(group.node_ids.every((id) => !folded.nodes.some((node) => node.id === id)));
  assert.equal(folded.nodes.length, 3, 'folded mini_transformer should collapse all block descendants into 3 top-level nodes');
  assert.ok(!folded.nodes.some(({ id }) => id !== group.id && id.includes('blocks.')), 'no descendant of folded blocks should remain visible');
  assert.ok(folded.edges.some(({ source, target }) => source === group.id || target === group.id));
  const options = { expandedGroups: new Set([group.id]) };
  const expanded = await computeDeterministicLayout(graph, options);
  assert.deepEqual(positions(expanded), positions(await computeDeterministicLayout(graph, options)));
  assert.deepEqual(positions(expanded), positions(await computeDeterministicLayout(shuffled, options)));
  const container = expanded.nodes.find(({ id, isContainer }) => id === group.id && isContainer);
  assert.ok(container, 'expanded folding group should render as a compound container');
  const nestedChildren = expanded.nodes.filter(({ parentId }) => parentId === group.id);
  assert.ok(nestedChildren.length >= 4, 'compound container should contain representative block direct children');
  assert.ok(nestedChildren.some(({ id }) => id.includes('blocks.0.attention')));
  assert.ok(nestedChildren.some(({ isResidual }) => isResidual), 'compound container should include ResidualAdd ⊕ nodes');
  assert.ok(expanded.nodes.every(({ position }) => Number.isFinite(position.x) && Number.isFinite(position.y)));

  const rollout = await computeDeterministicLayout(ppo, { viewId: 'rollout' });
  assert.ok(rollout.nodes.every(({ id }) => id.startsWith('rollout/')));
  const loopEdges = rollout.edges.filter(({ id }) => id.startsWith('rollout:declared/'));
  assert.equal(loopEdges.length, 4);
  assert.ok(loopEdges.every(({ routes }) => routes.length > 0));
});
