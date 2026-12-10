const { test } = require('node:test');
const assert = require('node:assert/strict');
const { validator } = require('@tensorloom/protocol');
const {
  parseDim, formatDim, evalDim, dimsEqual, checkDivisible, broadcastShapes, conv2dRule, cumulativeReceptiveField,
  effectiveReceptiveField, linearRule, attentionGqaRule, einopsRule, mlpMoeRule, normActRule, rlHeadRule, propagateGraphShapes,
} = require('../dist');
// Captured excerpts from the kernel's tiny_conv_net and mini_transformer fixtures.
const [tiny, transformer] = require('./captures.json');
const concrete = shape => shape.map(dim => evalDim(dim));

test('dimension expressions parse, format, evaluate, and preserve uncertainty', () => {
  const expression = parseDim('ceil_div(2 * N - 1, 3) + (W // 2)');
  assert.deepEqual(parseDim(formatDim(expression)), expression);
  assert.equal(evalDim(expression, { N: 5, W: 7 }), 6);
  assert.equal(evalDim(expression, { N: 5 }), undefined);
  assert.equal(dimsEqual('N + 0', 'N'), 'compatible');
  assert.equal(dimsEqual('N', 2), 'unknown');
  assert.equal(dimsEqual('N', 2, { N: 3 }), 'mismatch');
  assert.equal(checkDivisible('N * 8', 4), 'compatible');
  assert.equal(checkDivisible(15, 4), 'mismatch');
  assert.equal(checkDivisible('N', 4), 'unknown');
  assert.throws(() => parseDim('N ** 2'), SyntaxError);
  assert.throws(() => parseDim(-1), RangeError);
});

test('broadcasting aligns trailing axes and distinguishes unknown from mismatch', () => {
  const valid = broadcastShapes(['B', 1, 0], [4, 1]);
  assert.equal(valid.status, 'compatible');
  assert.deepEqual(valid.outputShape.map(formatDim), ['B', '4', '0']);
  assert.equal(broadcastShapes(['B', 3], [2, 3]).status, 'unknown');
  assert.equal(broadcastShapes(['B', 3], [2, 4]).status, 'mismatch');
});

test('grouped Conv2d reports receptive fields, exact resources and impossible outputs', () => {
  const params = { in_channels: 4, out_channels: 6, kernel_size: [3, 2], stride: [2, 1], padding: [2, 0], dilation: 2, groups: 2 };
  const result = conv2dRule([2, 4, 9, 7], params);
  assert.equal(result.status, 'compatible');
  assert.deepEqual(concrete(result.outputShape), [2, 6, 5, 5]);
  assert.deepEqual(result.receptiveField, [5, 3]);
  assert.equal(result.parameterCount, 78);
  assert.equal(evalDim(result.forwardFlops), 7200);
  assert.equal(effectiveReceptiveField(3, 2), 5);
  assert.deepEqual(cumulativeReceptiveField([params, { kernel_size: 3 }]), [9, 5]);
  assert.equal(conv2dRule([2, 4, 9, 1], params).status, 'mismatch');
  assert.equal(conv2dRule([2, 4, 9, 2], params).status, 'mismatch');
  assert.equal(conv2dRule([2, 5, 9, 7], params).status, 'mismatch');
  assert.equal(conv2dRule([2, 4, 9, 7], { ...params, groups: 3 }).status, 'mismatch');
  const symbolic = conv2dRule(['B', 4, 'H', 7], params);
  assert.equal(symbolic.status, 'unknown');
  assert.equal(evalDim(symbolic.outputShape[2], { H: 9 }), 5);
});

test('Linear changes only the last dimension', () => {
  const params = { in_features: 8, out_features: 16 };
  assert.deepEqual(linearRule(['B', 'T', 8], params).outputShape.map(formatDim), ['B', 'T', '16']);
  assert.equal(linearRule([2, 3], params).status, 'mismatch');
  assert.equal(linearRule([2, 'D'], params).status, 'unknown');
});

test('grouped-query attention reports head geometry and rejects both divisibility failures', () => {
  const params = { embed_dim: 32, num_heads: 8, num_kv_heads: 2 };
  const result = attentionGqaRule([2, 4, 32], params);
  assert.equal(result.status, 'compatible');
  assert.deepEqual([result.head_dim, result.q_per_kv, result.kv_cache_reduction_ratio], [4, 4, 0.75]);
  assert.equal(attentionGqaRule([4, 32], { ...params, num_kv_heads: 3 }).status, 'mismatch');
  assert.equal(attentionGqaRule([4, 31], { ...params, embed_dim: 31 }).status, 'mismatch');
  assert.equal(attentionGqaRule([4, 31], params).status, 'mismatch');
});

test('rearrange validates axis conservation, products, and split constraints', () => {
  const result = einopsRule([2, 3, 4, 5], 'b c h w -> b (h w) c');
  assert.equal(result.status, 'compatible');
  assert.deepEqual(concrete(result.outputShape), [2, 20, 3]);
  assert.deepEqual(result.axisMapping.find(edge => edge.axis === 'w'), { axis: 'w', inputAxis: 3, outputAxis: 1 });
  assert.deepEqual(concrete(einopsRule([2, 12], 'b (h d) -> b h d', { h: 3 }).outputShape), [2, 3, 4]);
  assert.deepEqual(concrete(einopsRule([2, 3, 8, 12], 'b c (h p1) (w p2) -> b (c p1 p2) h w', { p1: 2, p2: 3 }).outputShape), [2, 18, 4, 4]);
  assert.deepEqual(concrete(einopsRule([2, 3, 4], '... c -> c (...) 1').outputShape), [4, 6, 1]);
  assert.equal(einopsRule([2, 12], 'b (h d) -> b h d').status, 'unknown');
  assert.equal(einopsRule([2, 12], 'b (h d) -> b h d', { h: 5 }).status, 'mismatch');
  assert.equal(einopsRule([2, 12], 'b (h d) -> b h d', { h: 3, d: 5 }).status, 'mismatch');
  assert.equal(einopsRule([2, 3], 'b c -> b b').status, 'mismatch');
  assert.equal(einopsRule([2, 3], 'b c -> b h').status, 'mismatch');
});

test('MoE counts the router, shared experts and routed parameters separately from dense SwiGLU', () => {
  const params = { in_features: 8, hidden_features: 16, bias: true };
  const expert = 3 * 8 * 16 + 2 * 16 + 8;
  const dense = mlpMoeRule([2, 8], params);
  assert.deepEqual([dense.totalParameters, dense.activeParametersPerToken, dense.data_dependent], [expert, expert, false]);
  const moe = mlpMoeRule([2, 8], { ...params, num_experts: 4, top_k: 2, shared_experts: 1 });
  assert.deepEqual(concrete(moe.outputShape), [2, 8]);
  assert.deepEqual([moe.totalParameters, moe.activeParametersPerToken, moe.data_dependent], [5 * expert + 32, 3 * expert + 32, true]);
  assert.equal(mlpMoeRule([2, 8], { ...params, num_experts: 4, top_k: 5 }).status, 'mismatch');
});

test('normalization validates suffixes and channel groups and reports reduction axes', () => {
  assert.deepEqual(normActRule([2, 8, 4], { normalized_shape: [8, 4] }).normalizedAxes, [1, 2]);
  assert.equal(normActRule([2, 8], { kind: 'rmsnorm', normalized_shape: 4 }).status, 'mismatch');
  assert.deepEqual(normActRule([2, 8, 3, 4], { kind: 'BatchNorm2d', num_features: 8 }).normalizedAxes, [0, 2, 3]);
  assert.equal(normActRule([2, 8], { kind: 'BatchNorm2d', num_features: 8 }).status, 'mismatch');
  assert.deepEqual(normActRule([2, 8, 3, 4], { num_groups: 4, num_channels: 8 }).normalizedAxes, [1, 2, 3]);
  assert.equal(normActRule([2, 8, 3, 4], { num_groups: 3, num_channels: 8 }).status, 'mismatch');
});

test('actor-critic shapes and analytic diagonal Gaussian entropy', () => {
  const result = rlHeadRule([2, 16], { input_dim: 16, action_dim: 3, log_std: [-1, 0, 1] });
  assert.deepEqual(concrete(result.action_shape), [2, 3]);
  assert.deepEqual(concrete(result.value_shape), [2, 1]);
  assert.equal(result.entropy, 1.5 * Math.log(2 * Math.PI * Math.E));
  assert.equal(rlHeadRule([2, 15], { input_dim: 16, action_dim: 3 }).status, 'mismatch');
  assert.equal(rlHeadRule([2, 16], { input_dim: 16, action_dim: 3, log_std: [0] }).status, 'mismatch');
});

test('incremental tiny_conv_net previews overlay topology and reject a downstream channel contradiction', () => {
  const view = tiny.views[0];
  const [conv1, relu, , pool] = view.call_occurrence_ids;
  const edge = { id: 'conv2_input', source: { node_id: conv1, port: 'output' }, target: { node_id: 'conv2', port: 'input' } };
  const ops = [
    { op: 'add_node', node_id: 'conv2', target: 'torch.nn:Conv2d', init_kwargs: { in_channels: 4, out_channels: 5, kernel_size: 1 } },
    { op: 'connect', edge },
  ];
  assert.equal(propagateGraphShapes(tiny, view.id, ops).nodeResults.conv2.status, 'compatible');
  const previous = propagateGraphShapes(tiny, view.id);
  const edit = { op: 'set_init_kwarg', node_id: conv1, key: 'out_channels', value: 32 };
  const preview = propagateGraphShapes(tiny, view.id, [...ops, edit], { previous, dirtyNodeIds: [conv1] });
  assert.deepEqual(concrete(preview.nodeResults[relu].inputShapes[0]), [1, 32, 8, 8]);
  assert.equal(preview.nodeResults.conv2.status, 'mismatch');
  assert.equal(preview.edgeResults.conv2_input.status, 'mismatch');
  assert.equal(preview.nodeResults[pool].status, 'unknown');
  assert.equal(validator('patch-intent')({ intent_id: 'preview', base_revision: null, source_digest: '0'.repeat(64),
    mode: 'edit_existing', staging_ops: [...ops, edit], frontend_shape_warnings: preview.warnings, verify_with: ['analyze_model'] }), true);
  assert.equal(propagateGraphShapes(tiny, view.id, [...ops, { op: 'disconnect', edge_id: edge.id }]).nodeResults.conv2.status, 'unknown');
  const removed = propagateGraphShapes(tiny, view.id, [...ops, { op: 'remove_node', node_id: conv1 }]);
  assert.equal(removed.nodeResults[conv1], undefined);
  assert.equal(removed.edgeResults[edge.id], undefined);
  assert.equal(removed.nodeResults[relu].status, 'unknown');
});

test('incremental mini_transformer reuses unaffected results and stops at opaque shapes', () => {
  const view = transformer.views[0];
  const [embedding, norm, attention, , fc] = view.call_occurrence_ids;
  const previous = propagateGraphShapes(transformer, view.id);
  const preview = propagateGraphShapes(transformer, view.id,
    [{ op: 'set_init_kwarg', node_id: fc, key: 'in_features', value: 64 }], { dirtyNodeIds: [fc], previous });
  assert.equal(preview.nodeResults[embedding], previous.nodeResults[embedding]);
  assert.equal(preview.nodeResults[attention], previous.nodeResults[attention]);
  assert.equal(preview.nodeResults[fc].status, 'mismatch');
  const widened = propagateGraphShapes(transformer, view.id,
    [{ op: 'set_init_kwarg', node_id: embedding, key: 'embedding_dim', value: 64 }]);
  assert.equal(widened.nodeResults[norm].status, 'mismatch');
  assert.equal(widened.nodeResults[attention].status, 'unknown');
  assert.equal(widened.warnings.some(warning => warning.node_id === norm), true);
});
