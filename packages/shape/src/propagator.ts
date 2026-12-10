import type { GraphIR, GraphPatchIntent } from '@tensorloom/protocol';
import { combineStatuses, dimsEqual, parseDim, shapeProduct, type ShapeStatus, type SymbolicShape } from './expr.js';
import { attentionGqaRule, conv2dRule, einopsRule, linearRule, mlpMoeRule, normActRule, rlHeadRule, type ShapeRuleResult } from './rules.js';

type Occurrence = GraphIR['call_occurrences'][number];
type Edge = GraphIR['edges'][number];
type Definition = GraphIR['module_definitions'][number];
export type StagedShapeOp = GraphPatchIntent['staging_ops'][number];
export interface NodeShapeResult {
  status: ShapeStatus;
  inputShapes: SymbolicShape[];
  outputShapes: SymbolicShape[];
  message?: string;
}
export interface GraphShapeResult {
  nodeResults: Record<string, NodeShapeResult>;
  edgeResults: Record<string, { status: ShapeStatus; shape?: SymbolicShape; message?: string }>;
  warnings: GraphPatchIntent['frontend_shape_warnings'];
}
export interface PropagationOptions {
  dirtyNodeIds?: Iterable<string>;
  /** Results for the same GraphIR and view before the dirty edits. */
  previous?: GraphShapeResult;
}
interface Node {
  id: string;
  kind: string;
  occurrence?: Occurrence;
  definition?: Definition;
  edits: Record<string, unknown>;
}
const normalize = (kind: string) => kind.replaceAll('_', '').toLowerCase();
const presetKinds = new Map([
  ['attentiongqa', 'attentiongqa'], ['groupedqueryattention', 'attentiongqa'], ['swiglumlp', 'swiglumlp'],
  ['moe', 'moe'], ['moerouter', 'moerouter'], ['sparsemoe', 'moe'], ['einopsreshape', 'einopsreshape'],
  ['rearrange', 'rearrange'], ['actorcritic', 'actorcritic'], ['rlhead', 'rlhead'],
]);
function moduleKind(target: string, kind: string): string {
  const name = normalize(kind);
  if (!target.includes(':') || /^torch[.:]/.test(target)) return name;
  return presetKinds.get(name) ?? '';
}
const passthrough = new Set(['relu', 'gelu', 'silu', 'sigmoid', 'tanh', 'identity', 'dropout', 'leakyrelu']);
const supported = new Set(['conv2d', 'linear', 'nondynamicallyquantizablelinear', 'attentiongqa', 'multiheadattention',
  'einopsreshape', 'rearrange', 'swiglumlp', 'moe', 'moerouter', 'layernorm', 'rmsnorm', 'batchnorm', 'batchnorm1d',
  'batchnorm2d', 'batchnorm3d', 'groupnorm', 'actorcritic', 'rlhead', 'flatten', 'embedding', ...passthrough]);
const unknown = (message: string): ShapeRuleResult => ({ status: 'unknown', message });
const mismatch = (message: string): ShapeRuleResult => ({ status: 'mismatch', message });
const same = (shape: SymbolicShape, captured?: number[]) => captured?.length === shape.length &&
  shape.every((dim, i) => dimsEqual(dim, captured[i]) === 'compatible');

function infer(node: Node, shape: SymbolicShape): ShapeRuleResult {
  const { kind, occurrence, definition, edits } = node;
  const capturedInput = occurrence?.inputs[0]?.shape;
  const capturedOutput = occurrence?.outputs[0]?.shape;
  const capturedWeight = definition?.parameter_shapes?.weight;
  const unchangedInput = same(shape, capturedInput);
  const params = { ...definition?.init_kwargs, ...edits };
  if (kind === 'conv2d') {
    const originalChannels = capturedInput?.at(-3);
    const groups = originalChannels && capturedWeight?.[1] ? originalChannels / capturedWeight[1] : undefined;
    const capturedChannels = capturedWeight?.[0] ?? capturedOutput?.at(-3);
    const result = conv2dRule(shape, { in_channels: originalChannels, out_channels: capturedChannels,
      kernel_size: capturedWeight?.slice(2), groups, ...params });
    // The weight shape reveals groups and kernel size, but stride/padding/dilation can vary independently.
    const declaredConstructor = ['in_channels', 'out_channels', 'kernel_size']
      .every(key => Object.hasOwn(definition?.init_kwargs ?? {}, key));
    if (!capturedInput || declaredConstructor || ['stride', 'padding', 'dilation'].every(key => Object.hasOwn(params, key))) return result;
    const spatialKeys = ['stride', 'padding', 'dilation', 'kernel_size'];
    if (result.status === 'mismatch' && !result.message?.includes('spatial')) return result;
    if (!capturedOutput || spatialKeys.some(key => Object.hasOwn(edits, key)) ||
        shape.slice(-2).some((dim, i) => dimsEqual(dim, capturedInput.slice(-2)[i]) !== 'compatible')) {
      const out = params.out_channels ?? capturedChannels;
      if (typeof out !== 'number' || !Number.isSafeInteger(out) || out < 1) return unknown('Conv2d spatial settings are unavailable');
      return { ...unknown('Conv2d spatial settings are unavailable'), outputShape: [
        ...shape.slice(0, -3), parseDim(out),
        { kind: 'sym', name: `${node.id}_height` }, { kind: 'sym', name: `${node.id}_width` },
      ] };
    }
    const out = params.out_channels ?? capturedChannels;
    const expected = params.in_channels ?? originalChannels;
    if (typeof expected !== 'number' || typeof out !== 'number') return unknown('Conv2d channel counts are unavailable');
    return { status: dimsEqual(shape.at(-3)!, expected),
      outputShape: [...shape.slice(0, -3), parseDim(out), ...capturedOutput.slice(-2).map(parseDim)] };
  }
  if (kind === 'linear' || kind === 'nondynamicallyquantizablelinear') {
    return linearRule(shape, { in_features: capturedWeight?.[1], out_features: capturedWeight?.[0], ...params });
  }
  if (kind === 'attentiongqa' || kind === 'multiheadattention') {
    if (kind === 'multiheadattention' && unchangedInput && capturedOutput && !Object.keys(edits).length) {
      return { status: 'compatible', outputShape: capturedOutput.map(parseDim) };
    }
    const width = params.embed_dim ?? capturedInput?.at(-1);
    if (shape.length && typeof width === 'number' && dimsEqual(shape.at(-1)!, width) === 'mismatch') {
      return mismatch('Attention embed_dim contradicts the last input dimension');
    }
    return attentionGqaRule(shape, { ...params, embed_dim: width });
  }
  if (kind === 'einopsreshape' || kind === 'rearrange') {
    return typeof params.pattern === 'string' ? einopsRule(shape, params.pattern, params.axis_sizes as Record<string, number> | undefined)
      : unknown('Rearrange pattern is unavailable');
  }
  if (kind === 'swiglumlp' || kind === 'moe' || kind === 'moerouter') return mlpMoeRule(shape, params);
  if (kind === 'rlhead' || kind === 'actorcritic') return rlHeadRule(shape, params);
  if (kind.endsWith('norm') || /^batchnorm[123]d$/.test(kind)) {
    return normActRule(shape, { normalized_shape: capturedWeight, num_features: capturedInput?.[1],
      num_channels: capturedInput?.[1], ...params, kind });
  }
  if (passthrough.has(kind)) return { status: 'compatible', outputShape: shape };
  if (kind === 'embedding') {
    const width = params.embedding_dim ?? capturedWeight?.[1];
    return typeof width === 'number' && Number.isSafeInteger(width) && width > 0
      ? { status: 'compatible', outputShape: [...shape, parseDim(width)] } : unknown('Embedding width is unavailable');
  }
  if (kind === 'flatten' && (!occurrence || Object.hasOwn(params, 'start_dim') && Object.hasOwn(params, 'end_dim'))) {
    const { start_dim: start = 1, end_dim: end = -1 } = params;
    if (typeof start !== 'number' || typeof end !== 'number' || !Number.isInteger(start) || !Number.isInteger(end)) return mismatch('Invalid Flatten axes');
    const dims = shape.length ? shape : [parseDim(1)];
    const first = start < 0 ? dims.length + start : start;
    const last = end < 0 ? dims.length + end : end;
    if (first < 0 || last >= dims.length || first > last) return mismatch('Flatten axes contradict the input rank');
    return { status: 'compatible', outputShape: [...dims.slice(0, first), shapeProduct(dims.slice(first, last + 1)), ...dims.slice(last + 1)] };
  }
  if (supported.has(kind) && unchangedInput && capturedOutput && !Object.keys(edits).length) {
    return { status: 'compatible', outputShape: capturedOutput.map(parseDim) };
  }
  return unknown('Module shape is unavailable');
}

export function propagateGraphShapes(graphIr: GraphIR, viewId: string, stagedOps: readonly StagedShapeOp[] = [],
  { dirtyNodeIds, previous }: PropagationOptions = {}): GraphShapeResult {
  const result: GraphShapeResult = { nodeResults: Object.create(null), edgeResults: Object.create(null), warnings: [] };
  const view = graphIr.views.find(item => item.id === viewId);
  if (!view) return result;
  const definitions = new Map(graphIr.module_definitions.map(def => [def.id, def]));
  const occurrences = new Map(graphIr.call_occurrences.map(occ => [occ.id, occ]));
  const nodes = new Map<string, Node>();
  for (const id of [...view.call_occurrence_ids].sort()) {
    const occurrence = occurrences.get(id);
    const definition = occurrence && definitions.get(occurrence.module_definition_id);
    if (occurrence) nodes.set(id, { id, kind: moduleKind(definition?.target ?? '', definition?.kind ?? ''), occurrence, definition, edits: {} });
  }
  const edges = new Map(graphIr.edges.filter(edge => nodes.has(edge.source.node_id) && nodes.has(edge.target.node_id)).map(edge => [edge.id, edge]));
  const disconnected = new Map<string, Set<string>>();
  const dirty = new Set<string>();
  const mark = (id: string) => {
    if (nodes.has(id)) dirty.add(id);
    else for (const node of nodes.values()) if (node.definition?.id === id) dirty.add(node.id);
  };
  if (dirtyNodeIds) for (const id of dirtyNodeIds) mark(id);
  const disconnect = (edge: Edge) => {
    edges.delete(edge.id);
    const { node_id, port } = edge.target;
    dirty.add(node_id);
    const ports = disconnected.get(node_id) ?? new Set<string>();
    ports.add(port);
    disconnected.set(node_id, ports);
  };
  for (const op of stagedOps) {
    switch (op.op) {
      case 'set_init_kwarg':
        for (const node of nodes.values()) {
          if (node.id === op.node_id || node.definition?.id === op.node_id) {
            node.edits = { ...node.edits, [op.key]: op.value };
            dirty.add(node.id);
          }
        }
        break;
      case 'remove_node':
        for (const node of nodes.values()) if (node.id === op.node_id || node.definition?.id === op.node_id) nodes.delete(node.id);
        for (const edge of edges.values()) if (!nodes.has(edge.source.node_id) || !nodes.has(edge.target.node_id)) disconnect(edge);
        break;
      case 'add_node':
        if (!nodes.has(op.node_id)) {
          nodes.set(op.node_id, { id: op.node_id, kind: moduleKind(op.target, op.target.split(/[:.]/).at(-1)!), edits: op.init_kwargs });
          dirty.add(op.node_id);
        }
        break;
      case 'connect':
        if (nodes.has(op.edge.source.node_id) && nodes.has(op.edge.target.node_id)) {
          const existing = edges.get(op.edge.id);
          if (existing) disconnect(existing);
          edges.set(op.edge.id, op.edge);
          dirty.add(op.edge.target.node_id);
        }
        break;
      case 'disconnect': {
        const edge = edges.get(op.edge_id);
        if (edge) disconnect(edge);
        break;
      }
    }
  }
  const incoming = new Map<string, Edge[]>();
  const outgoing = new Map<string, Edge[]>();
  for (const edge of [...edges.values()].sort((a, b) => a.id < b.id ? -1 : a.id === b.id ? 0 : 1)) {
    const sources = incoming.get(edge.target.node_id) ?? [];
    sources.push(edge);
    incoming.set(edge.target.node_id, sources);
    const targets = outgoing.get(edge.source.node_id) ?? [];
    targets.push(edge);
    outgoing.set(edge.source.node_id, targets);
  }
  for (const id of dirty) for (const edge of outgoing.get(id) ?? []) dirty.add(edge.target.node_id);
  const remaining = new Map([...nodes.keys()].sort().map(id => [id, incoming.get(id)?.length ?? 0]));
  const queue = [...remaining].filter(([, count]) => count === 0).map(([id]) => id);
  const outputs = new Map<string, Map<string, SymbolicShape>>();
  for (let i = 0; i < queue.length; i++) {
    const id = queue[i];
    const node = nodes.get(id)!;
    const dependencies = incoming.get(id) ?? [];
    const capture = node.occurrence;
    const inputs = new Map(capture?.inputs.filter(port => !disconnected.get(id)?.has(port.port))
      .map(port => [port.port, port.shape.map(parseDim)] as const));
    const connectedPorts = new Set<string>();
    for (const edge of dependencies) {
      inputs.delete(edge.target.port);
      if (connectedPorts.has(edge.target.port)) continue;
      connectedPorts.add(edge.target.port);
      const from = outputs.get(edge.source.node_id);
      const shape = from?.get(edge.source.port) ?? (!nodes.get(edge.source.node_id)?.occurrence ? from?.get('output') : undefined);
      if (shape) inputs.set(edge.target.port, shape);
    }
    const portOrder = new Set([...(capture?.inputs.map(port => port.port) ?? []), ...dependencies.map(edge => edge.target.port)]);
    const inputShapes = [...portOrder].flatMap(port => inputs.has(port) ? [inputs.get(port)!] : []);
    const firstPort = capture?.inputs[0]?.port ?? dependencies[0]?.target.port;
    const first = firstPort === undefined ? undefined : inputs.get(firstPort);
    const captured = capture?.outputs.map(port => port.shape.map(parseDim)) ?? [];
    const opaque = capture?.opaque || !supported.has(node.kind);
    let preview: NodeShapeResult;
    if (!dirty.has(id) && (dirtyNodeIds || opaque || !first)) {
      const cached = dirtyNodeIds ? previous?.nodeResults[id] : undefined;
      preview = cached ?? { status: opaque || !captured.length ? 'unknown' : 'compatible', inputShapes, outputShapes: captured,
        ...(opaque ? { message: 'Module shape is opaque to symbolic propagation' } : {}) };
    } else {
      const rule = !first || opaque ? unknown('Module or primary input shape is unavailable') : infer(node, first);
      preview = { status: rule.status, inputShapes, outputShapes: rule.outputShape ? [rule.outputShape] : [], message: rule.message };
    }
    result.nodeResults[id] = preview;
    if (preview.status === 'mismatch') result.warnings.push({ code: 'shape.mismatch', message: preview.message ?? 'Shape constraints contradict', node_id: id });
    outputs.set(id, new Map(preview.outputShapes.map((shape, index) => [capture?.outputs[index]?.port ?? 'output', shape])));
    for (const edge of dependencies) {
      const shape = outputs.get(edge.source.node_id)?.get(edge.source.port) ??
        (!nodes.get(edge.source.node_id)?.occurrence ? outputs.get(edge.source.node_id)?.get('output') : undefined);
      const upstream = result.nodeResults[edge.source.node_id].status;
      const status = dependencies.length === 1 && preview.status === 'mismatch' ? 'mismatch'
        : shape ? combineStatuses(upstream === 'compatible' ? 'compatible' : 'unknown', preview.status === 'compatible' ? 'compatible' : 'unknown') : 'unknown';
      result.edgeResults[edge.id] = { status, ...(shape ? { shape } : {}), ...(status === 'mismatch' ? { message: preview.message } : {}) };
    }
    for (const edge of outgoing.get(id) ?? []) {
      const target = edge.target.node_id;
      const count = remaining.get(target)! - 1;
      remaining.set(target, count);
      if (!count) queue.push(target);
    }
    remaining.delete(id);
  }
  for (const id of remaining.keys()) {
    result.nodeResults[id] = { status: 'unknown', inputShapes: [], outputShapes: [], message: 'Shape depends on a graph cycle' };
    for (const edge of incoming.get(id) ?? []) result.edgeResults[edge.id] = { status: 'unknown' };
  }
  return result;
}
