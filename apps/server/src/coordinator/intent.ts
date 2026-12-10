import { validator, type GraphIR, type GraphPatchIntent } from '@tensorloom/protocol';
import { CoordinatorError } from './error.js';

type Operation = GraphPatchIntent['staging_ops'][number];
type Remove = Extract<Operation, { op: 'remove_node' }>;
type Add = Extract<Operation, { op: 'add_node' }>;
type Connect = Extract<Operation, { op: 'connect' }>;
type SetParam = Extract<Operation, { op: 'set_init_kwarg' }>;
export type PatchOperation = Operation | (Omit<Add, 'op'> & { op: 'replace_module' })
  | (Omit<Connect, 'op'> & { op: 'add_edge' }) | (Omit<SetParam, 'op'> & { op: 'update_params' })
  | (Omit<Remove, 'op'> & { op: 'update_params'; params: Record<string, unknown> });
export type PatchIntent = Omit<GraphPatchIntent, 'staging_ops'> & {
  staging_ops: (PatchOperation & { expected_ast_hash?: string; ast_hash?: string })[];
  expected_ast_hashes?: Record<string, string>;
};
const validate = validator('patch-intent');
const isObject = (value: unknown): value is Record<string, unknown> => !!value && typeof value === 'object' && !Array.isArray(value);
const isHash = (value: unknown) => typeof value === 'string' && /^[a-f0-9]{64}$/.test(value);
const invalid = (message: string) => new CoordinatorError(400, 'INVALID_PATCH_INTENT', message);

export function validateIntent(value: unknown): PatchIntent {
  if (!isObject(value) || !Array.isArray(value.staging_ops)) throw invalid('Expected a GraphPatchIntent');
  const { expected_ast_hashes, ...intent } = value;
  if ('expected_ast_hashes' in value && (!isObject(expected_ast_hashes) || !Object.values(expected_ast_hashes).every(isHash))) {
    throw invalid('Expected a map of node IDs to AST hashes');
  }
  const ops = value.staging_ops.flatMap((input: unknown) => {
    if (!isObject(input)) throw invalid('Expected a staging operation');
    const { expected_ast_hash, ast_hash, ...op } = input;
    if (('expected_ast_hash' in input && !isHash(expected_ast_hash)) || ('ast_hash' in input && !isHash(ast_hash)) ||
        (expected_ast_hash && ast_hash && expected_ast_hash !== ast_hash)) throw invalid('Expected a single valid AST hash');
    if ((expected_ast_hash || ast_hash) && typeof op.node_id !== 'string') throw invalid('Use expected_ast_hashes for edge endpoints');
    if (op.op === 'replace_module') return [{ ...op, op: 'add_node' }];
    if (op.op === 'add_edge') return [{ ...op, op: 'connect' }];
    if (op.op === 'update_params') {
      if (!('params' in op)) return [{ ...op, op: 'set_init_kwarg' }];
      if (!isObject(op.params) || !Object.keys(op.params).length || Object.keys(op).some((key) => !['op', 'node_id', 'params'].includes(key))) {
        throw invalid('Expected a nonempty params object');
      }
      return Object.entries(op.params).map(([key, value]) => ({ op: 'set_init_kwarg', node_id: op.node_id, key, value }));
    }
    return [op];
  });
  if (!validate({ ...intent, staging_ops: ops })) throw invalid(JSON.stringify(validate.errors));
  return value as PatchIntent;
}

export function patchTargets(intent: PatchIntent, graph: GraphIR) {
  const targets = new Map<string, { source_anchor: GraphIR['call_occurrences'][number]['source_anchor']; ast_hash: string; definitionId: string; kind: string; localCall?: Pick<GraphIR['call_occurrences'][number], 'source_anchor' | 'ast_hash'> }>();
  const hashes = new Map(Object.entries(intent.expected_ast_hashes ?? {}));
  const ids = new Set(hashes.keys());
  for (const op of intent.staging_ops) {
    if ('node_id' in op && op.op !== 'add_node') {
      ids.add(op.node_id);
      const hash = op.expected_ast_hash ?? op.ast_hash;
      if (hash) {
        if (hashes.has(op.node_id) && hashes.get(op.node_id) !== hash) throw invalid(`Conflicting AST hashes for ${op.node_id}`);
        hashes.set(op.node_id, hash);
      }
    }
    if ('edge' in op) {
      ids.add(op.edge.source.node_id);
      ids.add(op.edge.target.node_id);
    }
    if (op.op === 'disconnect') {
      const edge = graph.edges.find((edge) => edge.id === op.edge_id);
      if (!edge) throw invalid(`Unknown edge ${op.edge_id}`);
      ids.add(edge.source.node_id);
      ids.add(edge.target.node_id);
    }
  }
  for (const id of ids) {
    const call = graph.call_occurrences.find((node) => node.id === id);
    const definition = graph.module_definitions.find((node) => node.id === (call?.module_definition_id ?? id));
    const evidence = call ?? definition;
    if (!evidence || !definition) throw invalid(`Unknown target node ${id}`);
    if (hashes.has(id) && hashes.get(id) !== evidence.ast_hash) {
      throw new CoordinatorError(409, 'STALE_AST_HASH', `AST hash changed for ${id}`);
    }
    const localCall = call ?? graph.call_occurrences.find((item) =>
      item.module_definition_id === definition.id && !item.source_anchor.file.startsWith('torch/'));
    targets.set(id, {
      source_anchor: evidence.source_anchor, ast_hash: evidence.ast_hash, definitionId: definition.id, kind: definition.kind,
      ...(localCall && { localCall: { source_anchor: localCall.source_anchor, ast_hash: localCall.ast_hash } }),
    });
  }
  return Object.fromEntries(targets);
}
