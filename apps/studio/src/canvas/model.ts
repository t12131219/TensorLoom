import type { GraphIR } from '@tensorloom/protocol';
import type { LayoutNode } from '../layout/elkLayout.js';

export const metrics = {
  parameter_count: 'Params',
  forward_flops: 'FLOPs',
  activation_bytes: 'Activation Memory',
} as const;
export type Metric = keyof typeof metrics;
export type Call = GraphIR['call_occurrences'][number];
export type Definition = GraphIR['module_definitions'][number];

export function metricValue(call: Call, definition: Definition | undefined, metric: Metric) {
  return metric === 'parameter_count' ? definition?.parameter_count : call.metrics?.[metric];
}

export function nodeMetric(node: LayoutNode, definitions: Map<string, Definition>, metric: Metric) {
  const seen = new Set<string>();
  let total: number | undefined;
  for (const call of node.calls) {
    if (metric === 'parameter_count' && seen.has(call.module_definition_id)) continue;
    seen.add(call.module_definition_id);
    const value = metricValue(call, definitions.get(call.module_definition_id), metric);
    if (value !== undefined) total = (total ?? 0) + value;
  }
  return total;
}

export function callName(call: Call) {
  const raw = call.module_definition_id.split('/').at(-1) ?? call.id;
  try { return decodeURIComponent(raw); } catch { return raw; }
}

export function tensorShape(tensor: Call['inputs'][number]) {
  return `[${tensor.shape.join(' × ')}]`;
}
