import type { GraphIR } from '@tensorloom/protocol';
import type { ProfileResult } from '../api.js';
import type { LayoutNode } from '../layout/elkLayout.js';

export const metrics = {
  parameter_count: 'Params',
  forward_flops: 'FLOPs',
  activation_bytes: 'Activation Memory',
  forward_ms: '⚡ Real Latency (ms)',
  memory_mb: '⚡ Peak Memory (MB)',
  grad_norm: '⚡ Grad Norm',
} as const;
export type Metric = keyof typeof metrics;
export type Call = GraphIR['call_occurrences'][number];
export type Definition = GraphIR['module_definitions'][number];

export function metricValue(
  call: Call,
  definition: Definition | undefined,
  metric: Metric,
  profile?: ProfileResult,
) {
  if (metric === 'forward_ms' || metric === 'memory_mb' || metric === 'grad_norm') {
    const entry = profile?.modules[call.id] ?? profile?.modules[call.module_definition_id];
    const v = entry?.[metric];
    return typeof v === 'number' && Number.isFinite(v) ? v : undefined;
  }
  return metric === 'parameter_count' ? definition?.parameter_count : call.metrics?.[metric];
}

export function nodeMetric(
  node: LayoutNode,
  definitions: Map<string, Definition>,
  metric: Metric,
  profile?: ProfileResult,
  graph?: GraphIR,
) {
  const seen = new Set<string>();
  let total: number | undefined;
  for (const call of node.calls) {
    if (metric === 'parameter_count' && seen.has(call.module_definition_id)) continue;
    seen.add(call.module_definition_id);
    let value = metricValue(call, definitions.get(call.module_definition_id), metric, profile);
    if (value === undefined && graph && metric !== 'parameter_count') {
      const prefixDot = `${call.module_definition_id}.`;
      const prefixSlash = `${call.module_definition_id}/`;
      let childSum: number | undefined;
      for (const other of graph.call_occurrences) {
        if (other.id === call.id) continue;
        if (!other.module_definition_id.startsWith(prefixDot) && !other.module_definition_id.startsWith(prefixSlash)) continue;
        const cv = metricValue(other, definitions.get(other.module_definition_id), metric, profile);
        if (cv !== undefined) childSum = (childSum ?? 0) + cv;
      }
      value = childSum;
    }
    if (value !== undefined) total = (total ?? 0) + value;
  }
  return total;
}

export function formatMetricValue(metric: Metric, value: number): string {
  if (metric === 'forward_ms') return `${value.toFixed(2)}ms`;
  if (metric === 'memory_mb') return `${value.toFixed(1)}MB`;
  if (metric === 'grad_norm') return value.toExponential(1);
  return Intl.NumberFormat('en', { notation: 'compact' }).format(value);
}

export function callName(call: Call) {
  const raw = call.module_definition_id.split('/').at(-1) ?? call.id;
  try {
    return decodeURIComponent(raw);
  } catch {
    return raw;
  }
}

export function inlineParamSummary(kind: string, kwargs?: Record<string, unknown>): string | undefined {
  if (!kwargs) return undefined;
  const k = kind.toLowerCase();
  if (k.includes('attention') && kwargs.num_heads !== undefined) {
    const parts = [`heads: ${kwargs.num_heads}`];
    if (kwargs.num_kv_heads !== undefined) parts.push(`kv: ${kwargs.num_kv_heads}`);
    if (kwargs.head_dim !== undefined) parts.push(`dim: ${kwargs.head_dim}`);
    return parts.join(' · ');
  }
  if (k.includes('moe') && kwargs.num_experts !== undefined) {
    return `experts: ${kwargs.num_experts} · top_k: ${kwargs.top_k ?? 2}`;
  }
  if (k.includes('conv') && kwargs.kernel_size !== undefined) {
    return `k=${kwargs.kernel_size} · s=${kwargs.stride ?? 1} · p=${kwargs.padding ?? 0}`;
  }
  return undefined;
}

export function tensorShape(tensor: Call['inputs'][number]) {
  return `[${tensor.shape.join(' × ')}]`;
}
