import type { GraphIR } from '@tensorloom/protocol';

type ParameterValue = string | number | boolean | readonly number[];
interface Component {
  id: string;
  category: string;
  description: string;
  widgetId: string;
  defaultParams: Record<string, ParameterValue>;
}

const presets = [
  { id: 'attention_gqa', category: 'attention', description: 'Grouped-query attention with shared key and value heads.', widgetId: 'attention_gqa', defaultParams: { embed_dim: 256, num_heads: 8, num_kv_heads: 2, bias: false } },
  { id: 'swiglu_mlp', category: 'feed_forward', description: 'Feed-forward block with a SwiGLU gate.', widgetId: 'swiglu_mlp', defaultParams: { in_features: 256, hidden_features: 768, bias: false } },
  { id: 'rmsnorm', category: 'normalization', description: 'Root mean square normalization.', widgetId: 'rmsnorm', defaultParams: { normalized_shape: 256, eps: 1e-6 } },
  { id: 'moe_router', category: 'routing', description: 'Routes tokens to the highest-scoring experts.', widgetId: 'moe_router', defaultParams: { in_features: 256, num_experts: 8, top_k: 2 } },
  { id: 'einops_reshape', category: 'shape', description: 'Rearranges tensor axes with an einops pattern.', widgetId: 'einops_reshape', defaultParams: { pattern: 'b c h w -> b (h w) c' } },
  { id: 'conv2d', category: 'convolution', description: 'Applies a two-dimensional convolution.', widgetId: 'conv2d', defaultParams: { in_channels: 3, out_channels: 16, kernel_size: 3, stride: 1, padding: 1, bias: true } },
] satisfies Component[];

export function listComponents(graph?: GraphIR) {
  const custom = new Map<string, object>();
  for (const definition of graph?.module_definitions ?? []) {
    const { target, kind, init_signature, init_kwargs, source_anchor, ast_hash } = definition;
    const external = target.startsWith('torch.') || target.startsWith('torch:');
    if (external || custom.has(target)) continue;
    custom.set(target, {
      id: target, target, label: kind, category: 'custom', description: `${kind} from ${source_anchor.file}`,
      widgetId: 'custom_module', defaultParams: init_kwargs ?? {}, initSignature: init_signature ?? [], sourceAnchor: source_anchor, astHash: ast_hash,
    });
  }
  return { presets, custom: [...custom.values()] };
}
