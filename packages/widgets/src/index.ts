import { AttentionGqaWidget } from './AttentionGqaWidget.js';
import { ConvReceptiveWidget } from './ConvReceptiveWidget.js';
import { EinopsWirerWidget } from './EinopsWirerWidget.js';
import { MlpMoeWidget } from './MlpMoeWidget.js';
import { NormActWidget } from './NormActWidget.js';
import { RlHeadWidget } from './RlHeadWidget.js';
import { registerWidget } from './registry.js';

registerWidget({
  id: 'attention_gqa',
  version: '1.0.0',
  title: 'Attention / Mask / GQA',
  shortLabel: 'Attn',
  matchKinds: ['attention', 'mha', 'gqa', 'transformerblock'],
  component: AttentionGqaWidget,
});

registerWidget({
  id: 'einops_wirer',
  version: '1.0.0',
  title: 'Einops / Reshape Wirer',
  shortLabel: 'Einops',
  matchKinds: ['einops', 'rearrange', 'reshape', 'flatten'],
  component: EinopsWirerWidget,
});

registerWidget({
  id: 'conv_receptive',
  version: '1.0.0',
  title: 'Conv2d & Receptive Field',
  shortLabel: 'Conv',
  matchKinds: ['conv'],
  component: ConvReceptiveWidget,
});

registerWidget({
  id: 'mlp_moe',
  version: '1.0.0',
  title: 'MLP / SwiGLU / MoE',
  shortLabel: 'MLP/MoE',
  matchKinds: ['mlp', 'moe', 'linear', 'swiglu', 'ffn'],
  component: MlpMoeWidget,
});

registerWidget({
  id: 'norm_act',
  version: '1.0.0',
  title: 'Norm & Activation',
  shortLabel: 'Norm/Act',
  matchKinds: ['norm', 'relu', 'gelu', 'silu', 'tanh'],
  component: NormActWidget,
});

registerWidget({
  id: 'rl_head',
  version: '1.0.0',
  title: 'RL Policy / Value Head',
  shortLabel: 'RL Head',
  matchKinds: ['actor', 'critic', 'policy', 'value'],
  component: RlHeadWidget,
});

export * from './registry.js';
export { AttentionGqaWidget } from './AttentionGqaWidget.js';
export { ConvReceptiveWidget } from './ConvReceptiveWidget.js';
export { EinopsWirerWidget } from './EinopsWirerWidget.js';
export { MlpMoeWidget } from './MlpMoeWidget.js';
export { NormActWidget } from './NormActWidget.js';
export { RlHeadWidget } from './RlHeadWidget.js';
export { DeclarativeWidget, type DeclarativeWidgetSchema } from './DeclarativeWidget.js';
