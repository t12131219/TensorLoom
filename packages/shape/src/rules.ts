import {
  checkDivisible, combineStatuses, dimOp, dimsEqual, evalDim, parseDim, shapeProduct,
  type DimExpr, type DimInput, type ShapeInput, type ShapeStatus, type SymbolicShape,
} from './expr.js';
export { einopsRule, type AxisMappingEdge } from './einops.js';

export interface ShapeRuleResult {
  status: ShapeStatus;
  outputShape?: SymbolicShape;
  message?: string;
}

type Params = Readonly<Record<string, unknown>>;
const mismatch = (message: string): ShapeRuleResult => ({ status: 'mismatch', message });
const unknown = (message: string): ShapeRuleResult => ({ status: 'unknown', message });
const integer = (value: unknown, min = 1): value is number => Number.isSafeInteger(value) && (value as number) >= min;
const pair = (value: unknown, min = 1): [number, number] | undefined => {
  if (integer(value, min)) return [value, value];
  if (Array.isArray(value) && value.length === 2 && value.every(item => integer(item, min))) return [value[0], value[1]];
};
const metric = (value: number) => Number.isSafeInteger(value) ? value : undefined;

export function effectiveReceptiveField(kernelSize: number, dilation = 1): number {
  return 1 + (kernelSize - 1) * dilation;
}

export function cumulativeReceptiveField(layers: readonly {
  kernel_size: number | readonly [number, number];
  dilation?: number | readonly [number, number];
  stride?: number | readonly [number, number];
}[]): [number, number] {
  const field: [number, number] = [1, 1];
  const jump = [1, 1];
  for (const layer of layers) {
    const kernel = pair(layer.kernel_size);
    const dilation = pair(layer.dilation ?? 1);
    const stride = pair(layer.stride ?? 1);
    if (!kernel || !dilation || !stride) throw new RangeError('Expected positive kernel, dilation and stride');
    for (const axis of [0, 1] as const) {
      field[axis] += (effectiveReceptiveField(kernel[axis], dilation[axis]) - 1) * jump[axis];
      jump[axis] *= stride[axis];
    }
  }
  return field;
}

export function conv2dRule(inputShape: ShapeInput, params: Params): ShapeRuleResult & {
  receptiveField?: [number, number]; parameterCount?: number; forwardFlops?: DimExpr;
} {
  if (inputShape.length !== 4 && inputShape.length !== 3) return mismatch('Conv2d requires NCHW or CHW input');
  const { in_channels: input, out_channels: output, kernel_size, stride = 1, padding = 0, dilation = 1, groups = 1, bias = true } = params;
  if (input === undefined || output === undefined || kernel_size === undefined) return unknown('Conv2d requires channel counts and kernel_size');
  const kernel = pair(kernel_size);
  const step = pair(stride);
  const dil = pair(dilation);
  const pad = pair(padding === 'valid' ? 0 : padding, 0);
  if (!integer(input) || !integer(output) || !integer(groups) || !kernel || !step || !dil ||
      (!pad && padding !== 'same') || typeof bias !== 'boolean') return mismatch('Invalid Conv2d parameters');
  if (input % groups || output % groups) return mismatch('Conv2d channel counts must be divisible by groups');
  const channelStatus = dimsEqual(inputShape.at(-3)!, input);
  if (channelStatus === 'mismatch') return mismatch('Conv2d in_channels contradicts the input channel dimension');
  if (padding === 'same' && step.some(size => size !== 1)) return mismatch('Conv2d same padding requires stride 1');
  const receptiveField: [number, number] = [effectiveReceptiveField(kernel[0], dil[0]), effectiveReceptiveField(kernel[1], dil[1])];
  if (!receptiveField.every(Number.isSafeInteger) || pad?.some(size => !Number.isSafeInteger(2 * size))) {
    return unknown('Conv2d spatial settings exceed safe integer precision');
  }
  const spatial = inputShape.slice(-2).map((inputDim, axis) => {
    if (!pad) return parseDim(inputDim);
    const padded = dimOp('add', parseDim(inputDim), parseDim(2 * pad[axis]));
    const numerator = dimOp('sub', padded, parseDim(receptiveField[axis]));
    return dimOp('add', dimOp('floordiv', numerator, parseDim(step[axis])), parseDim(1));
  });
  const sizes = spatial.map(dim => evalDim(dim));
  if (sizes.some(size => size !== undefined && size <= 0)) return mismatch('Conv2d output spatial dimensions must be positive');
  const outputShape = [...inputShape.slice(0, -3).map(parseDim), parseDim(output), ...spatial];
  const taps = input / groups * kernel[0] * kernel[1];
  const workPerElement = metric(2 * taps - 1 + Number(bias));
  const status = sizes.includes(undefined) ? 'unknown' : channelStatus;
  return {
    status, outputShape, receptiveField, parameterCount: metric(output * (taps + Number(bias))),
    forwardFlops: workPerElement === undefined ? undefined : dimOp('mul', shapeProduct(outputShape), parseDim(workPerElement)),
    ...(status === 'unknown' ? { message: 'Conv2d channel or spatial constraints depend on symbolic dimensions' } : {}),
  };
}

export function linearRule(inputShape: ShapeInput, params: Params): ShapeRuleResult {
  const { in_features: input, out_features: output } = params;
  if (!inputShape.length) return mismatch('Linear requires at least one dimension');
  if (input === undefined || output === undefined) return unknown('Linear requires in_features and out_features');
  if (!integer(input, 0) || !integer(output, 0)) return mismatch('Invalid Linear feature counts');
  const status = dimsEqual(inputShape.at(-1)!, input);
  return status === 'mismatch' ? mismatch('Linear in_features contradicts the last input dimension')
    : { status, outputShape: [...inputShape.slice(0, -1).map(parseDim), parseDim(output)] };
}

export function attentionGqaRule(inputShape: ShapeInput, params: Params): ShapeRuleResult & {
  head_dim?: number; q_per_kv?: number; kv_cache_reduction_ratio?: number;
} {
  const { embed_dim: width, num_heads: heads, num_kv_heads: kvHeads = heads } = params;
  if (inputShape.length < 2) return mismatch('Attention requires sequence and embedding dimensions');
  if (width === undefined || heads === undefined) return unknown('Attention requires embed_dim and num_heads');
  if (!integer(width) || !integer(heads) || !integer(kvHeads) || heads % kvHeads || width % heads) {
    return mismatch('Attention requires num_heads divisible by num_kv_heads and embed_dim divisible by num_heads');
  }
  const status = dimsEqual(inputShape.at(-1)!, width);
  if (status === 'mismatch') return mismatch('Attention embed_dim contradicts the last input dimension');
  return { status, outputShape: [...inputShape.slice(0, -1).map(parseDim), parseDim(width)],
    head_dim: width / heads, q_per_kv: heads / kvHeads, kv_cache_reduction_ratio: 1 - kvHeads / heads };
}

export function mlpMoeRule(inputShape: ShapeInput, params: Params): ShapeRuleResult & {
  totalParameters?: number; activeParametersPerToken?: number; data_dependent?: boolean;
} {
  const { in_features: input, hidden_features: hidden, out_features: output = input,
    num_experts: experts, top_k: topK = 1, shared_experts: shared = 0, bias = false, router_bias: routerBias = false } = params;
  if (input === undefined || hidden === undefined) return unknown('SwiGLU requires in_features and hidden_features');
  if (!integer(hidden) || typeof bias !== 'boolean' || typeof routerBias !== 'boolean' ||
      (experts !== undefined && (!integer(experts) || !integer(topK) || topK > experts || !integer(shared, 0)))) {
    return mismatch('Invalid SwiGLU or MoE parameters');
  }
  const shape = linearRule(inputShape, { in_features: input, out_features: output });
  if (shape.status === 'mismatch') return shape;
  const expert = 2 * Number(input) * hidden + hidden * Number(output) + Number(bias) * (2 * hidden + Number(output));
  const router = experts === undefined ? 0 : (Number(input) + Number(routerBias)) * Number(experts);
  return { ...shape, totalParameters: metric(expert * (experts === undefined ? 1 : Number(experts) + Number(shared)) + router),
    activeParametersPerToken: metric(expert * (experts === undefined ? 1 : Number(topK) + Number(shared)) + router),
    data_dependent: experts !== undefined };
}

export function normActRule(inputShape: ShapeInput, params: Params): ShapeRuleResult & { normalizedAxes?: number[] } {
  const { normalized_shape: normalized, num_features: features, num_groups: groups, num_channels: channels } = params;
  const kind = String(params.kind ?? params.type ?? (groups !== undefined ? 'groupnorm' : features !== undefined ? 'batchnorm' : 'layernorm'))
    .replaceAll('_', '').toLowerCase();
  const shape = inputShape.map(parseDim);
  if (kind === 'layernorm' || kind === 'rmsnorm') {
    if (normalized === undefined) return unknown('Normalization requires normalized_shape');
    const dims = Array.isArray(normalized) ? normalized : [normalized];
    if (!dims.length || dims.length > shape.length || !dims.every(dim => integer(dim, 0))) return mismatch('Invalid normalized_shape');
    const normalizedAxes = dims.map((_, axis) => shape.length - dims.length + axis);
    const status = combineStatuses(...normalizedAxes.map((axis, i) => dimsEqual(shape[axis], dims[i])));
    return status === 'mismatch' ? mismatch('normalized_shape contradicts the trailing input dimensions')
      : { status, outputShape: shape, normalizedAxes };
  }
  const group = kind === 'groupnorm';
  if (!group && !/^batchnorm(?:[123]d)?$/.test(kind)) return unknown('Unsupported normalization');
  const rank = shape.length;
  if (rank < 2 || (kind === 'batchnorm1d' && rank > 3) ||
      (kind === 'batchnorm2d' && rank !== 4) || (kind === 'batchnorm3d' && rank !== 5)) return mismatch('Invalid normalization input rank');
  const expected = group ? channels ?? features : features;
  if (expected !== undefined && !integer(expected)) return mismatch('Invalid normalization channel count');
  if (group && groups === undefined) return unknown('GroupNorm requires num_groups');
  if (group && !integer(groups)) return mismatch('Invalid num_groups');
  const status = combineStatuses(expected === undefined ? 'unknown' : dimsEqual(shape[1], expected),
    group ? checkDivisible((expected ?? shape[1]) as DimInput, groups as number) : 'compatible');
  const normalizedAxes = shape.map((_, axis) => axis).filter(axis => axis !== (group ? 0 : 1));
  return status === 'mismatch' ? mismatch('Normalization channels contradict the input or num_groups')
    : { status, outputShape: shape, normalizedAxes };
}

export function rlHeadRule(inputShape: ShapeInput, params: Params): ShapeRuleResult & {
  action_shape?: SymbolicShape; value_shape?: SymbolicShape; entropy?: number;
} {
  const input = params.in_features ?? params.input_dim;
  const { action_dim: actions, log_std: logStd } = params;
  const shape = linearRule(inputShape, { in_features: input, out_features: actions });
  if (shape.status === 'mismatch' || !shape.outputShape) return shape;
  if (!integer(actions)) return mismatch('action_dim must be positive');
  const values = Array.isArray(logStd) ? logStd : [logStd];
  if (logStd !== undefined && ((!values.every(value => typeof value === 'number' && Number.isFinite(value))) ||
      (Array.isArray(logStd) && values.length !== actions))) return mismatch('log_std must be a finite scalar or one value per action');
  const entropy = logStd === undefined ? undefined : actions * 0.5 * Math.log(2 * Math.PI * Math.E)
    + (Array.isArray(logStd) ? values.reduce((sum: number, value: number) => sum + value, 0) : actions * Number(logStd));
  return { ...shape, action_shape: shape.outputShape, value_shape: [...shape.outputShape.slice(0, -1), parseDim(1)], entropy };
}
