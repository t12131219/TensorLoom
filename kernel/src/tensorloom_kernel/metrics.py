"""Forward FLOP estimates and logical output tensor sizes for module calls."""

from math import prod

from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode


class CoverageTracker(TorchDispatchMode):
    """Detect tensor operations outside modules with supported FLOP formulas."""

    def __init__(self):
        super().__init__()
        self.modeled_depth = 0
        self.unmodeled = False

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if not self.modeled_depth:
            self.unmodeled = True
        return func(*args, **(kwargs or {}))


def linear(module, output):
    return output.numel() * (2 * module.in_features - 1 + int(module.bias is not None)) if module.in_features else 0


def conv2d(module, output):
    terms = module.in_channels // module.groups * prod(module.kernel_size)
    return output.numel() * (2 * terms - 1 + int(module.bias is not None))


def attention(module, args, kwargs, output):
    query, key, value = (args[i] if i < len(args) else kwargs[name]
                         for i, name in enumerate(("query", "key", "value")))
    batch_first = module.batch_first and query.ndim == 3
    seq_dim = 1 if batch_first else 0
    batch = query.shape[0 if batch_first else 1] if query.ndim == 3 else 1
    queries, keys = query.shape[seq_dim], key.shape[seq_dim]
    width = module.embed_dim
    bias = int(module.in_proj_bias is not None)
    projections = sum(tensor.numel() // tensor.shape[-1] * width * (2 * tensor.shape[-1] - 1 + bias)
                      for tensor in (query, key, value))
    keys += int(module.add_zero_attn) + int(module.bias_k is not None)
    # Include score products, scaling, softmax, and the weighted value product.
    head_width = width // module.num_heads
    scores = batch * module.num_heads * queries * keys * (2 * head_width + 5)
    weighted_values = batch * queries * width * max(0, 2 * keys - 1)
    return projections + scores + weighted_values + linear(module.out_proj, output)


ELEMENTWISE = {nn.ReLU: 1, nn.GELU: 8, nn.Tanh: 5, nn.Sigmoid: 4, nn.Identity: 0, nn.Dropout: 0}
SUPPORTED = {*ELEMENTWISE, nn.Linear, nn.Conv2d, nn.MultiheadAttention, nn.LayerNorm, nn.BatchNorm2d,
             nn.Embedding, nn.AdaptiveAvgPool2d, nn.Flatten}


def forward_flops(module, args, kwargs, output):
    kind = type(module)
    if kind is nn.MultiheadAttention:
        return attention(module, args, kwargs, output)
    if kind is nn.Linear:
        return linear(module, output)
    if kind is nn.Conv2d:
        return conv2d(module, output)
    if kind is nn.LayerNorm:
        features = prod(module.normalized_shape)
        groups = output.numel() // features if features else 0
        return groups * (features * (5 + int(module.weight is not None) + int(module.bias is not None)) + 3)
    if kind is nn.BatchNorm2d:
        return output.numel() * (2 + 3 * int(module.running_mean is None))
    if kind is nn.AdaptiveAvgPool2d:
        input_tensor = args[0] if args else kwargs["input"]
        if not output.numel():
            return 0
        height, width = input_tensor.shape[-2:]
        out_h, out_w = output.shape[-2:]
        # Overlapping adaptive bins may read an input element more than once.
        def bin_sizes(length, bins):
            return sum(((i + 1) * length + bins - 1) // bins - i * length // bins for i in range(bins))

        return prod(output.shape[:-2]) * bin_sizes(height, out_h) * bin_sizes(width, out_w)
    return output.numel() * ELEMENTWISE.get(kind, 0)
