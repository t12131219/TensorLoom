export const scaffoldHelpers = {
  attentiongqa: `class GroupedQueryAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, num_kv_heads, bias=False, is_causal=False):
        super().__init__()
        if min(embed_dim, num_heads, num_kv_heads) <= 0 or embed_dim % num_heads or num_heads % num_kv_heads:
            raise ValueError("Invalid grouped-query attention dimensions")
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = embed_dim // num_heads
        self.is_causal = is_causal
        self.query = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.key = nn.Linear(embed_dim, num_kv_heads * self.head_dim, bias=bias)
        self.value = nn.Linear(embed_dim, num_kv_heads * self.head_dim, bias=bias)
        self.output = nn.Linear(embed_dim, embed_dim, bias=bias)

    def forward(self, x):
        q = self.query(x).unflatten(-1, (self.num_heads, self.head_dim)).transpose(-2, -3)
        k = self.key(x).unflatten(-1, (self.num_kv_heads, self.head_dim)).transpose(-2, -3)
        v = self.value(x).unflatten(-1, (self.num_kv_heads, self.head_dim)).transpose(-2, -3)
        repeats = self.num_heads // self.num_kv_heads
        y = F.scaled_dot_product_attention(q, k.repeat_interleave(repeats, -3),
                                           v.repeat_interleave(repeats, -3), is_causal=self.is_causal)
        return self.output(y.transpose(-2, -3).flatten(-2))`,
  swiglumlp: `class SwiGLUMLP(nn.Module):
    def __init__(self, in_features, hidden_features, out_features=None, bias=False):
        super().__init__()
        self.gate = nn.Linear(in_features, hidden_features, bias=bias)
        self.up = nn.Linear(in_features, hidden_features, bias=bias)
        self.down = nn.Linear(hidden_features, in_features if out_features is None else out_features, bias=bias)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))`,
  moerouter: `class SparseMoE(nn.Module):
    def __init__(self, in_features, num_experts, top_k, hidden_features=None, out_features=None,
                 shared_experts=0, bias=False, router_bias=False):
        super().__init__()
        if not 1 <= top_k <= num_experts or shared_experts < 0:
            raise ValueError("Invalid MoE expert counts")
        hidden = 4 * in_features if hidden_features is None else hidden_features
        output = in_features if out_features is None else out_features
        self.top_k = top_k
        self.router = nn.Linear(in_features, num_experts, bias=router_bias)
        self.gate = self._weights(num_experts, in_features, hidden)
        self.up = self._weights(num_experts, in_features, hidden)
        self.down = self._weights(num_experts, hidden, output)
        self.gate_bias = nn.Parameter(torch.zeros(num_experts, hidden)) if bias else None
        self.up_bias = nn.Parameter(torch.zeros(num_experts, hidden)) if bias else None
        self.down_bias = nn.Parameter(torch.zeros(num_experts, output)) if bias else None
        self.shared = nn.ModuleList(SwiGLUMLP(in_features, hidden, output, bias) for _ in range(shared_experts))

    @staticmethod
    def _weights(experts, inputs, outputs):
        weight = nn.Parameter(torch.empty(experts, inputs, outputs))
        nn.init.uniform_(weight, -inputs ** -0.5, inputs ** -0.5)
        return weight

    def forward(self, x):
        scores, indices = self.router(x).topk(self.top_k, dim=-1)
        coefficients = scores.softmax(dim=-1)
        gate = torch.einsum("...i,...kih->...kh", x, self.gate[indices])
        up = torch.einsum("...i,...kih->...kh", x, self.up[indices])
        if self.gate_bias is not None:
            gate = gate + self.gate_bias[indices]
            up = up + self.up_bias[indices]
        routed = torch.einsum("...kh,...kho->...ko", F.silu(gate) * up, self.down[indices])
        if self.down_bias is not None:
            routed = routed + self.down_bias[indices]
        output = (coefficients.unsqueeze(-1) * routed).sum(dim=-2)
        for expert in self.shared:
            output = output + expert(x)
        return output`,
  einopsreshape: `class Rearrange(nn.Module):
    def __init__(self, input_axes, output_axes, axis_sizes):
        super().__init__()
        self.input_axes = input_axes
        self.output_axes = output_axes
        self.axis_sizes = axis_sizes

    def forward(self, x):
        input_axes = self.input_axes
        output_axes = self.output_axes
        if ["..."] in input_axes:
            count = x.ndim - len(input_axes) + 1
            if count < 0:
                raise ValueError("Input rank contradicts rearrange ellipsis")
            axes = [f"@{i}" for i in range(count)]
            def expand(groups):
                result = []
                for group in groups:
                    if group == ["..."]:
                        result.extend([axis] for axis in axes)
                    else:
                        result.append([part for axis in group for part in (axes if axis == "..." else [axis])])
                return result
            input_axes, output_axes = expand(input_axes), expand(output_axes)
        if x.ndim != len(input_axes):
            raise ValueError("Input rank contradicts rearrange pattern")
        dimensions = []
        names = []
        for size, group in zip(x.shape, input_axes):
            sizes = [1 if axis == "1" else self.axis_sizes.get(axis, -1) for axis in group]
            known = math.prod(length for length in sizes if length != -1)
            if sizes.count(-1) == 1 and known and size % known == 0:
                sizes[sizes.index(-1)] = size // known
            if -1 in sizes or math.prod(sizes) != size:
                raise ValueError("Input dimension contradicts rearrange axis sizes")
            for axis, length in zip(group, sizes):
                if axis != "1":
                    names.append(axis)
                    dimensions.append(length)
        order = [names.index(axis) for group in output_axes for axis in group if axis != "1"]
        sizes = dict(zip(names, dimensions))
        target = [math.prod(sizes[axis] for axis in group if axis != "1") for group in output_axes]
        return x.reshape(dimensions).permute(order).reshape(target)`,
} as const;
