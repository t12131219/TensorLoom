import torch
from torch import nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, normalized_shape: int = 256, eps: float = 1e-6) -> None:
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(normalized_shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class GroupedQueryAttention(nn.Module):
    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 16,
        num_kv_heads: int = 4,
        head_dim: int = 16,
        window_size: int = 1024,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.window_size = window_size
        self.q_proj = nn.Linear(embed_dim, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, embed_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        repeats = self.num_heads // self.num_kv_heads
        k = k.repeat_interleave(repeats, dim=1)
        v = v.repeat_interleave(repeats, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(bsz, seq_len, -1))


class SparseMoE(nn.Module):
    def __init__(
        self,
        in_features: int = 256,
        hidden_features: int = 512,
        num_experts: int = 8,
        top_k: int = 2,
        shared_experts: int = 1,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.hidden_features = hidden_features
        self.num_experts = num_experts
        self.top_k = top_k
        self.shared_experts = shared_experts
        self.router = nn.Linear(in_features, num_experts, bias=False)
        self.w_gate = nn.Linear(in_features, hidden_features, bias=False)
        self.w_up = nn.Linear(in_features, hidden_features, bias=False)
        self.w_down = nn.Linear(hidden_features, in_features, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _ = self.router(x)
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class LlamaMoEBlock(nn.Module):
    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 16,
        num_kv_heads: int = 4,
        hidden_features: int = 512,
        num_experts: int = 8,
        top_k: int = 2,
    ) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(embed_dim)
        self.self_attn = GroupedQueryAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=embed_dim // num_heads,
        )
        self.ffn_norm = RMSNorm(embed_dim)
        self.moe_ffn = SparseMoE(
            in_features=embed_dim,
            hidden_features=hidden_features,
            num_experts=num_experts,
            top_k=top_k,
            shared_experts=1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.attn_norm(x))
        x = x + self.moe_ffn(self.ffn_norm(x))
        return x


class LlamaGqaMoe(nn.Module):
    def __init__(
        self,
        vocab_size: int = 2048,
        embed_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 16,
        num_kv_heads: int = 4,
    ) -> None:
        super().__init__()
        self.tok_embeddings = nn.Embedding(vocab_size, embed_dim)
        self.layers = nn.ModuleList(
            [
                LlamaMoEBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    num_kv_heads=num_kv_heads,
                    hidden_features=embed_dim * 2,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = RMSNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.tok_embeddings(tokens)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.final_norm(x))
