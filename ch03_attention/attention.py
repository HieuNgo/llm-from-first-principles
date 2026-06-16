"""Self-attention, from first principles.

Implements scaled dot-product attention and causal multi-head attention in plain
PyTorch, without using ``nn.MultiheadAttention`` or ``F.scaled_dot_product_attention``.
The point is to make every step explicit: the projections, the scaling, the causal
mask, the softmax, and the head split/merge.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Attention(Q, K, V) = softmax(Q Kᵀ / sqrt(d_k)) V.

    Shapes (``...`` is any number of leading/batch/head dims):
        q, k, v : (..., seq, d_k)
        mask    : (..., seq, seq) boolean, True where attention is NOT allowed
        return  : (..., seq, d_k)
    """
    d_k = q.size(-1)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(d_k)  # (..., seq, seq)
    if mask is not None:
        scores = scores.masked_fill(mask, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    return weights @ v


class CausalMultiHeadAttention(nn.Module):
    """Multi-head self-attention with a causal (look-back-only) mask.

    A single fused projection produces Q, K, V; the result is split into ``n_heads``
    independent attention heads, each of width ``d_model // n_heads``, then merged
    back and passed through an output projection.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq, d_model) -> (batch, seq, d_model)."""
        b, seq, _ = x.shape

        # Project and split into Q, K, V, then into heads:
        # (b, seq, 3*d_model) -> 3 x (b, n_heads, seq, d_head)
        qkv = self.qkv(x)
        q, k, v = qkv.split(self.d_model, dim=-1)
        q = q.view(b, seq, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(b, seq, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(b, seq, self.n_heads, self.d_head).transpose(1, 2)

        # Causal mask: position i may not attend to any position j > i.
        causal = torch.triu(
            torch.ones(seq, seq, dtype=torch.bool, device=x.device), diagonal=1
        )
        attn = scaled_dot_product_attention(q, k, v, mask=causal)

        # Merge heads: (b, n_heads, seq, d_head) -> (b, seq, d_model)
        attn = attn.transpose(1, 2).contiguous().view(b, seq, self.d_model)
        return self.dropout(self.proj(attn))


if __name__ == "__main__":
    torch.manual_seed(0)
    mha = CausalMultiHeadAttention(d_model=64, n_heads=8)
    x = torch.randn(2, 10, 64)
    y = mha(x)
    print(f"input  {tuple(x.shape)}  ->  output {tuple(y.shape)}")
