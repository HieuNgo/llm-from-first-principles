# ch03 — Attention

Self-attention built explicitly, without `nn.MultiheadAttention` or
`F.scaled_dot_product_attention`.

- [`attention.py`](attention.py)
  - `scaled_dot_product_attention(q, k, v, mask)` — the core
    `softmax(Q Kᵀ / sqrt(d_k)) V`, with an optional additive `-inf` mask.
  - `CausalMultiHeadAttention` — fused QKV projection, split into heads, causal
    masking so a position only attends to itself and earlier tokens, then merge and
    project out.
- [`test_attention.py`](test_attention.py) — checks output shape, the divisibility
  guard, that softmax weights form a distribution, that a matching value is selected
  under sharp attention, and **causality**: perturbing a future token leaves earlier
  outputs unchanged.

Run:

```bash
python ch03_attention/attention.py        # shape demo
pytest ch03_attention/test_attention.py -q # properties
```

Next: stack this into a transformer block (attention + MLP + residual + norm) in
`ch04_gpt`.
