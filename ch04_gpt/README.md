# ch04 — GPT Model (in progress)

Assemble the full GPT-style decoder from the pieces in `ch03_attention`:

- Token + learned positional embeddings
- Transformer block: causal multi-head attention, position-wise MLP (GELU), residual
  connections, and layer norm (pre-norm)
- A stack of N blocks, a final norm, and a tied output projection to logits

Target: a small config that trains on a laptop GPU, with a `generate()` that samples
tokens autoregressively.
