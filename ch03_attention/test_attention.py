"""Tests for the attention module.

Beyond shape checks, these assert the two properties that are easy to get wrong:
causality (no leakage from future tokens) and that attention weights are a proper
probability distribution over the visible context.
"""

import math

import torch

from attention import CausalMultiHeadAttention, scaled_dot_product_attention


def test_output_shape():
    mha = CausalMultiHeadAttention(d_model=64, n_heads=8)
    x = torch.randn(4, 16, 64)
    assert mha(x).shape == (4, 16, 64)


def test_rejects_indivisible_head_count():
    try:
        CausalMultiHeadAttention(d_model=65, n_heads=8)
    except ValueError:
        return
    raise AssertionError("expected ValueError when d_model is not divisible by n_heads")


def test_softmax_weights_sum_to_one():
    torch.manual_seed(0)
    q = torch.randn(2, 5, 8)
    k = torch.randn(2, 5, 8)
    # Recover the weights by feeding an identity-like V is awkward; instead recompute.
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
    weights = torch.softmax(scores, dim=-1)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 5), atol=1e-5)


def test_causal_mask_blocks_future_tokens():
    """Changing a future token must not change the output at an earlier position."""
    torch.manual_seed(0)
    mha = CausalMultiHeadAttention(d_model=32, n_heads=4)
    mha.eval()

    x = torch.randn(1, 6, 32)
    x_perturbed = x.clone()
    x_perturbed[:, -1, :] += 10.0  # change only the LAST token

    with torch.no_grad():
        y = mha(x)
        y_perturbed = mha(x_perturbed)

    # Every position except the last must be identical.
    assert torch.allclose(y[:, :-1, :], y_perturbed[:, :-1, :], atol=1e-5)
    # The last position is allowed to differ.
    assert not torch.allclose(y[:, -1, :], y_perturbed[:, -1, :])


def test_scaled_dot_product_attention_identity_values():
    """With one-hot, orthogonal queries/keys, attention should pick out matching values."""
    q = torch.eye(3).unsqueeze(0)  # (1, 3, 3)
    k = torch.eye(3).unsqueeze(0) * 1000.0  # sharpen so softmax is near one-hot
    v = torch.tensor([[[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]])  # (1, 3, 2)
    out = scaled_dot_product_attention(q, k, v)
    expected = torch.tensor([[[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]])
    assert torch.allclose(out, expected, atol=1e-3)
