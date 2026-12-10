import torch

from models.attention import SharedCrossAttention


def test_handwritten_attention_matches_pytorch_with_identical_parameters():
    torch.manual_seed(2026)
    reference = torch.nn.MultiheadAttention(128, 4, dropout=0.1, batch_first=True).eval()
    shared = SharedCrossAttention().eval()
    shared.load_state_dict(reference.state_dict(), strict=True)
    query, key = torch.randn(2, 5, 128), torch.randn(2, 10, 128)
    padding = torch.tensor([[False] * 5 + [True] * 5, [False] * 10])
    expected, expected_weights = reference(query, key, key, key_padding_mask=padding, average_attn_weights=False)
    actual, weights = shared(query, key, key, key_padding_mask=padding)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(weights, expected_weights, rtol=2e-5, atol=2e-6)


def test_reliability_multiplies_weights_and_renormalizes():
    torch.manual_seed(2026)
    shared = SharedCrossAttention(dropout=0).eval()
    query, key = torch.randn(2, 5, 128), torch.randn(2, 10, 128)
    _, base = shared(query, key, key)
    reliability = torch.rand(2, 4, 1, 10) + 0.1
    _, modified = shared(query, key, key, log_reliability=reliability.log())
    expected = base * reliability
    expected /= expected.sum(-1, keepdim=True)
    torch.testing.assert_close(modified, expected)


def test_disabled_and_zero_controls_are_identical_and_empty_is_safe():
    torch.manual_seed(2026)
    shared = SharedCrossAttention(dropout=0).eval()
    query, key = torch.randn(2, 5, 128), torch.randn(2, 10, 128)
    mask = torch.tensor([[True] * 10, [False] * 8 + [True] * 2])
    base, _ = shared(query, key, key, key_padding_mask=mask)
    neutral, weights = shared(query, key, key, key_padding_mask=mask,
                               log_reliability=torch.zeros(2, 4, 1, 10),
                               value_delta=torch.zeros_like(key))
    torch.testing.assert_close(base, neutral, rtol=0, atol=0)
    assert torch.isfinite(neutral).all() and neutral[0].count_nonzero() == 0
    assert weights[0].count_nonzero() == 0 and weights[1, :, :, 8:].count_nonzero() == 0
