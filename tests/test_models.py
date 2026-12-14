import numpy as np
import pytest
import torch

from eval.metrics_a import binary_metrics, class_weights
from models.backbone import AgentPENLite
from models.baselines import MajorityBaseline, PriceOnly


def inputs():
    torch.manual_seed(2026)
    return {"price": torch.randn(3, 5, 3), "embeddings": torch.randn(3, 10, 1024),
            "day_idx": torch.randint(0, 5, (3, 10)),
            "mask": torch.tensor([[1] * 4 + [0] * 6, [0] * 10, [1] * 10], dtype=torch.bool)}


def test_forward_backward_and_empty_rows_are_finite():
    model = AgentPENLite()
    batch = inputs()
    output = model(**batch, return_details=True)
    assert output.logits.shape == (3, 2)
    assert output.attention.shape == (3, 4, 5, 10)
    torch.nn.functional.cross_entropy(output.logits, torch.tensor([0, 1, 0])).backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert output.attention[1].count_nonzero() == 0
    torch.testing.assert_close(output.fused[1], model.fusion_norm(model.price_projection(batch["price"][1])))


def test_masked_news_cannot_change_predictions_or_receive_weight():
    model = AgentPENLite().eval()
    batch = inputs()
    before = model(**batch, return_details=True)
    batch["embeddings"][~batch["mask"]] = float("nan")
    batch["day_idx"][~batch["mask"]] = 999
    after = model(**batch, return_details=True)
    torch.testing.assert_close(before.logits, after.logits, rtol=0, atol=0)
    assert after.attention[0, :, :, 4:].count_nonzero() == 0


def test_active_news_changes_output_and_receives_gradients():
    model = AgentPENLite().eval()
    batch = inputs()
    batch["embeddings"].requires_grad_(True)
    model(**batch).sum().backward()
    gradients = batch["embeddings"].grad
    assert gradients[batch["mask"]].abs().sum() > 0
    assert gradients[~batch["mask"]].count_nonzero() == 0


def test_price_only_ignores_news():
    model = PriceOnly().eval()
    batch = inputs()
    before = model(**batch)
    batch["embeddings"] *= 100
    torch.testing.assert_close(before, model(**batch), rtol=0, atol=0)


def test_class_weights_and_majority_are_training_only():
    labels = [0, 0, 0, 1]
    torch.testing.assert_close(class_weights(labels), torch.tensor([0.5, 1.5]))
    model = MajorityBaseline().fit(labels)
    np.testing.assert_array_equal(model.predict_proba(2), [[1, 0], [1, 0]])
    assert binary_metrics([0, 1], model.predict_proba(2))["mcc"] == 0
    with pytest.raises(ValueError, match="only one class"):
        class_weights([0, 0])
