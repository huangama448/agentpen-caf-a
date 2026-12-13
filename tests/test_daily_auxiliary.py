"""Invariants for the prescribed training-only fallback, not accuracy tests."""
import torch
from models.backbone import AgentPENLite
from models.daily_auxiliary import DailyDirectionAuxiliary


def batch():
    torch.manual_seed(7)
    return dict(price=torch.randn(4, 5, 3) * .01, embeddings=torch.randn(4, 10, 1024),
                day_idx=torch.randint(0, 5, (4, 10)), mask=torch.ones(4, 10, dtype=torch.bool))


def test_training_only_head_preserves_inference_and_details():
    x = batch()
    base = AgentPENLite().eval()
    wrapper = DailyDirectionAuxiliary(base).eval()
    with torch.no_grad():
        expected = base(**x, return_details=True)
        actual = wrapper(**x, return_details=True)
    assert torch.equal(expected.logits, actual.logits)
    assert torch.equal(expected.attention, actual.attention)
    assert wrapper.daily_states is None


def test_observed_price_auxiliary_has_gradients_without_future_labels():
    x = batch()
    model = DailyDirectionAuxiliary(AgentPENLite()).train()
    model(**x)
    loss = model.auxiliary_loss(x['price'])
    loss.backward()
    assert torch.isfinite(loss)
    for parameter in (model.daily_head.weight, model.backbone.gru.weight_ih_l0):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0


def test_unified_trainer_auxiliary_smoke_is_validation_only(tmp_path):
    import json
    from scripts.smoke_c import write_fixture
    from eval.train import run
    write_fixture(tmp_path / 'artifacts/US')
    folder = run(dict(model='B2', market='US', device='cpu', artifact_root=str(tmp_path / 'artifacts'),
                      output_root=str(tmp_path / 'runs'), epochs=2, patience=1, batch_size=8,
                      auxiliary_daily_direction_weight=.5), validation_only=True, smoke=True)
    meta = json.loads((folder / 'meta.json').read_text(encoding='utf-8'))
    metrics = json.loads((folder / 'metrics.json').read_text(encoding='utf-8'))
    assert meta['synthetic_only'] and meta['validation_only']
    assert meta['auxiliary_head_parameters'] == 258
    assert meta['auxiliary_daily_direction_weight'] == .5
    assert 'test' not in metrics['splits'] and not (folder / 'test_predictions.csv').exists()

def test_c7_shared_initialization():
    from scripts.run_c7 import paired
    for seed in range(3):
        paired(seed)
