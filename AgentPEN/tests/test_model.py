import pytest
import torch
from torch.distributions import Normal, kl_divergence
from agentpen.model import AgentPEN, Config, gaussian_kl, objective, TemporalAttention

torch.set_num_threads(1)


def fixture(residual=False):
    torch.manual_seed(411)
    c = Config(width=12, heads=3, text_dim=16, encoder=8, latent=7, decoder=6, residual=residual)
    m = AgentPEN(c)
    x = torch.randn(8, 5, 3) * 0.01
    e = torch.randn(8, 4, 16)
    mask = torch.tensor([[1, 1, 1, 0], [1, 0, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1]] * 2).bool()
    y = torch.arange(8) % 2
    return m, x, e, mask, y


def test_diag_kl():
    q, p = [tuple(torch.randn(5, 7) for _ in range(2)) for _ in range(2)]
    normal = lambda a: Normal(a[0], torch.exp(0.5 * a[1]))
    expected = kl_divergence(normal(q), normal(p)).sum(1)
    torch.testing.assert_close(gaussian_kl(q, p), expected)
    torch.testing.assert_close(gaussian_kl(p, p), torch.zeros(5))


def test_attention_and_no_news():
    m, x, e, mask, y = fixture()
    m.eval()
    out = m(x, e, mask)
    assert out["kl"] is None
    torch.testing.assert_close(
        out["news_attention"].sum(-1), mask.any(-1)[:, None].float().expand(-1, 5)
    )
    torch.testing.assert_close(out["time_attention"].sum(1), torch.ones(len(x)))
    a = out["logits"]
    e[~mask] = float("nan")
    torch.testing.assert_close(a, m(x, e, mask)["logits"])
    assert torch.isfinite(a).all()


def test_eval_posterior_access_and_no_final_target():
    m, x, e, mask, y = fixture()
    calls = []
    hook = m.drg.posterior.register_forward_pre_hook(lambda _, args: calls.append(args[0][:, -2:]))
    m.eval()
    p, *_ = m.predict(x, e, mask)
    assert len(calls) == 4
    assert torch.equal(torch.stack(calls, 1).argmax(2), (x[:, 1:, 0] > 0).long())
    with pytest.raises(ValueError):
        m(x, e, mask, target=y)
    torch.testing.assert_close(m.predict(x, e, mask)[0], p)
    hook.remove()
    torch.testing.assert_close(m.predict(x, e, mask, 3)[0].sum(1), torch.ones(len(x)))


def test_only_last_training_posterior_sees_y():
    m, x, e, mask, y = fixture()
    a = m(x, e, mask, target=y, sample=False)
    b = m(x, e, mask, target=1 - y, sample=False)
    torch.testing.assert_close(a["aux_logits"], b["aux_logits"])
    torch.testing.assert_close(a["kl"][:, :-1], b["kl"][:, :-1])
    assert (a["kl"][:, -1] - b["kl"][:, -1]).abs().max() > 0


def test_elbo_and_backward():
    m, x, e, mask, y = fixture()
    out = m(x, e, mask, target=y)
    for step, beta in [(0, 0), (1, 0.005), (100, 0.5), (200, 1), (201, 1)]:
        loss, s = objective(out, y, step)
        assert beta == s["beta"]
        logits = torch.cat([out["aux_logits"], out["logits"][:, None]], dim=1)
        labels = torch.cat([out["history"], y[:, None]], dim=1)
        nll = -logits.log_softmax(-1).gather(2, labels[..., None]).squeeze(-1)
        term = nll + beta * out["kl"]
        ref = (term[:, -1] + 0.005 * (out["time_attention"] * term[:, :-1]).sum(-1)).mean() / 5
        torch.testing.assert_close(loss, ref)
    loss.backward()
    for name, parameter in m.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
    for layer in [
        m.fusion.text,
        m.fusion.price,
        m.drg.prior.mu,
        m.drg.posterior.logvar,
        m.drg.aux,
        m.tap.q,
        m.tap.final,
    ]:
        assert layer.weight.grad.abs().sum() > 0


def test_tap():
    torch.manual_seed(7)
    a = TemporalAttention(3)
    g, v = torch.randn(2, 5, 3), torch.randn(2, 4, 2)
    logits, weights = a(g, v)
    for i in range(2):
        sim = torch.stack(
            [
                torch.dot(g[i, -1], (a.q.weight @ h).tanh())
                * (a.w.weight @ (a.k.weight @ h).tanh())[0]
                for h in g[i, :-1]
            ]
        )
        ref = sim.softmax(0)
        torch.testing.assert_close(weights[i], ref)
        torch.testing.assert_close(
            logits[i], a.final(torch.cat((ref @ v[i].softmax(-1), g[i, -1])))
        )


def test_text_signal_can_be_learned_without_target_at_inference():
    m, x, e, mask, y = fixture()
    x.zero_()
    mask.fill_(True)
    e.zero_()
    e[:, :, 0] = (y * 2 - 1)[:, None].float()
    opt = torch.optim.Adam(m.parameters(), lr=0.01)
    for step in range(60):
        out = m(x, e, mask, target=y)
        loss, _ = objective(out, y, step)
        opt.zero_grad()
        loss.backward()
        opt.step()
    m.eval()
    assert torch.equal(m.predict(x, e, mask)[0].argmax(-1), y)


def test_eq7_training_predictions_are_independent_of_target():
    from dataclasses import replace

    base, x, e, mask, y = fixture()
    m = AgentPEN(replace(base.config, final_prior=True))
    a = m(x, e, mask, target=y, sample=False)
    b = m(x, e, mask, target=1 - y, sample=False)
    torch.testing.assert_close(a["logits"], b["logits"])
    assert a["kl"][:, -1].eq(0).all()
    assert a["kl"][:, :-1].sum() > 0
    m.eval()
    torch.testing.assert_close(a["logits"], m(x, e, mask)["logits"])
