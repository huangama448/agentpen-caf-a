"""Offline checks on synthetic inputs and the supplied fixed splits."""

import unittest
import torch
import numpy as np
from train import load, MARKETS, metrics, ranking
from model import Config, AgentPEN, objective, gaussian_kl
from source_data.data import NewsMemory
import pandas as pd

torch.set_num_threads(2)


class ModelChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.net = AgentPEN(
            Config(width=12, heads=3, encoder=8, text_dim=10, latent=6, decoder=4)
        )
        self.x = torch.randn(7, 5, 3)
        self.e = torch.randn(7, 4, 10)
        self.mask = torch.tensor(
            [
                [1, 1, 1, 0],
                [1, 0, 0, 0],
                [0, 0, 0, 0],
                [1, 1, 0, 0],
                [1, 1, 1, 1],
                [1, 1, 1, 0],
                [1, 0, 1, 1],
            ],
            dtype=torch.bool,
        )
        self.valid = torch.ones(7, 5, dtype=torch.bool)
        self.valid[3, :2] = False
        self.y = torch.arange(7) % 2
        self.net.fusion.fit(self.x, self.valid)

    def f(self, **kw):
        return self.net(self.x, self.e, self.mask, valid=self.valid, sample=False, **kw)

    def test_eval_is_target_blind(self):
        self.net.eval()
        with self.assertRaises(ValueError):
            self.f(target=self.y)
        calls = []
        hook = self.net.drg.posterior.register_forward_pre_hook(
            lambda _, args: calls.append(args[0][:, -2:])
        )
        a = self.f()
        hook.remove()
        self.assertEqual(len(calls), 4)
        torch.testing.assert_close(torch.stack(calls, 1).argmax(2), (self.x[:, 1:, 0] > 0).long())
        torch.testing.assert_close(a["logits"], self.f()["logits"])

    def test_equation7_training(self):
        a = self.f(target=self.y)
        b = self.f(target=1 - self.y)
        torch.testing.assert_close(a["logits"], b["logits"])
        self.assertEqual(a["kl"][:, -1].abs().max().item(), 0.0)
        la, _ = objective(a, self.y, 0)
        lb, _ = objective(b, 1 - self.y, 0)
        self.assertGreater(abs((la - lb).item()), 0)

    def test_missing_news_and_history(self):
        self.net.eval()
        a = self.f()
        self.e[~self.mask] = float("nan")
        self.x[~self.valid] = 0
        b = self.f()
        torch.testing.assert_close(a["logits"], b["logits"])
        self.assertTrue(torch.isfinite(a["logits"]).all())
        torch.testing.assert_close(
            a["news_attention"].sum(2), self.mask.any(1)[:, None].float().expand(-1, 5)
        )
        torch.testing.assert_close(a["time_attention"].sum(1), torch.ones(7))
        self.assertFalse(a["time_attention"][3, :2].any())

    def test_kl_numerical(self):
        from torch.distributions import kl_divergence, Normal

        q, p = [(torch.randn(7, 6), torch.randn(7, 6)) for i in range(2)]
        ref = kl_divergence(
            Normal(q[0], (0.5 * q[1]).exp()), Normal(p[0], (0.5 * p[1]).exp())
        ).sum(-1)
        torch.testing.assert_close(gaussian_kl(q, p), ref)

    def test_objective(self):
        a = self.f(target=self.y)
        for step in [0, 1, 75, 200, 390]:
            loss, s = objective(a, self.y, step)
            weights = torch.cat([0.005 * a["time_attention"], torch.ones((7, 1))], dim=1)
            logits = torch.cat((a["aux_logits"], a["logits"][:, None]), dim=1)
            y = torch.cat([a["history"], self.y[:, None]], dim=1)
            nll = -logits.log_softmax(-1).gather(-1, y[..., None]).squeeze(-1)
            torch.testing.assert_close(
                loss, ((nll + min(1, step * 0.005) * a["kl"]) * weights).mean()
            )
        loss.backward()
        for p in self.net.parameters():
            self.assertTrue(p.grad is not None and torch.isfinite(p.grad).all())
        for p in [
            self.net.fusion.price,
            self.net.fusion.text,
            self.net.tap.final,
            self.net.drg.posterior.mu,
        ]:
            self.assertGreater(p.weight.grad.abs().sum().item(), 0)

    def test_price_reaches_fusion(self):
        self.net.eval()
        first = self.f()["logits"][1]
        self.x[1, -1, 1] += 2.0
        self.assertGreater((self.f()["logits"][1] - first).abs().max().item(), 1e-6)

    def test_auc_and_decision_ties(self):
        y = np.array([0, 0, 1, 1, 0, 1])
        for p in [
            np.array([0, 0.5, 0.3, 0.6, 0.9, 0.5]),
            np.full(6, 0.5),
            np.array([0.1, 0.2, 0.7, 0.9, 0.1, 0.85]),
        ]:
            v = metrics(y, p)
            diff = p[y == 1, None] - p[y == 0]
            self.assertAlmostEqual(v["auc"], ((diff > 0) + 0.5 * (diff == 0)).mean())
            self.assertEqual(v["called_up"], int((p > 0.5).sum()))

    def test_single_class_guard(self):
        def rank(n, mcc, ce=0.69):
            return ranking(dict(epoch=1, dev=dict(n=894, called_up=n, mcc=mcc, ce=ce)))

        self.assertGreater(rank(410, 0.02), rank(893, 0.03))
        self.assertGreater(rank(0, 0, 0.68), rank(0, 0, 0.71))

    def test_expiry_and_no_future(self):
        news = pd.DataFrame(
            [
                dict(
                    hid=str(i),
                    date="2021-06-%02d" % day,
                    duration=dur,
                    affected="A,B",
                    ticker="A",
                    relevance=score,
                    text=str(i),
                )
                for i, (day, dur, score) in enumerate(
                    [(1, 15, 7), (5, 2, 9), (9, 1, 5), (10, 12, 10), (8, 4, 3)]
                )
            ]
        )
        mem = NewsMemory(news, ["A", "B"])
        day = int(np.datetime64("2021-06-09").astype(int))
        self.assertEqual(
            list(mem.windows("B", [(day, None), (day + 1, None), (day + 2, None)], 10)),
            [[0, 2], [3, 0, 2], [3, 0]],
        )


class DataChecks(unittest.TestCase):
    def test_input_invariants(self):
        for ds in MARKETS:
            d, k, meta = load(ds)
            self.assertEqual(len(k), {"CMIN-US": 7080, "CMIN-CN": 5385}[ds])
            self.assertEqual(len(set((r["ticker"], r["D"]) for r in k)), len(k))
            price = d["price"][d["valid"]]
            self.assertTrue(
                np.all(price[:, 1] >= price[:, 0] - 1e-6)
                and np.all(price[:, 0] >= price[:, 2] - 1e-6)
            )
            self.assertTrue(np.isfinite(d["vectors"]).all() and not d["vectors"][0].any())
            self.assertTrue(
                np.array_equal(
                    np.unique(d["lookup"][d["lookup"] > 0]), np.arange(1, len(d["vectors"]))
                )
            )
            self.assertTrue(np.all((d["lookup"][:, 1:] == 0) | (d["lookup"][:, :-1] > 0)))

    def test_training_statistics(self):
        for ds in MARKETS:
            d, _, _ = load(ds)
            ix = d["split"] == 0
            model = AgentPEN()
            model.fusion.fit(torch.tensor(d["price"][ix]), torch.tensor(d["valid"][ix]))
            raw = d["price"][ix[:, None] & d["valid"]].astype(float)
            np.testing.assert_allclose(model.fusion.center.numpy(), raw.mean(0), atol=1e-7)
            np.testing.assert_allclose(model.fusion.scale.numpy(), raw.std(0), atol=1e-7)


if __name__ == "__main__":
    unittest.main()
