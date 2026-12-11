"""C's regression tests run with unittest or pytest, without GPU/model weights."""
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from data.contracts import validate_complexity, validate_embeddings, validate_headlines
from data.c_dataset import MarketData, validate_samples
from eval.metrics import binary_metrics, class_weights, compare_predictions, majority_vote, mcnemar, predictions_metrics
from eval.train import DEFAULTS, load_config, model_for, run
from models.backbone import AgentPENLite
from models.caf import CAF
from models.c_baselines import FeatureConcat
from scripts.encode_gte import encode_all
from scripts.make_random_complexity import random_complexity
from scripts.smoke_c import fixture_frames, write_fixture

torch.set_num_threads(1)


class MetricsTests(unittest.TestCase):
    def test_known_confusion(self):
        result = predictions_metrics([0, 0, 1, 1], [0, 1, 1, 1])
        self.assertEqual(result["acc"], .75)
        self.assertEqual(result["f1"], .8)
        self.assertAlmostEqual(result["mcc"], 1 / math.sqrt(3))

    def test_degenerate_and_invalid(self):
        self.assertEqual(predictions_metrics([0, 1], [1, 1])["mcc"], 0)
        with self.assertRaises(ValueError):
            binary_metrics([0, 1], [[.2, .2], [.5, .5]])
        with self.assertRaises(ValueError):
            predictions_metrics([.1, 1], [0, 1])

    def test_train_class_weights(self):
        weights = class_weights([0, 0, 0, 1]).numpy()
        np.testing.assert_allclose(weights, [.5, 1.5])
        with self.assertRaises(ValueError):
            class_weights([0, 0])

    def test_exact_mcnemar(self):
        r = mcnemar([0] * 4, [1] * 4, [0] * 4)
        self.assertEqual(r["mcnemar_exact_two_sided_p"], .125)
        self.assertEqual(mcnemar([0, 1], [0, 1], [0, 1])["mcnemar_exact_two_sided_p"], 1)

    def test_sid_alignment_bootstrap_and_vote(self):
        y = np.tile([0, 1], 30)
        a = pd.DataFrame({"sid": [f"s{i}" for i in range(len(y))], "y": y, "prediction": 1 - y})
        b = a.copy()
        b["prediction"] = y
        result = compare_predictions(a, b.iloc[::-1], n_bootstrap=100)
        self.assertEqual(result["mcc_delta"], 2)
        self.assertLess(result["bootstrap_one_sided_p"], .05)
        vote = majority_vote([b, a.iloc[::-1], b.iloc[::-1]])
        np.testing.assert_array_equal(vote.prediction, vote.y)
        with self.assertRaises(ValueError):
            compare_predictions(a, b.iloc[:2])
        with self.assertRaises(ValueError):
            compare_predictions(a, pd.concat([b, b.iloc[:1]]))


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.headlines, self.samples = fixture_frames(count=4)
        self.table = random_complexity(self.headlines)

    def test_valid_and_shuffled_rows(self):
        validate_headlines(self.headlines)
        validate_samples(self.samples, self.headlines)
        validate_complexity(self.table.iloc[::-1], self.headlines)

    def test_reject_wrong_hids(self):
        wrong = self.table.copy()
        wrong.loc[0, "hid"] = "different"
        with self.assertRaises(ValueError):
            validate_complexity(wrong, self.headlines)

    def test_probability_contract(self):
        for key, value in (("q1_up", -1.), ("s_hat_Q", np.inf)):
            bad = self.table.copy()
            bad.loc[0, key] = value
            with self.assertRaises(ValueError):
                validate_complexity(bad, self.headlines)
        bad = self.table.copy()
        bad.loc[0, "called"] = 1
        bad.loc[0, ["q1_up", "q1_down", "q1_unc"]] = [.3, .3, .4]
        with self.assertRaises(ValueError):
            validate_complexity(bad, self.headlines)

    def test_integer_and_fallback_contract(self):
        bad = self.table.copy()
        bad["relevance"] = bad.relevance.astype(float)
        with self.assertRaises(ValueError):
            validate_complexity(bad, self.headlines)
        bad = self.table.copy()
        bad.loc[0, "called"] = 0
        bad.loc[0, ["q1_up", "q1_down", "q1_unc"]] = [1., 0., 0.]
        with self.assertRaises(ValueError):
            validate_complexity(bad, self.headlines)

    def test_split_and_news_leak(self):
        bad = self.headlines.copy()
        bad.loc[0, "split"] = "test"
        with self.assertRaises(ValueError):
            validate_headlines(bad)
        bad = self.samples.copy(deep=True)
        bad.at[0, "hids"] = [self.headlines.hid.iloc[-1]] + [""] * 9
        with self.assertRaisesRegex(ValueError, "future"):
            validate_samples(bad, self.headlines)


class CAFTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2026)
        self.backbone = AgentPENLite().eval()
        self.price = torch.randn(3, 5, 3)
        self.emb = torch.randn(3, 10, 1024)
        self.days = torch.randint(0, 5, (3, 10))
        self.mask = torch.tensor([[1] * 10, [1, 1] + [0] * 8, [0] * 10], dtype=torch.bool)
        self.c = torch.rand(3, 10, 4)
        self.direction = torch.softmax(torch.randn(3, 10, 3), -1)

    def infer(self, model, **extra):
        return model(self.price, self.emb, self.days, self.mask, **extra)

    def test_switches_off_are_bitwise_equal(self):
        caf = CAF(self.backbone, reliability=False, reading=False).eval()
        self.assertTrue(torch.equal(self.infer(caf), self.infer(self.backbone)))

    def test_initial_delta_below_one_percent(self):
        caf = CAF(self.backbone).eval()
        result = self.infer(caf, complexity=self.c, direction=self.direction)
        difference = float((result - self.infer(self.backbone)).abs().max().detach())
        self.assertLess(difference, 1e-2)
        self.assertTrue(torch.equal(caf.reading_gate.weight, torch.zeros_like(caf.reading_gate.weight)))
        self.assertEqual(float(caf.reading_gate.bias.detach()), -3.)

    def test_empty_news_and_padding_poison(self):
        caf = CAF(self.backbone).eval()
        c, delta = self.c.clone(), self.direction.clone()
        c[~self.mask] = float("nan")
        delta[~self.mask] = float("nan")
        out = self.infer(caf, complexity=c, direction=delta, return_details=True)
        self.assertTrue(torch.isfinite(out.logits).all())
        self.assertTrue(torch.equal(out.attention[2], torch.zeros_like(out.attention[2])))
        self.assertEqual(out.attention[1, :, :, 2:].abs().sum(), 0)

    def test_called_metadata_does_not_enter_gate(self):
        caf = CAF(self.backbone).eval()
        a = self.infer(caf, complexity=self.c, direction=self.direction, called=torch.zeros_like(self.mask))
        b = self.infer(caf, complexity=self.c, direction=self.direction, called=torch.ones_like(self.mask))
        self.assertTrue(torch.equal(a, b))

    def test_gradients_reach_both_components(self):
        caf = CAF(self.backbone).train()
        self.infer(caf, complexity=self.c, direction=self.direction).square().sum().backward()
        for name in ("reliability_mlp.2.weight", "reading_gate.weight", "direction_projection.weight"):
            grad = dict(caf.named_parameters())[name].grad
            self.assertIsNotNone(grad)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(float(grad.abs().sum()), 0)

    def test_concat_starts_at_same_backbone(self):
        for c, d in ((True, False), (False, True), (True, True)):
            model = FeatureConcat(self.backbone, c, d).eval()
            out = self.infer(model, complexity=self.c, direction=self.direction)
            self.assertTrue(torch.equal(out, self.infer(self.backbone)))


class EncoderTests(unittest.TestCase):
    def test_resume_order_and_cache_identity(self):
        frame, _ = fixture_frames(count=2)
        def encode(texts):
            return np.tile(np.arange(1, 1025, dtype=np.float32), (len(texts), 1))
        calls = []
        def interrupted(texts):
            calls.append(len(texts))
            if len(calls) == 2:
                raise RuntimeError("simulated interruption")
            return encode(texts)
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            with self.assertRaises(RuntimeError):
                encode_all(frame, folder, interrupted, {"model": "UNIT_TEST_ONLY"}, batch_size=2)
            self.assertFalse((folder / "gte.npy").exists())
            meta = encode_all(frame, folder, encode, {"model": "UNIT_TEST_ONLY"}, batch_size=2)
            self.assertEqual(meta["completed_rows"], len(frame))
            validate_embeddings(folder, frame)
            index = json.loads((folder / "hid_index.json").read_text())
            self.assertEqual(index, {h: i for i, h in enumerate(frame.hid)})
            with self.assertRaises(ValueError):
                encode_all(frame.iloc[::-1], folder, encode, {"model": "UNIT_TEST_ONLY"}, batch_size=2)


class TrainingIntegrationTests(unittest.TestCase):
    def test_all_configs_construct(self):
        root = Path(__file__).resolve().parents[1]
        for path in (root / "configs/exp").glob("*.yaml"):
            cfg = load_config(path)
            if cfg["model"] not in ("B0", "B4"):
                self.assertIsInstance(model_for(cfg), torch.nn.Module)

    def test_cpu_training_with_explicitly_mocked_parquet_io(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            directory = root / "artifacts/US"
            frames = write_fixture(directory, parquet=False)
            def read(path, **kwargs):
                return frames[Path(path).name].copy(deep=True)
            cfg = dict(DEFAULTS, artifact_root=str(root / "artifacts"), output_root=str(root / "runs"),
                       device="cpu", epochs=2, patience=1, batch_size=8)
            with patch("pandas.read_parquet", side_effect=read):
                for model in ("B2", "B6", "B7", "CAF", "CAF@B3"):
                    folder = run(dict(cfg, model=model), validation_only=True, smoke=True)
                    self.assertTrue((folder / "best.pt").exists())
                    self.assertTrue((folder / "val_predictions.csv").exists())
                    self.assertFalse((folder / "test_predictions.csv").exists())
                    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
                    self.assertTrue(meta["synthetic_only"])

    def test_formal_rejects_synthetic_and_a6_stays_in_split(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            frames = write_fixture(root, parquet=False)
            with self.assertRaisesRegex(ValueError, "Synthetic"):
                MarketData(root, smoke=False)
            with patch("pandas.read_parquet", side_effect=lambda path, **kw: frames[Path(path).name].copy(deep=True)):
                a = MarketData(root, use_complexity=True, smoke=True)
                b = MarketData(root, use_complexity=True, shuffle_complexity=True, smoke=True)
                np.testing.assert_array_equal(a.direction, b.direction)
                for split in ("train", "val", "test"):
                    rows = np.flatnonzero(a.headlines.split.to_numpy() == split)
                    self.assertEqual(sorted(map(tuple, a.complexity[rows])), sorted(map(tuple, b.complexity[rows])))
                item = b.split("train")[0]
                self.assertNotIn("called", item)
                self.assertNotIn("source", item)
                a.close()
                b.close()


if __name__ == "__main__":
    unittest.main()
