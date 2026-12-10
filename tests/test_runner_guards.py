from pathlib import Path

import pytest
import yaml

from eval.train_a import run


def test_formal_runner_rejects_synthetic_workspace(tmp_path):
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "configs/base.yaml").read_text(encoding="utf-8"))
    (tmp_path / "US").mkdir()
    (tmp_path / "US/SYNTHETIC_ONLY.json").write_text("{}")
    config.update({"artifact_root": str(tmp_path), "device": "cpu"})
    with pytest.raises(ValueError, match="Synthetic fixture"):
        run(config)


def test_formal_runner_rejects_temporary_samples():
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "configs/base.yaml").read_text(encoding="utf-8"))
    config["sample_file"] = "samples_tmp.parquet"
    with pytest.raises(ValueError, match="Temporary samples"):
        run(config)
