"""Local Apple GPU timing with identical network and batch geometry."""

import argparse
from pathlib import Path
from types import SimpleNamespace
import train
import torch

p = argparse.ArgumentParser()
p.add_argument("dataset", choices=["CMIN-US", "CMIN-CN"])
p.add_argument("out", type=Path)
p.add_argument("--epochs", type=int, default=3)
a = p.parse_args()
assert torch.backends.mps.is_available()
train.main(
    SimpleNamespace(
        dataset=a.dataset,
        device="mps",
        root=Path(__file__).resolve().parent,
        out=a.out,
        seed=0,
        epochs=a.epochs,
        threads=3,
        micro=256,
        patience=10,
    )
)
