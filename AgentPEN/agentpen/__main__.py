import argparse
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def cli():
    ap = argparse.ArgumentParser(description="Train or replay AgentPEN from cached news features")
    ap.add_argument("root", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--annotations", type=Path)
    ap.add_argument("--sample-index", type=Path, help="Optional CSV of exact split membership")
    ap.add_argument(
        "--target-scored",
        action="store_true",
        help="One row per assessed news-target pair, no score transfer",
    )
    ap.add_argument("--market", choices=["CMIN", "AgentPEN-US"], default="CMIN")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--threshold", type=float, default=5)
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument(
        "--draws", type=int, default=0, help="0 for latent means, positive for MC averaging"
    )
    ap.add_argument("--val-only", action="store_true")
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--residual", action="store_true", help="Add price skip around cross attention")
    ap.add_argument(
        "--prior-only", action="store_true", help="Disable historical posteriors at evaluation"
    )
    ap.add_argument(
        "--final-prior", action="store_true", help="Eq. 7 variant: q_T = p_T during training too"
    )
    ap.add_argument("--window-only", action="store_true", help="Bound memory to the price window")
    ap.add_argument(
        "--adjust-hilo", action="store_true", help="Adjust raw high/low via AdjClose/Close"
    )
    ap.add_argument("--only-with-news", action="store_true")
    args = ap.parse_args()
    if (
        min(args.epochs, args.patience, args.batch_size, args.top_k, args.heads) < 1
        or args.lr <= 0
        or args.draws < 0
    ):
        ap.error("Invalid numeric argument")
    from .run import main

    main(args)


if __name__ == "__main__":
    cli()
