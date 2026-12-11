"""File-based environment checks, safe for legacy PowerShell argument quoting."""
from __future__ import annotations

import argparse
import json
import struct
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["python", "cuda"], required=True)
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12) or struct.calcsize("P") != 8:
        raise SystemExit("This Windows wheel requires 64-bit Python 3.12")
    if args.phase == "python":
        print(json.dumps({"python": sys.version.split()[0], "bits": struct.calcsize("P") * 8,
                          "wheel_compatible": True}), flush=True)
        return
    import torch
    if not torch.cuda.is_available():
        raise SystemExit(f"PyTorch {torch.__version__} installed, but CUDA is unavailable")
    actual = (torch.ones(2, device="cuda") + 1).cpu().tolist()
    if actual != [2., 2.]:
        raise SystemExit("GPU arithmetic check failed")
    print(json.dumps({"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
                      "cuda_execution": "passed"}), flush=True)


if __name__ == "__main__":
    main()
