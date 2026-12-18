"""基线模型：轻量 CNN 从零训练。

用法:
    python train/train_cnn.py --epochs 30 --lr 1e-3
输出:
    models/cnn_best.pt, results/history_cnn.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from dataset import CLASSES, build_loader  # noqa: E402
from engine import fit, set_seed  # noqa: E402
from model import SmallCNN  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="训练轻量 CNN 基线模型")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=ROOT / "models" / "cnn_best.pt")
    args = parser.parse_args()

    set_seed(args.seed)
    model = SmallCNN(num_classes=len(CLASSES))
    train_loader = build_loader("train", batch_size=args.batch_size, seed=args.seed)
    val_loader = build_loader("val", batch_size=args.batch_size)
    summary = fit(
        model,
        train_loader,
        val_loader,
        arch="cnn",
        epochs=args.epochs,
        lr=args.lr,
        ckpt_path=args.out,
        history_path=ROOT / "results" / "history_cnn.csv",
    )
    print("训练完成:", summary)


if __name__ == "__main__":
    main()
