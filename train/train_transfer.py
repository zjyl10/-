"""迁移学习：在 ImageNet 预训练模型上微调（MobileNetV2 / ResNet18）。

用法:
    python train/train_transfer.py --arch mobilenet_v2
    python train/train_transfer.py --arch resnet18
输出:
    models/<arch>_best.pt, results/history_<arch>.csv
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
from model import build_model  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="微调 ImageNet 预训练模型")
    parser.add_argument("--arch", choices=["mobilenet_v2", "resnet18"], default="resnet18")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=None, help="权重输出路径，默认 models/<arch>_best.pt")
    args = parser.parse_args()

    set_seed(args.seed)
    model = build_model(args.arch, num_classes=len(CLASSES), pretrained=True)
    train_loader = build_loader("train", batch_size=args.batch_size, seed=args.seed)
    val_loader = build_loader("val", batch_size=args.batch_size)
    out = args.out or ROOT / "models" / f"{args.arch}_best.pt"
    summary = fit(
        model,
        train_loader,
        val_loader,
        arch=args.arch,
        epochs=args.epochs,
        lr=args.lr,
        ckpt_path=out,
        history_path=ROOT / "results" / f"history_{args.arch}.csv",
    )
    print("训练完成:", summary)


if __name__ == "__main__":
    main()
