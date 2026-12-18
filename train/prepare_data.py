"""清洗并划分垃圾物品数据集：校验、去重、分层划分 train / val / test。

数据来源: data/waste-garbage-management/<类别>/（Hugging Face: steveharianto/waste-garbage-management-dataset）
类别选取: 数据集全部 10 类（见 data/README.md）
输出: data/splits/{train,val,test}.csv，列为 path,label

用法:
    python train/prepare_data.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "waste-garbage-management"
SPLIT_DIR = ROOT / "data" / "splits"
CLASSES = [
    "battery",
    "biological",
    "cardboard",
    "clothes",
    "glass",
    "metal",
    "paper",
    "plastic",
    "shoes",
    "trash",
]
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
RATIOS = (0.7, 0.15, 0.15)
SEED = 42


def file_md5(path: Path) -> str:
    """计算文件 MD5，用于剔除完全重复的图片。"""
    digest = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_valid_image(path: Path) -> bool:
    """校验图片能否完整解码（verify 后重新打开并 load 像素）。"""
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            img.load()
        return True
    except Exception:
        return False


def scan() -> list[tuple[str, str]]:
    """扫描原始目录，返回 (相对路径, 标签) 列表；已剔除坏图与重复图。"""
    seen: dict[str, str] = {}
    items: list[tuple[str, str]] = []
    dropped_broken = 0
    dropped_dup = 0
    for label in CLASSES:
        class_dir = RAW_DIR / label
        if not class_dir.is_dir():
            sys.exit(f"找不到类别目录: {class_dir}")
        files = sorted(p for p in class_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        for img_path in files:
            if not is_valid_image(img_path):
                dropped_broken += 1
                continue
            digest = file_md5(img_path)
            if digest in seen:
                dropped_dup += 1
                continue
            seen[digest] = img_path.name
            items.append((img_path.relative_to(ROOT).as_posix(), label))
    print(f"有效图片 {len(items)} 张；剔除坏图 {dropped_broken} 张，重复图 {dropped_dup} 张")
    return items


def split(items: list[tuple[str, str]], seed: int) -> dict[str, list[tuple[str, str]]]:
    """按类别分层划分，每类独立打乱后按 70/15/15 切分。"""
    rng = random.Random(seed)
    by_class: dict[str, list[str]] = defaultdict(list)
    for path, label in items:
        by_class[label].append(path)
    splits: dict[str, list[tuple[str, str]]] = {"train": [], "val": [], "test": []}
    for label in CLASSES:
        paths = sorted(by_class[label])
        rng.shuffle(paths)
        n = len(paths)
        n_train = int(round(n * RATIOS[0]))
        n_val = int(round(n * RATIOS[1]))
        parts = {
            "train": paths[:n_train],
            "val": paths[n_train : n_train + n_val],
            "test": paths[n_train + n_val :],
        }
        for name, part in parts.items():
            splits[name].extend((p, label) for p in part)
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description="清洗并划分垃圾物品数据集")
    parser.add_argument("--seed", type=int, default=SEED, help="划分随机种子")
    args = parser.parse_args()

    splits = split(scan(), args.seed)
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        with (SPLIT_DIR / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["path", "label"])
            writer.writerows(rows)

    print(f"划分完成（seed={args.seed}）: " + "  ".join(f"{k}={len(v)}" for k, v in splits.items()))
    print(f"{'split':<6}" + "".join(f"{c:>10}" for c in CLASSES))
    for name, rows in splits.items():
        counts = Counter(label for _, label in rows)
        print(f"{name:<6}" + "".join(f"{counts[c]:>10}" for c in CLASSES))


if __name__ == "__main__":
    main()
