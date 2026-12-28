"""构建统一池 data/pool/splits：所有来源汇总（12 类）、全局去重、分层划分 holdout/val/train。

来源（列表顺序 = 去重时的优先级，先出现的保留）:
  wgmd      data/waste-garbage-management/<class>/           10 类
  realwaste data/extra/realwaste_uci/realwaste-main/RealWaste/<Class>/   9 类（新增 textile、vegetation）
  dmedhi    data/extra/dmedhi_images/<label>/                已映射为 6 类
  indu22    data/extra/Waste_classification/<Class>/         10 类
  trashnet  data/trashnet/dataset-resized/<class>/           6 类
  qween     data/extra/qween/dataset/<class>/                5 类

划分: 每个 (source, label) 分层打乱 —— 10% holdout（最终校验，绝不训练）→ 余下再 10% val → 其余 train
去重: 全局 MD5；再对保留的做 dHash 近重复去重（汉明距离 ≤ 6，丢弃后来者）
输出: data/pool/splits/{train,val,holdout}.csv（path,label,source）、results/pool_data_summary.json

用法: python train/prepare_pool.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
POOL_SPLIT_DIR = ROOT / "data" / "pool" / "splits"
IMG_EXT = {".jpg", ".jpeg", ".png"}

# 12 类体系（与 train/dataset.py 的 CLASSES 保持一致）
CLASSES = [
    "battery", "biological", "cardboard", "clothes", "glass", "metal",
    "paper", "plastic", "shoes", "textile", "trash", "vegetation",
]
WGMD_CLASSES = ["battery", "biological", "cardboard", "clothes", "glass", "metal", "paper", "plastic", "shoes", "trash"]
REALWASTE_MAP = {
    "Cardboard": "cardboard", "Food Organics": "biological", "Glass": "glass", "Metal": "metal",
    "Miscellaneous Trash": "trash", "Paper": "paper", "Plastic": "plastic",
    "Textile Trash": "textile", "Vegetation": "vegetation",
}
CAP_MAP = {c.capitalize(): c for c in WGMD_CLASSES}


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash(path: Path, hash_size: int = 8) -> int:
    img = Image.open(path).convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    arr = np.asarray(img, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def collect() -> list[tuple[Path, str, str]]:
    items: list[tuple[Path, str, str]] = []

    def add_dir(d: Path, label: str, src: str) -> None:
        if not d.is_dir():
            return
        for f in sorted(d.iterdir()):
            if f.suffix.lower() in IMG_EXT:
                items.append((f, label, src))

    # 1) WGMD
    for c in WGMD_CLASSES:
        add_dir(ROOT / "data" / "waste-garbage-management" / c, c, "wgmd")
    # 2) RealWaste
    rw = ROOT / "data" / "extra" / "realwaste_uci" / "realwaste-main" / "RealWaste"
    if rw.is_dir():
        for d in sorted(rw.iterdir()):
            if d.is_dir() and d.name in REALWASTE_MAP:
                add_dir(d, REALWASTE_MAP[d.name], "realwaste")
    # 3) dmedhi
    dm = ROOT / "data" / "extra" / "dmedhi_images"
    if dm.is_dir():
        for d in sorted(dm.iterdir()):
            if d.is_dir() and d.name in CLASSES:
                add_dir(d, d.name, "dmedhi")
    # 4) indu22
    for d in sorted((ROOT / "data" / "extra" / "Waste_classification").iterdir()):
        if d.is_dir() and d.name in CAP_MAP:
            add_dir(d, CAP_MAP[d.name], "indu22")
    # 5) TrashNet
    for c in WGMD_CLASSES:
        add_dir(ROOT / "data" / "trashnet" / "dataset-resized" / c, c, "trashnet")
    # 6) Qween
    for c in WGMD_CLASSES:
        add_dir(ROOT / "data" / "extra" / "qween" / "dataset" / c, c, "qween")
    return items


def dedupe_md5(items: list[tuple[Path, str, str]]):
    seen: set[str] = set()
    kept, dropped = [], Counter()
    for p, label, src in items:
        try:
            h = md5_file(p)
        except OSError:
            dropped[f"{src}:md5_unreadable"] += 1
            continue
        if h in seen:
            dropped[f"{src}:md5"] += 1
            continue
        seen.add(h)
        kept.append((p, label, src))
    return kept, dropped


def dedupe_near(items: list[tuple[Path, str, str]], max_dist: int = 6):
    """全局 dHash 近重复去重（贪心，按 items 顺序优先保留）。"""
    hashes = []
    for p, _, _ in items:
        try:
            hashes.append(dhash(p))
        except Exception:
            hashes.append(-1)
    table = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    kept_h = np.empty(0, dtype=np.uint64)
    keep_idx, dropped = [], Counter()
    chunk = 512
    for s in range(0, len(items), chunk):
        block = [h for h in hashes[s:s + chunk]]
        for i, h in enumerate(block):
            if h < 0:
                continue
            h64 = np.uint64(h)
            if kept_h.size:
                x = h64 ^ kept_h
                pc = table[x.view(np.uint8).reshape(-1, 8)].sum(axis=1)
                if (pc <= max_dist).any():
                    dropped[f"{items[s + i][2]}:near"] += 1
                    continue
            keep_idx.append(s + i)
            kept_h = np.append(kept_h, h64)
    return [items[i] for i in keep_idx], dropped


def split(items):
    groups: dict[tuple[str, str], list] = defaultdict(list)
    for it in items:
        groups[(it[2], it[1])].append(it)
    train, val, hold = [], [], []
    for key in sorted(groups):
        arr = sorted(groups[key], key=lambda x: str(x[0]))
        random.Random(f"{key[0]}|{key[1]}|42").shuffle(arr)
        n = len(arr)
        nh = round(n * 0.10)
        nv = round((n - nh) * 0.10)
        hold += arr[:nh]
        val += arr[nh:nh + nv]
        train += arr[nh + nv:]
    return train, val, hold


def write_split(name: str, rows) -> None:
    with (POOL_SPLIT_DIR / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "source"])
        for p, label, src in rows:
            w.writerow([Path(p).relative_to(ROOT).as_posix(), label, src])


def main() -> None:
    items = collect()
    print("collected:", len(items), dict(Counter(s for _, _, s in items)), flush=True)

    kept, dropped_md5 = dedupe_md5(items)
    print("after md5:", len(kept), "dropped:", dict(dropped_md5), flush=True)

    kept, dropped_near = dedupe_near(kept)
    print("after near-dedupe:", len(kept), "dropped:", dict(dropped_near), flush=True)

    train, val, hold = split(kept)
    POOL_SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    write_split("train", train)
    write_split("val", val)
    write_split("holdout", hold)

    def count(rows, key):
        c = Counter(key(r) for r in rows)
        return dict(sorted(c.items()))

    summary = {
        "total_collected": len(items),
        "after_md5": len(items) - sum(dropped_md5.values()),
        "after_near": len(kept),
        "dropped_md5": dict(dropped_md5),
        "dropped_near": dict(dropped_near),
        "split_sizes": {"train": len(train), "val": len(val), "holdout": len(hold)},
        "holdout_by_source": count(hold, lambda r: r[2]),
        "holdout_by_label": count(hold, lambda r: r[1]),
        "train_by_label": count(train, lambda r: r[1]),
        "train_by_source": count(train, lambda r: r[2]),
        "val_by_label": count(val, lambda r: r[1]),
    }
    with (ROOT / "results" / "pool_data_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("written data/pool/splits/")


if __name__ == "__main__":
    main()
