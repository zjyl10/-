"""构建扩增训练集 data/splits_wide：WGMD train + 外部数据集（映射到同一 10 类）。

- 原 data/splits（WGMD 10 类划分）保持不变；data/splits_wide 的 val / test 与原版相同，只扩增 train。
- 去重：与 WGMD 全集做 MD5 精确去重；与 WGMD val/test 做 dHash 近重复检查（汉明距离 ≤ 6 剔除）。
- 输出: data/splits_wide/{train,val,test}.csv（path,label）、results/wide_data_summary.json

用法: python train/prepare_wide.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
WGMD_SPLIT_DIR = ROOT / "data" / "splits"
WIDE_SPLIT_DIR = ROOT / "data" / "splits_wide"
EXTRA_DIR = ROOT / "data" / "extra"
CLASSES = ["battery", "biological", "cardboard", "clothes", "glass", "metal", "paper", "plastic", "shoes", "trash"]

# RealWaste 类别 → 我们的类（UCI 版目录名）
REALWASTE_MAP = {
    "Cardboard": "cardboard",
    "Food Organics": "biological",
    "Glass": "glass",
    "Metal": "metal",
    "Miscellaneous Trash": "trash",
    "Paper": "paper",
    "Plastic": "plastic",
    "Textile Trash": "clothes",
    "Vegetation": "biological",
}
# dmedhi（Roboflow garbage-classifier-oehkt）类别 → 我们的类
DMEDHI_MAP = {
    "Glass": "glass",
    "Paper": "paper",
    "Plastic": "plastic",
    "Metal": "metal",
    "Cardboard": "cardboard",
    "Trash": "trash",
    "Garbage": "trash",
}
# indu22 / griffinbholt 的目录名（首字母大写）→ 我们的类
CAP_MAP = {c.capitalize(): c for c in CLASSES}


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


def read_split(name: str) -> list[tuple[str, str]]:
    with (WGMD_SPLIT_DIR / f"{name}.csv").open(encoding="utf-8") as f:
        return [(r["path"], r["label"]) for r in csv.DictReader(f)]


def dump_dmedhi() -> list[tuple[Path, str, str]]:
    """把 dmedhi parquet 里的图片导出到 data/extra/dmedhi_images/<label>/。"""
    base = EXTRA_DIR / "garbage-image-classification-detection"
    out_dir = EXTRA_DIR / "dmedhi_images"
    out_dir.mkdir(parents=True, exist_ok=True)
    done_flag = out_dir / "_DONE"
    items: list[tuple[Path, str, str]] = []
    if done_flag.exists():
        for label_dir in sorted(out_dir.iterdir()):
            if label_dir.is_dir():
                for f in sorted(label_dir.glob("*.jpg")):
                    items.append((f, label_dir.name, "dmedhi"))
        return items
    n = 0
    for pq in sorted((base / "data").glob("*.parquet")):
        df = pd.read_parquet(pq)
        for i in range(len(df)):
            cls = DMEDHI_MAP.get(str(df.iloc[i]["class_name"]))
            if cls is None:
                continue
            raw = df.iloc[i]["image"]["bytes"]
            d = out_dir / cls
            d.mkdir(parents=True, exist_ok=True)
            p = d / f"dmedhi_{n:05d}.jpg"
            if not p.exists():
                p.write_bytes(raw)
            items.append((p, cls, "dmedhi"))
            n += 1
    done_flag.write_text("done", encoding="utf-8")
    return items


def iter_extra() -> list[tuple[Path, str, str]]:
    """收集所有外部候选 (path, label, source)。"""
    out: list[tuple[Path, str, str]] = []

    # 1) TrashNet（6 类同名）
    tn = ROOT / "data" / "trashnet" / "dataset-resized"
    for cls in ["cardboard", "glass", "metal", "paper", "plastic", "trash"]:
        for f in sorted((tn / cls).glob("*.jpg")):
            out.append((f, cls, "trashnet"))

    # 2) RealWaste（UCI 解压目录：realwaste_uci/realwaste-main/RealWaste/<类别>/*.jpg）
    rw = EXTRA_DIR / "realwaste_uci" / "realwaste-main" / "RealWaste"
    if rw.is_dir():
        for d in sorted(rw.iterdir()):
            if d.is_dir() and d.name in REALWASTE_MAP:
                for f in sorted(d.glob("*.jpg")):
                    out.append((f, REALWASTE_MAP[d.name], "realwaste"))

    # 3) dmedhi（parquet → 导出为图片）
    if (EXTRA_DIR / "garbage-image-classification-detection").is_dir():
        out += dump_dmedhi()

    # 4) indu22 Waste_classification（10 类目录）
    wc = EXTRA_DIR / "Waste_classification"
    if wc.is_dir():
        for d in sorted(wc.iterdir()):
            if d.is_dir() and d.name in CAP_MAP:
                for f in sorted(d.glob("*.jpg")):
                    out.append((f, CAP_MAP[d.name], "indu22"))

    return out


def main() -> None:
    wgmd = {s: read_split(s) for s in ("train", "val", "test")}
    all_wgmd = wgmd["train"] + wgmd["val"] + wgmd["test"]
    print(f"WGMD: train={len(wgmd['train'])} val={len(wgmd['val'])} test={len(wgmd['test'])}", flush=True)

    # 1) WGMD 全集的 MD5
    wgmd_md5: set[str] = set()
    for rel, _ in all_wgmd:
        wgmd_md5.add(md5_file(ROOT / rel))
    print(f"WGMD md5 set: {len(wgmd_md5)}", flush=True)

    # 2) WGMD val/test 的 dHash
    holdout_hashes = [dhash(ROOT / rel) for rel, _ in wgmd["val"] + wgmd["test"]]
    print(f"holdout dHash: {len(holdout_hashes)}", flush=True)

    # 3) 外部候选
    cands = iter_extra()
    print(f"extra candidates: {len(cands)}", flush=True)

    seen: set[str] = set(wgmd_md5)
    kept: list[tuple[Path, str, str]] = []
    stats = Counter()
    for p, label, src in cands:
        try:
            h = md5_file(p)
        except OSError:
            stats[f"{src}:unreadable"] += 1
            continue
        if h in seen:
            stats[f"{src}:drop_md5"] += 1
            continue
        try:
            dh = dhash(p)
        except Exception:
            stats[f"{src}:unreadable"] += 1
            continue
        near = any((dh ^ hh).bit_count() <= 6 for hh in holdout_hashes)
        if near:
            stats[f"{src}:drop_near"] += 1
            continue
        seen.add(h)
        kept.append((p, label, src))
        stats[f"{src}:kept"] += 1

    print("dedupe stats:", dict(stats), flush=True)

    # 4) 写 splits_wide
    WIDE_SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    train_rows = [list(r) for r in wgmd["train"]]
    for p, label, _ in kept:
        train_rows.append([p.relative_to(ROOT).as_posix(), label])
    for name, rows in (("train", train_rows), ("val", wgmd["val"]), ("test", wgmd["test"])):
        with (WIDE_SPLIT_DIR / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["path", "label"])
            writer.writerows(rows)

    # 5) 汇总
    base_counts = Counter(lbl for _, lbl in wgmd["train"])
    extra_counts = Counter(lbl for _, lbl, _ in kept)
    summary = {
        "wgmd_train": dict(base_counts),
        "extra_kept": dict(extra_counts),
        "extra_total_kept": len(kept),
        "wide_train_total": len(train_rows),
        "stats": dict(stats),
        "sources_kept": dict(Counter(src for _, _, src in kept)),
    }
    with (ROOT / "results" / "wide_data_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), flush=True)
    print("written data/splits_wide/")


if __name__ == "__main__":
    main()
