"""统一池实验：在 data/pool/splits 上训练主模型并评估 holdout（总体 + 分来源）。

用法:
    python train/run_pool_experiment.py train   # 训练 EfficientNetV2-S 与 MobileNetV2（各 30 epochs）
    python train/run_pool_experiment.py eval    # 在 holdout 上评估 → results/pool_comparison.csv
    python train/run_pool_experiment.py all
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

# 内存紧张时（多进程 worker 里）限制 BLAS 线程数，避免 OpenBLAS 申请内存失败
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

import dataset as ds_mod  # noqa: E402
from dataset import CLASSES, SplitDataset, build_loader, build_transform  # noqa: E402
from engine import count_params, fit, get_device, set_seed  # noqa: E402
from model import build_model  # noqa: E402

MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
POOL_SPLIT_DIR = ROOT / "data" / "pool" / "splits"

# (name, arch, epochs, lr)
POOL_CONFIGS = [
    ("pool_efficientnet_v2_s", "efficientnet_v2_s", 30, 1e-4),
    ("pool_mobilenet_v2", "mobilenet_v2", 30, 1e-4),
]


def train() -> None:
    ds_mod.SPLIT_DIR = POOL_SPLIT_DIR
    for name, arch, epochs, lr in POOL_CONFIGS:
        ckpt_path = MODELS_DIR / f"{name}.pt"
        if ckpt_path.exists():
            print(f"skip {name}: {ckpt_path.name} exists", flush=True)
            continue
        print(f"\n=== {name} (arch={arch}, epochs={epochs}, lr={lr}) ===", flush=True)
        set_seed(42)
        model = build_model(arch, num_classes=len(CLASSES), pretrained=True)
        train_loader = build_loader("train", batch_size=32, seed=42, num_workers=2)
        val_loader = build_loader("val", batch_size=32, num_workers=0)
        fit(model, train_loader, val_loader, arch=arch, epochs=epochs, lr=lr,
            ckpt_path=ckpt_path, history_path=RESULTS_DIR / f"pool_history_{name}.csv")
        torch.cuda.empty_cache()


@torch.no_grad()
def _predict(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        out = model(x.to(device))
        ys.extend(y.tolist())
        ps.extend(out.argmax(1).cpu().tolist())
    return np.array(ys), np.array(ps)


def eval_all() -> None:
    device = get_device()
    ds_mod.SPLIT_DIR = POOL_SPLIT_DIR
    ds = SplitDataset("holdout", build_transform(False))
    loader = DataLoader(ds, batch_size=64, shuffle=False)
    with (POOL_SPLIT_DIR / "holdout.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    sources = [r["source"] for r in rows]
    labels = [r["label"] for r in rows]

    entries = [(n, MODELS_DIR / f"{n}.pt") for n, *_ in POOL_CONFIGS]

    out_rows = []
    for name, path in entries:
        if not path.exists():
            print("missing", path, flush=True)
            continue
        ck = torch.load(path, map_location="cpu", weights_only=False)
        classes = ck["classes"]
        model = build_model(ck["arch"], num_classes=len(classes), pretrained=False)
        model.load_state_dict(ck["state_dict"])
        model.to(device)
        y_true, y_pred = _predict(model, loader, device)
        # 旧 10 类模型的 classes 与当前 12 类顺序不一致 -> 映射到 label 名再比较
        pred_names = [classes[int(p)] for p in y_pred]
        true_names = [CLASSES[int(t)] for t in y_true]
        ok = np.array([a == b for a, b in zip(pred_names, true_names)])
        acc = float(ok.mean())
        _, _, f1, _ = precision_recall_fscore_support(
            [true_names[i] for i in range(len(true_names))], pred_names,
            labels=CLASSES, average="macro", zero_division=0,
        )
        row = {
            "name": name, "arch": ck["arch"], "epochs": ck.get("epochs", ""), "lr": ck.get("lr", ""),
            "params_M": round(count_params(model), 2), "val_acc": round(float(ck.get("val_acc", 0.0)), 4),
            "holdout_acc": round(acc, 4), "holdout_f1_macro": round(float(f1), 4),
        }
        by_src = defaultdict(list)
        for i, s in enumerate(sources):
            by_src[s].append(bool(ok[i]))
        for s in sorted(by_src):
            row[f"acc_{s}"] = round(float(np.mean(by_src[s])), 4)
        out_rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

        # 各类别指标（最优池模型保存）
        if name == POOL_CONFIGS[0][0]:
            p, r, f1c, sup = precision_recall_fscore_support(
                true_names, pred_names, labels=CLASSES, zero_division=0
            )
            with (RESULTS_DIR / "pool_per_class_metrics.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["class", "precision", "recall", "f1", "support"])
                for i, c in enumerate(CLASSES):
                    w.writerow([c, round(float(p[i]), 4), round(float(r[i]), 4), round(float(f1c[i]), 4), int(sup[i])])

    if out_rows:
        keys = []
        for r in out_rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with (RESULTS_DIR / "pool_comparison.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(out_rows)
        print("written results/pool_comparison.csv", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["train", "eval", "all"])
    args = parser.parse_args()
    if args.stage in ("train", "all"):
        train()
    if args.stage in ("eval", "all"):
        eval_all()


if __name__ == "__main__":
    main()
