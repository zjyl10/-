"""扩数据实验：天池 4 大类预训练 + 扩增数据 10 类微调 + 统一评估。

用法:
    python train/run_wide_experiment.py pretrain   # 天池 175980 train（4 大类）预训练 MobileNetV2
    python train/run_wide_experiment.py train      # 用扩增数据（data/splits_wide）训练 4 组模型
    python train/run_wide_experiment.py eval       # WGMD test + 天池 val 统一评估 → results/wide_comparison.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

import dataset as ds_mod  # noqa: E402
from dataset import CLASSES, IMG_SIZE, SplitDataset, build_loader, build_transform  # noqa: E402
from engine import count_params, fit, get_device, set_seed  # noqa: E402
from model import build_model  # noqa: E402

MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
WIDE_SPLIT_DIR = ROOT / "data" / "splits_wide"
TIANCHI_TRAIN_DIR = ROOT / "data" / "tianchi" / "output_train_dir"
TIANCHI_VAL_DIR = ROOT / "data" / "tianchi" / "output_val_dir"
TIANCHI_CLASSES = ["其他垃圾", "厨余垃圾", "可回收物", "有害垃圾"]  # 文件夹 0–3
PRETRAIN_CKPT = MODELS_DIR / "wide_pretrain_tianchi_mobilenet_v2.pt"

# (name, arch, init, epochs, lr)
WIDE_CONFIGS = [
    ("wide_mobilenet_v2", "mobilenet_v2", "imagenet", 30, 1e-4),
    ("wide_pretrained_mobilenet_v2", "mobilenet_v2", "tianchi", 30, 1e-4),
    ("wide_resnet18", "resnet18", "imagenet", 30, 1e-4),
    ("wide_efficientnet_v2_s", "efficientnet_v2_s", "imagenet", 30, 1e-4),
]
BASELINE_CKPTS = [
    ("baseline_cnn", MODELS_DIR / "cnn_best.pt"),
    ("baseline_mobilenet_v2", MODELS_DIR / "mobilenet_v2_best.pt"),
    ("baseline_resnet18", MODELS_DIR / "resnet18_best.pt"),
]


def list_tianchi(base: Path) -> list[tuple[Path, int]]:
    items: list[tuple[Path, int]] = []
    for label in range(4):
        d = base / str(label)
        for f in sorted(d.iterdir()):
            if f.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                items.append((f, label))
    return items


class ListDataset(Dataset):
    def __init__(self, items: list[tuple[Path, int]], transform=None):
        self.items = items
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        p, y = self.items[i]
        img = Image.open(p).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, y


def pretrain(epochs: int = 10, lr: float = 1e-4, batch_size: int = 32) -> None:
    """天池 175980 train（4 大类）上预训练 MobileNetV2；内部 9:1 划分选最优 epoch。"""
    set_seed(42)
    device = get_device()
    items = list_tianchi(TIANCHI_TRAIN_DIR)
    by: dict[int, list] = defaultdict(list)
    for it in items:
        by[it[1]].append(it)
    tr, va = [], []
    for y, arr in by.items():
        random.Random(100 + y).shuffle(arr)
        k = int(len(arr) * 0.9)
        tr += arr[:k]
        va += arr[k:]
    print(f"tianchi pretrain: train={len(tr)} val={len(va)}", flush=True)

    train_ds = ListDataset(tr, build_transform(True))
    val_ds = ListDataset(va, build_transform(False))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4)

    model = build_model("mobilenet_v2", num_classes=4, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    best = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        tl = c = n = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            tl += loss.item() * y.size(0)
            c += (out.argmax(1) == y).sum().item()
            n += y.size(0)
        scheduler.step()
        model.eval()
        vc = vn = 0
        with torch.no_grad():
            for x, y in val_loader:
                out = model(x.to(device))
                vc += (out.argmax(1).cpu() == y).sum().item()
                vn += y.size(0)
        vacc = vc / vn
        print(f"[pretrain tianchi] epoch {epoch:02d}/{epochs} train_loss={tl/n:.4f} train_acc={c/n:.4f} val_acc={vacc:.4f}", flush=True)
        if vacc > best:
            best = vacc
            torch.save(
                {
                    "arch": "mobilenet_v2",
                    "state_dict": model.state_dict(),
                    "classes": TIANCHI_CLASSES,
                    "img_size": IMG_SIZE,
                    "val_acc": best,
                    "epochs": epochs,
                    "lr": lr,
                },
                PRETRAIN_CKPT,
            )
    print("pretrain done, best val_acc", best, flush=True)


def load_matching_state(model: nn.Module, ckpt_path: Path) -> None:
    """把预训练权重里形状匹配的张量载入模型（分类头形状不同自动跳过）。"""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    msd = model.state_dict()
    keep = {k: v for k, v in sd.items() if k in msd and msd[k].shape == v.shape}
    model.load_state_dict(keep, strict=False)
    print(f"loaded {len(keep)}/{len(sd)} tensors from {ckpt_path.name}", flush=True)


def train_wide() -> None:
    ds_mod.SPLIT_DIR = WIDE_SPLIT_DIR
    for name, arch, init, epochs, lr in WIDE_CONFIGS:
        ckpt_path = MODELS_DIR / f"{name}.pt"
        if ckpt_path.exists():
            print(f"skip {name}: {ckpt_path.name} exists", flush=True)
            continue
        print(f"\n=== {name} (arch={arch}, init={init}, epochs={epochs}, lr={lr}) ===", flush=True)
        set_seed(42)
        model = build_model(arch, num_classes=len(CLASSES), pretrained=True)
        if init == "tianchi":
            load_matching_state(model, PRETRAIN_CKPT)
        train_loader = build_loader("train", batch_size=32, seed=42)
        val_loader = build_loader("val", batch_size=32)
        fit(
            model,
            train_loader,
            val_loader,
            arch=arch,
            epochs=epochs,
            lr=lr,
            ckpt_path=ckpt_path,
            history_path=RESULTS_DIR / f"wide_history_{name}.csv",
        )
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
    ds_mod.SPLIT_DIR = ROOT / "data" / "splits"
    test_ds = SplitDataset("test", build_transform(False))
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)
    tval = list_tianchi(TIANCHI_VAL_DIR)
    tval_loader = DataLoader(ListDataset(tval, build_transform(False)), batch_size=64, shuffle=False)

    with open(ROOT / "backend" / "class_map.json", encoding="utf-8") as f:
        cmap = json.load(f)
    cat_of = {i: cmap[c]["category"] for i, c in enumerate(CLASSES)}

    entries = list(BASELINE_CKPTS) + [(n, MODELS_DIR / f"{n}.pt") for n, *_ in WIDE_CONFIGS]
    rows = []
    for name, path in entries:
        if not path.exists():
            print("missing", path, flush=True)
            continue
        ck = torch.load(path, map_location="cpu", weights_only=False)
        arch = ck["arch"]
        classes = ck["classes"]
        model = build_model(arch, num_classes=len(classes), pretrained=False)
        model.load_state_dict(ck["state_dict"])
        model.to(device)
        y_true, y_pred = _predict(model, test_loader, device)
        acc = float((y_true == y_pred).mean())
        _, _, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
        ty, tp = _predict(model, tval_loader, device)
        agree = np.array([cat_of[int(ci)] == TIANCHI_CLASSES[int(tl)] for ci, tl in zip(tp, ty)])
        per = [float(agree[ty == i].mean()) if (ty == i).any() else float("nan") for i in range(4)]
        row = {
            "name": name,
            "arch": arch,
            "epochs": ck.get("epochs", ""),
            "lr": ck.get("lr", ""),
            "params_M": round(count_params(model), 2),
            "val_acc": round(float(ck.get("val_acc", 0.0)), 4),
            "wgmd_test_acc": round(acc, 4),
            "wgmd_test_f1": round(float(f1), 4),
            "tianchi_val_agree": round(float(agree.mean()), 4),
            "agree_other": round(per[0], 4),
            "agree_kitchen": round(per[1], 4),
            "agree_recyclable": round(per[2], 4),
            "agree_hazardous": round(per[3], 4),
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    if rows:
        with (RESULTS_DIR / "wide_comparison.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print("written results/wide_comparison.csv", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["pretrain", "train", "eval", "all"])
    args = parser.parse_args()
    if args.stage in ("pretrain", "all"):
        pretrain()
    if args.stage in ("train", "all"):
        train_wide()
    if args.stage in ("eval", "all"):
        eval_all()


if __name__ == "__main__":
    main()
