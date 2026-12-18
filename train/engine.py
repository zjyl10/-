"""训练循环与公共工具：供 train_cnn.py 与 train_transfer.py 复用。"""

from __future__ import annotations

import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import CLASSES, IMG_SIZE


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_params(model: nn.Module) -> float:
    """参数量，单位：百万（M）。"""
    return sum(p.numel() for p in model.parameters()) / 1e6


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    arch: str,
    epochs: int,
    lr: float,
    ckpt_path: Path,
    history_path: Path,
    weight_decay: float = 1e-4,
) -> dict:
    """训练并保存验证集最优权重，同时把逐 epoch 记录写入 CSV。"""
    device = get_device()
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    history: list[dict] = []
    best_val_acc = -1.0
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc, 4),
                "val_loss": round(val_loss, 4),
                "val_acc": round(val_acc, 4),
            }
        )
        mark = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "arch": arch,
                    "state_dict": model.state_dict(),
                    "classes": CLASSES,
                    "img_size": IMG_SIZE,
                    "val_acc": best_val_acc,
                    "epochs": epochs,
                    "lr": lr,
                },
                ckpt_path,
            )
            mark = " *"
        print(
            f"[{arch}] epoch {epoch:02d}/{epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}{mark}",
            flush=True,
        )
    train_time = time.perf_counter() - start

    # 补写训练耗时，供 evaluate.py 填入对比表
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt["train_time_s"] = round(train_time, 1)
    torch.save(ckpt, ckpt_path)

    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    return {
        "arch": arch,
        "best_val_acc": round(best_val_acc, 4),
        "train_time_s": round(train_time, 1),
        "ckpt": str(ckpt_path),
    }
