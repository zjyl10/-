"""数据加载与图像增强：供训练与评估脚本复用。"""

from __future__ import annotations

import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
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
    "textile",
    "trash",
    "vegetation",
]
IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transform(train: bool) -> transforms.Compose:
    """训练集用在线增强；验证 / 测试集只做缩放裁剪，保证评估可复现。"""
    if train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(15),
                transforms.ColorJitter(0.2, 0.2, 0.2),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(int(IMG_SIZE * 1.15)),
            transforms.CenterCrop(IMG_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class SplitDataset(Dataset):
    """按 data/splits/<split>.csv 读取图片，返回 (tensor, label)。"""

    def __init__(self, split: str, transform: transforms.Compose | None = None):
        csv_path = SPLIT_DIR / f"{split}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"{csv_path} 不存在，请先运行 python train/prepare_data.py")
        with csv_path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.samples = [(ROOT / row["path"], CLASSES.index(row["label"])) for row in rows]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def build_loader(
    split: str,
    batch_size: int = 32,
    train: bool | None = None,
    seed: int | None = None,
    num_workers: int = 4,
) -> DataLoader:
    """构建 DataLoader；数据解码与增强交给多进程 worker，避免 CPU 端拖慢 GPU。"""
    if train is None:
        train = split == "train"
    dataset = SplitDataset(split, build_transform(train))
    generator = torch.Generator().manual_seed(seed) if (train and seed is not None) else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        generator=generator,
    )
