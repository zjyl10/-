"""在测试集上评估模型，输出对比表、混淆矩阵与最优权重。

用法:
    python train/evaluate.py
    python train/evaluate.py --ckpts models/cnn_best.pt models/mobilenet_v2_best.pt models/resnet18_best.pt
输出:
    results/comparison.csv         每个模型一行：Accuracy / macro P-R-F1 / 推理耗时
    results/confusion_matrix.png   最优模型的混淆矩阵
    results/confusion_matrix_<arch>.png  每个模型的混淆矩阵
    results/per_class_metrics.csv  最优模型的各类别指标
    models/best_model.pt           按验证集准确率选出的最优权重（供推理接口加载）
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from dataset import CLASSES, IMG_SIZE, SplitDataset, build_transform  # noqa: E402
from engine import count_params, get_device  # noqa: E402
from model import build_model  # noqa: E402

DEFAULT_CKPTS = [
    ROOT / "models" / "cnn_best.pt",
    ROOT / "models" / "mobilenet_v2_best.pt",
    ROOT / "models" / "resnet18_best.pt",
]


@torch.no_grad()
def predict_all(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    for images, labels in loader:
        logits = model(images.to(device))
        y_true.extend(labels.tolist())
        y_pred.extend(logits.argmax(dim=1).cpu().tolist())
    return np.array(y_true), np.array(y_pred)


@torch.no_grad()
def measure_inference_ms(model, dataset: SplitDataset, device, n: int = 100) -> float:
    """单张图片前向推理耗时（毫秒，batch=1，跨类别等距抽 n 张测试图平均）。"""
    model.eval()
    n = min(n, len(dataset))
    step = max(1, len(dataset) // n)
    tensors = [dataset[i][0].unsqueeze(0).to(device) for i in range(0, len(dataset), step)][:n]
    for tensor in tensors[:5]:  # 预热
        model(tensor)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for tensor in tensors:
        model(tensor)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - start) / n * 1000


def save_confusion_matrix(cm: np.ndarray, class_names: list[str], path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="评估模型并输出对比表")
    parser.add_argument("--ckpts", nargs="+", type=Path, default=DEFAULT_CKPTS)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    device = get_device()
    test_dataset = SplitDataset("test", build_transform(train=False))
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    print(f"设备: {device}；测试集 {len(test_dataset)} 张")

    rows: list[dict] = []
    results: list[tuple[dict, np.ndarray, np.ndarray, np.ndarray, Path]] = []
    for ckpt_path in args.ckpts:
        if not ckpt_path.exists():
            print(f"跳过不存在的权重: {ckpt_path}")
            continue
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        arch = ckpt["arch"]
        classes = ckpt["classes"]
        if list(classes) != CLASSES or ckpt.get("img_size") != IMG_SIZE:
            print(f"跳过与当前类别/输入尺寸不一致的权重: {ckpt_path}")
            continue
        model = build_model(arch, num_classes=len(classes), pretrained=False)
        model.load_state_dict(ckpt["state_dict"])
        model.to(device)

        y_true, y_pred = predict_all(model, test_loader, device)
        accuracy = accuracy_score(y_true, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="macro", zero_division=0
        )
        cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
        latency = measure_inference_ms(model, test_dataset, device)

        row = {
            "model": ckpt_path.stem.replace("_best", ""),
            "arch": arch,
            "epochs": ckpt.get("epochs", ""),
            "lr": ckpt.get("lr", ""),
            "train_time_s": ckpt.get("train_time_s", ""),
            "params_M": round(count_params(model), 2),
            "val_acc": round(ckpt.get("val_acc", 0.0), 4),
            "accuracy": round(float(accuracy), 4),
            "precision_macro": round(float(precision), 4),
            "recall_macro": round(float(recall), 4),
            "f1_macro": round(float(f1), 4),
            "inference_ms": round(latency, 2),
        }
        rows.append(row)
        results.append((row, cm, y_true, y_pred, ckpt_path))
        print(f"[{row['model']}] acc={row['accuracy']:.4f} f1={row['f1_macro']:.4f} "
              f"inference={row['inference_ms']:.2f} ms")

        save_confusion_matrix(
            cm, classes, ROOT / "results" / f"confusion_matrix_{arch}.png", f"混淆矩阵 · {row['model']}"
        )

    if not rows:
        sys.exit("没有可评估的权重，请先运行训练脚本")

    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    with (results_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # 按验证集准确率选最优（不看测试集，避免测试集泄漏到模型选择）
    best_row, best_cm, best_y_true, best_y_pred, best_ckpt = max(
        results, key=lambda item: item[0]["val_acc"]
    )
    shutil.copyfile(best_ckpt, ROOT / "models" / "best_model.pt")
    save_confusion_matrix(
        best_cm, CLASSES, results_dir / "confusion_matrix.png", f"最优模型混淆矩阵 · {best_row['model']}"
    )

    # 最优模型的各类别指标（供报告分析易混淆类别）
    precision, recall, f1, support = precision_recall_fscore_support(
        best_y_true, best_y_pred, labels=list(range(len(CLASSES))), zero_division=0
    )
    with (results_dir / "per_class_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "precision", "recall", "f1", "support"])
        for i, name in enumerate(CLASSES):
            writer.writerow([name, round(float(precision[i]), 4), round(float(recall[i]), 4),
                             round(float(f1[i]), 4), int(support[i])])

    print(f"\n最优模型（按 val_acc）: {best_row['model']}，已复制到 models/best_model.pt")
    print(f"对比表已写入: {results_dir / 'comparison.csv'}")


if __name__ == "__main__":
    main()
