"""推理接口：加载训练好的模型，对单张图片输出类别、置信度与分类提示。

对外只暴露 predict(image) -> dict，返回字段（见分工方案 4.4）：
    {
        "class": "塑料",                  # Top-1 物品类别（中文名）
        "confidence": 0.95,               # Top-1 置信度
        "top3": [("塑料", 0.95), ...],     # Top-3 类别及概率
        "category": "可回收物",            # 垃圾大类
        "tip": "清空并简单冲洗后……",        # 投放建议
        "time_ms": 23.0,                  # 单张推理耗时（毫秒）
    }
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_model.pt"
CLASS_MAP_PATH = BACKEND_DIR / "class_map.json"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.dataset import IMG_SIZE, build_transform  # noqa: E402
from train.model import build_model  # noqa: E402

_state: dict = {}
_lock = threading.Lock()


def _ensure_loaded() -> None:
    """首次调用时加载模型权重、预处理与类别映射表；之后复用。"""
    if _state:
        return
    with _lock:
        if _state:
            return
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"找不到模型权重 {MODEL_PATH}，请先训练模型并运行 train/evaluate.py"
            )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=False)
        classes: list[str] = ckpt["classes"]
        if ckpt.get("img_size") != IMG_SIZE:
            raise ValueError(f"权重输入尺寸 {ckpt.get('img_size')} 与当前 IMG_SIZE={IMG_SIZE} 不一致")
        with CLASS_MAP_PATH.open(encoding="utf-8") as f:
            class_map: dict = json.load(f)
        missing = [c for c in classes if c not in class_map]
        if missing:
            raise ValueError(f"class_map.json 缺少类别: {missing}")
        model = build_model(ckpt["arch"], num_classes=len(classes), pretrained=False)
        model.load_state_dict(ckpt["state_dict"])
        model.to(device).eval()

        _state.update(
            device=device,
            model=model,
            transform=build_transform(train=False),
            classes=classes,
            class_map=class_map,
        )


def warmup() -> None:
    """提前加载模型并空跑一次前向（应用启动时调用，避免第一张图被首次 CUDA 初始化拖慢）。"""
    _ensure_loaded()
    device: torch.device = _state["device"]
    dummy = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE, device=device)
    with torch.inference_mode():
        _state["model"](dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()


def predict(image) -> dict:
    """对单张图片做预测。

    Args:
        image: PIL.Image、numpy.ndarray（HWC RGB uint8）或图片文件路径。

    Returns:
        见模块文档的返回字段说明。
    """
    _ensure_loaded()
    model: torch.nn.Module = _state["model"]
    device: torch.device = _state["device"]
    classes: list[str] = _state["classes"]
    class_map: dict = _state["class_map"]

    if isinstance(image, (str, Path)):
        image = Image.open(image)
    if isinstance(image, np.ndarray):
        arr = np.asarray(image)
        if arr.dtype.kind == "f":  # 浮点数组: 0–1 视为已归一化, 否则按 0–255 处理
            arr = arr * 255.0 if float(arr.max()) <= 1.0 else arr
        image = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if not isinstance(image, Image.Image):
        raise TypeError("image 需为 PIL.Image、numpy.ndarray 或图片路径")
    image = image.convert("RGB")

    start = time.perf_counter()
    tensor = _state["transform"](image).unsqueeze(0).to(device)
    with torch.inference_mode():
        probs = torch.softmax(model(tensor), dim=1)[0].cpu()
    time_ms = round((time.perf_counter() - start) * 1000, 2)

    k = min(3, len(classes))
    values, indices = torch.topk(probs, k=k)
    top1 = classes[int(indices[0])]
    info = class_map[top1]
    return {
        "class": info["name"],
        "confidence": round(float(values[0]), 4),
        "top3": [(class_map[classes[int(i)]]["name"], round(float(v), 4)) for v, i in zip(values, indices)],
        "category": info["category"],
        "tip": info["tip"],
        "time_ms": time_ms,
    }
