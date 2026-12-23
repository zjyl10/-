# 智能垃圾分类助手（人工智能导论大作业）

上传一张生活物品照片，模型识别**物品类别**（10 类），再查表给出**垃圾大类**（可回收物 / 厨余垃圾 / 有害垃圾 / 其他垃圾）与**投放提示**。

- 数据集：[Waste Garbage Management Dataset](https://huggingface.co/datasets/steveharianto/waste-garbage-management-dataset)（10 类，19,762 张，MIT）
- 对比模型：轻量 CNN（从零训练） / MobileNetV2（ImageNet 预训练微调） / ResNet18（ImageNet 预训练微调）
- 前端：Streamlit 界面（`app/app.py`，由前端同学负责）

## 目录结构

```
.
├── README.md
├── requirements.txt
├── data/
│   ├── README.md              # 数据来源、许可、类别定义、划分方式
│   └── splits/                # train / val / test 划分清单（seed=42，可复现）
├── train/                     # 训练与评估
│   ├── prepare_data.py        # 校验、去重、分层划分
│   ├── dataset.py             # 数据加载与增强
│   ├── model.py               # SmallCNN / MobileNetV2 / ResNet18
│   ├── engine.py              # 训练循环、验证、保存最优权重
│   ├── train_cnn.py           # 第 1 组：轻量 CNN 从零训练
│   ├── train_transfer.py      # 第 2、3 组：迁移学习微调（--arch mobilenet_v2|resnet18）
│   └── evaluate.py            # 测试集评估 → comparison.csv / 混淆矩阵 / best_model.pt
├── backend/                   # 推理接口（前端调用）
│   ├── predict.py             # predict(image) -> dict
│   └── class_map.json         # 类别 → 中文名 / 垃圾大类 / 投放提示
├── models/                    # 模型权重（仅 best_model.pt 入库，其余本地生成）
├── results/                   # 实验结果（comparison.csv、混淆矩阵、训练日志等）
├── app/                       # 前端界面（app.py）
└── demo/                      # 演示截图 / 视频
```

## 环境依赖

Python 3.14（3.10+ 均可），PyTorch 2.11（CUDA 12.8 版）。

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

- 无 NVIDIA GPU 时去掉 `--extra-index-url` 即可（CPU 版，训练会慢很多，但能跑）；
- 国内下载慢可在命令后加 `-i https://pypi.tuna.tsinghua.edu.cn/simple`；
- 首次运行 `train_transfer.py` 会自动下载 ImageNet 预训练权重（约 60 MB）。

## 数据准备

1. 从 <https://huggingface.co/datasets/steveharianto/waste-garbage-management-dataset> 下载 10 个类别目录，放到 `data/waste-garbage-management/<类别>/`（也可用镜像 `hf-mirror.com`）；类别与张数见 [`data/README.md`](data/README.md)。
2. 生成划分清单（fixed seed，与仓库里的 `data/splits/` 完全一致）：

```bash
python train/prepare_data.py
```

类别（10 类）→ 垃圾大类映射：battery（电池）→ 有害垃圾；biological（厨余垃圾）→ 厨余垃圾；cardboard（纸板）、clothes（旧衣物）、glass（玻璃）、metal（金属）、paper（纸张）、plastic（塑料）、shoes（鞋）→ 可回收物；trash（其他垃圾）→ 其他垃圾。覆盖四大垃圾大类。

## 训练方式

三组实验使用**同一数据划分、同一增强、同一随机种子（42）、同样的 epoch 预算（30）、batch size 32、AdamW（wd=1e-4）+ 余弦退火**；学习率按模型类型设定：从零训练 1e-3，预训练微调 1e-4。

```bash
python train/train_cnn.py                                   # 第 1 组：轻量 CNN，30 epochs
python train/train_transfer.py --arch mobilenet_v2          # 第 2 组：MobileNetV2 微调，30 epochs
python train/train_transfer.py --arch resnet18              # 第 3 组：ResNet18 微调，30 epochs
python train/evaluate.py                                    # 测试集评估 + 选最优 + 画混淆矩阵
```

输出：`models/{cnn,mobilenet_v2,resnet18}_best.pt`、`models/best_model.pt`（按验证集准确率选出的最优权重）、`results/comparison.csv`、`results/confusion_matrix*.png`、`results/per_class_metrics.csv`、`results/history_*.csv`、`results/train_log_*.txt`。

## 实验结果（测试集 2961 张）

| 模型 | 验证集 Acc | 测试集 Acc | Precision (macro) | Recall (macro) | F1 (macro) | 参数量 | 单张推理耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cnn（轻量 CNN 从零） | 0.7701 | 0.7855 | 0.7464 | 0.7526 | 0.7473 | 0.39 M | 1.52 ms |
| mobilenet_v2（微调） | **0.9606** | 0.9585 | 0.9470 | 0.9507 | 0.9488 | 2.24 M | 5.56 ms |
| resnet18（微调） | 0.9562 | **0.9612** | **0.9518** | **0.9535** | **0.9525** | 11.18 M | 3.58 ms |

- 最优模型按**验证集**准确率选出：**mobilenet_v2**（`models/best_model.pt`）；
- 「验证集 Acc」是训练过程中验证集的最优值（保存的是对应 epoch 的权重，不是最后一轮）；
- 完整表格见 [`results/comparison.csv`](results/comparison.csv)，各类别指标见 [`results/per_class_metrics.csv`](results/per_class_metrics.csv)，混淆矩阵见 `results/confusion_matrix.png`；
- 推理耗时口径：`evaluate.py` 为 batch=1 纯前向（跨类别等距抽 100 张测试图平均，含 GPU 同步，RTX 5070 Laptop）；`predict()` 返回的 `time_ms` 含预处理，两者不可直接比较。

## 运行方式

```bash
streamlit run app/app.py
```

前端通过 `from backend.predict import predict` 调用模型，返回：

```python
{
    "class": "塑料",                  # Top-1 物品类别（中文名）
    "confidence": 0.958,             # Top-1 置信度
    "top3": [("塑料", 0.958), ...],   # Top-3 类别及概率
    "category": "可回收物",            # 垃圾大类
    "tip": "清空并简单冲洗后投入可回收物桶（蓝色）",  # 投放建议
    "time_ms": 9.3,                  # 单张推理耗时（毫秒）
}
```

也可直接本地验证：`python -c "from backend.predict import predict; print(predict('某张图片.jpg'))"`。

## 模型权重获取方式

- **最优模型权重 `models/best_model.pt`（约 9 MB，MobileNetV2）已随仓库提交**：克隆仓库后即可直接运行推理（`from backend.predict import predict`），无需重新训练。
- 其余权重（`models/cnn_best.pt`、`models/mobilenet_v2_best.pt`、`models/resnet18_best.pt`）体积较大，不随仓库提交；可按上面「训练方式」重新训练复现（数据集 + `prepare_data.py` 固定 seed=42 + 同样命令，RTX 5070 约 1.5 小时跑完 3 组）。

## 数据来源与许可

- **数据集**：Waste Garbage Management Dataset（Garbage Classification Dataset），作者 Suman Kunwar（D.Waste.app）；Hugging Face: <https://huggingface.co/datasets/steveharianto/waste-garbage-management-dataset>；许可 **MIT**；同一数据集亦见阿里云天池 <https://tianchi.aliyun.com/dataset/200418>。参考论文：*Managing Household Waste Through Transfer Learning*。
- **预训练权重**：torchvision 提供的 ImageNet 权重（MobileNetV2 / ResNet18，BSD-3-Clause）。
- **框架**：PyTorch 2.11（BSD-3-Clause）、torchvision 0.26（BSD-3-Clause）、scikit-learn（BSD-3-Clause）。

## 成员分工与贡献比例

| 成员 | 负责内容 |
| --- | --- |
| A（前端） | Streamlit 界面、置信度图表、错误提示、前后端联调、演示录屏、报告「系统设计」 |
| B（后端） | 数据处理与划分、模型训练与对比实验、评估与混淆矩阵、推理接口 `predict()`、报告「数据集与模型方法」「实验结果与分析」 |

贡献比例：A、B 各约 50%，合计 100%（按实际完成情况在报告附录中最终确认）。
