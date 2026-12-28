# 智能垃圾分类助手（人工智能导论大作业）

上传一张生活物品照片，模型识别 **物品类别（12 类）**，再查表给出 **垃圾大类**（可回收物 / 厨余垃圾 / 有害垃圾 / 其他垃圾）与 **投放提示**。

- 数据：6 个公开来源汇总成统一池（去重后 23,056 张，12 类）；每个来源×类别分层抽 10% 作 holdout（2,307 张，**不参与训练**）
- 最优模型：**EfficientNetV2-S**（20.19 M 参数），holdout Acc **95.10%**，macro-F1 0.9509 → `models/best_model.pt`
- 前端：Streamlit 界面（`app/app.py`，由前端同学负责）

## 目录结构

```
.
├── README.md
├── requirements.txt
├── data/
│   ├── README.md              # 主数据集（WGMD）来源、许可、类别定义
│   ├── pool/splits/           # 统一池 12 类划分：train(18670) / val(2079) / holdout(2307)
│   └── splits/                # 早期 WGMD-only 10 类划分（旧对比实验用）
├── train/
│   ├── prepare_pool.py        # 统一池：6 来源汇总 → 去重 → 分层划分
│   ├── run_pool_experiment.py # 池上训练（EfficientNetV2-S / MobileNetV2）+ holdout 评估
│   ├── prepare_wide.py / run_wide_experiment.py   # 中期扩数据实验（保留）
│   ├── prepare_data.py        # 早期 WGMD 10 类划分
│   ├── dataset.py             # 数据加载与增强（CLASSES = 12 类）
│   ├── model.py               # SmallCNN / MobileNetV2 / ResNet18 / EfficientNetV2-S
│   ├── engine.py              # 训练循环、验证、保存最优权重
│   ├── train_cnn.py / train_transfer.py / evaluate.py   # 早期 10 类三组对比
├── backend/                   # 推理接口（前端调用）
│   ├── predict.py             # predict(image) -> dict
│   └── class_map.json         # 12 类 → 中文名 / 垃圾大类 / 投放提示
├── models/                    # 模型权重（仅 best_model.pt 入库）
├── results/                   # 实验结果（pool_*、wide_*、comparison.csv 等）
├── app/                       # 前端界面
└── demo/                      # 演示截图 / 视频
```

## 环境依赖

Python 3.14（3.10+ 均可），PyTorch 2.11（CUDA 12.8 版）。

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

- 无 NVIDIA GPU 时去掉 `--extra-index-url` 即可（CPU 版能跑，训练慢很多）；
- 国内下载慢可在命令后加 `-i https://pypi.tuna.tsinghua.edu.cn/simple`；
- 首次训练会自动下载 ImageNet 预训练权重（torchvision）。

## 数据准备

统一池由 6 个公开来源汇总而成（详见 `train/prepare_pool.py` 顶部注释的目录约定）：

| 来源 | 原始张数 | 许可 | 备注 |
| --- | ---: | --- | --- |
| Waste Garbage Management Dataset（HF，主数据） | 19,762 | MIT | 10 类 |
| RealWaste（UCI） | 4,752 | CC BY 4.0 | 9 类；新增 textile、vegetation 两类 |
| dmedhi/garbage-image-classification-detection（HF） | 3,491 | CC BY 4.0 | Roboflow 实拍 |
| indu22/Waste_classification（HF） | 1,000 | 未标注 | 10 类小集 |
| TrashNet（HF / GitHub） | 2,527 | MIT | 6 类 |
| Qween0fPandora/Garbage_Classification_Original_Dataset（HF） | 11,097 | 未标注 | 5 类 |

汇总 42,629 张 → MD5 去重 28,449 → dHash 近重复去重 23,056 → 每个（来源×类别）分层：**holdout 10% → val 10% → train**。

```bash
python train/prepare_pool.py     # → data/pool/splits/{train,val,holdout}.csv（种子固定可复现）
```

**12 类 → 4 大类**（见 `backend/class_map.json`）：

| 垃圾大类 | 物品类别 |
| --- | --- |
| 可回收物 | cardboard 纸板、clothes 旧衣物、glass 玻璃、metal 金属、paper 纸张、plastic 塑料、shoes 鞋、**textile 织物垃圾** |
| 厨余垃圾 | biological 厨余垃圾、**vegetation 绿化垃圾** |
| 有害垃圾 | battery 电池 |
| 其他垃圾 | trash 其他垃圾 |

## 训练与评估

池上训练（同口径：30 epochs、batch 32、AdamW wd=1e-4 + 余弦退火、seed 42、lr 1e-4）：

```bash
python train/run_pool_experiment.py train    # pool_efficientnet_v2_s + pool_mobilenet_v2
python train/run_pool_experiment.py eval     # holdout 评估 → results/pool_comparison.csv
```

早期 10 类三组对比（`train_cnn.py` / `train_transfer.py` / `evaluate.py`）和扩数据教训实验（`run_wide_experiment.py`）的脚本与结果也保留在仓库中（`results/comparison.csv`、`results/wide_comparison.csv`、`results/wide_summary.md`）。

## 实验结果（统一池 holdout，2,307 张，未参与训练）

| 模型 | val Acc | **holdout Acc** | holdout macro-F1 |
| --- | ---: | ---: | ---: |
| **pool_efficientnet_v2_s**（最优） | 0.9634 | **0.9510** | 0.9509 |
| pool_mobilenet_v2 | 0.9452 | 0.9371 | 0.9320 |

按来源（EfficientNetV2-S）：wgmd 0.9570（1,719）· realwaste 0.9458（461）· qween 1.0000（60）· indu22 0.9167（12）· dmedhi 0.7636（55，实拍场景最难）

每类 F1（EfficientNetV2-S）：clothes 0.987 · textile 0.984 · battery 0.980 · vegetation 0.977 · shoes 0.971 · biological 0.968 · glass 0.955 · paper 0.935 · cardboard 0.934 · metal 0.929 · plastic 0.918 · trash 0.875

- 完整表格：`results/pool_comparison.csv`；每类指标：`results/pool_per_class_metrics.csv`；数据统计：`results/pool_data_summary.json`
- 早期 10 类 WGMD 测试集（2,961 张）上：cnn 0.7855 / mobilenet_v2 0.9585 / resnet18 0.9612（`results/comparison.csv`）；扩数据实验见 `results/wide_comparison.csv`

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

本地验证：`python -c "from backend.predict import predict; print(predict('某张图片.jpg'))"`。

## 模型权重获取方式

- **最优模型权重 `models/best_model.pt`（约 82 MB，EfficientNetV2-S，12 类）已随仓库提交**：克隆后即可直接推理（`from backend.predict import predict`）。
- 其余权重（`models/pool_mobilenet_v2.pt` 约 9 MB 等）不随仓库提交；可用上面的训练命令复现（`python train/run_pool_experiment.py train`，RTX 5070 约 2.5 小时跑完两个模型）。

## 数据来源与许可

- **Waste Garbage Management Dataset**（主数据）：Suman Kunwar（D.Waste.app）；Hugging Face <https://huggingface.co/datasets/steveharianto/waste-garbage-management-dataset>；MIT；亦见阿里云天池 <https://tianchi.aliyun.com/dataset/200418>。参考论文：*Managing Household Waste Through Transfer Learning*。
- **RealWaste**：UCI Machine Learning Repository（id 908），CC BY 4.0。
- **dmedhi/garbage-image-classification-detection**：Hugging Face，CC BY 4.0（Roboflow garbage-classifier-oehkt）。
- **indu22/Waste_classification**、**Qween0fPandora/Garbage_Classification_Original_Dataset**：Hugging Face 公开数据集（页面未标注 license）。
- **TrashNet**：Gary Thung & Mindy Yang，<https://github.com/garythung/trashnet>，MIT。
- **预训练权重**：torchvision ImageNet 权重（BSD-3-Clause）；**框架**：PyTorch 2.11、torchvision 0.26、scikit-learn（BSD-3-Clause）。

## 成员分工与贡献比例

| 成员 | 负责内容 |
| --- | --- |
| A（前端） | Streamlit 界面、置信度图表、错误提示、前后端联调、演示录屏、报告「系统设计」 |
| B（后端） | 数据处理与划分、模型训练与对比实验、评估与混淆矩阵、推理接口 `predict()`、报告「数据集与模型方法」「实验结果与分析」 |

贡献比例：A、B 各约 50%，合计 100%（按实际完成情况在报告附录中最终确认）。
