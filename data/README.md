# 数据集说明

> **注（2026-12-28）**：当前训练使用"统一池"（6 个来源汇总，**12 类** = 下列 10 类 + `textile` 织物垃圾、`vegetation` 绿化垃圾），构建脚本 `train/prepare_pool.py`、划分 `data/pool/splits/`、统计 `results/pool_data_summary.json`；详见根目录 README。本文件描述其中的主数据集 WGMD（早期 10 类阶段）。

## 来源与许可

- **数据集**：Garbage Classification Dataset（又称 Waste Garbage Management Dataset）
- **作者 / 发布**：Suman Kunwar（D.Waste.app）；参考论文 *"Managing Household Waste Through Transfer Learning"*
- **获取地址**：Hugging Face <https://huggingface.co/datasets/steveharianto/waste-garbage-management-dataset>（本项目经镜像 `hf-mirror.com` 逐文件下载）；同一数据集亦见于阿里云天池 <https://tianchi.aliyun.com/dataset/200418>（"2025年春人工智能原理-垃圾分类数据集"）
- **许可**：MIT License（Hugging Face 数据集页标注）
- **规模**：19,762 张，10 个物品类别（全部保留，未删类）
- **引用**：Kunwar, S. *Waste Garbage Management Dataset* [Dataset]. Hugging Face. <https://huggingface.co/datasets/steveharianto/waste-garbage-management-dataset>

## 类别定义（10 类 → 四大垃圾大类）

模型输出「物品类别」，再查表得到「垃圾大类 + 投放提示」（`backend/class_map.json`）：

| 英文标签 | 中文名 | 垃圾大类 | 张数 | train | val | test |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| battery | 电池 | 有害垃圾 | 944 | 661 | 142 | 141 |
| biological | 厨余垃圾 | 厨余垃圾 | 997 | 698 | 150 | 149 |
| cardboard | 纸板 | 可回收物 | 1825 | 1278 | 274 | 273 |
| clothes | 旧衣物 | 可回收物 | 5327 | 3729 | 799 | 799 |
| glass | 玻璃 | 可回收物 | 3061 | 2143 | 459 | 459 |
| metal | 金属 | 可回收物 | 1020 | 714 | 153 | 153 |
| paper | 纸张 | 可回收物 | 1680 | 1176 | 252 | 252 |
| plastic | 塑料 | 可回收物 | 1984 | 1389 | 298 | 297 |
| shoes | 鞋 | 可回收物 | 1977 | 1384 | 297 | 296 |
| trash | 其他垃圾 | 其他垃圾 | 947 | 663 | 142 | 142 |
| **合计** | | | **19762** | **13835** | **2966** | **2961** |

## 目录结构

```
data/
├── README.md                        # 本文件（入库）
├── splits/                          # 划分清单（入库）
│   ├── train.csv  val.csv  test.csv # 列：path,label
└── waste-garbage-management/        # 原图，按类别分文件夹（不入库）
    └── battery/ biological/ cardboard/ clothes/ glass/
        metal/ paper/ plastic/ shoes/ trash/
```

> `data/trashnet/`（TrashNet，6 类，MIT）与 `data/tianchi/`（阿里云天池 175980，仅 4 大类标签）为前期备选数据，当前**未使用**。

## 预处理与划分

全部由 `python train/prepare_data.py` 完成（固定 `seed=42`，可复现）：

1. **校验**：Pillow `verify()` 逐张打开，剔除坏图（实际 0 张）；
2. **去重**：对全量文件算 MD5，完全相同的重复图只留一张（实际 0 张）；**去重和划分都发生在任何数据增强之前**；
3. **分层划分**：每个类别内部独立打乱，按 70% / 15% / 15% 切分为 train / val / test（见上表）；
4. **图像预处理**（`train/dataset.py`）：
   - 训练集在线增强：`RandomResizedCrop(224, scale=(0.7, 1.0))`、水平翻转、随机旋转 ±15°、ColorJitter(0.2, 0.2, 0.2)，再 `ToTensor` + ImageNet 均值标准差归一化；
   - 验证 / 测试集只做确定变换：`Resize(257)`（`int(224 * 1.15)`）→ `CenterCrop(224)` → 同样归一化。

## 防泄漏说明与局限

- 三份清单路径两两无交集（19762 张全部落在且只落在一个 split 中）；
- 增强只在训练集在线进行，不落盘、不参与划分；
- 模型选择（`train/evaluate.py`）只看验证集准确率，测试集只用于最终报告成绩；
- **局限**：去重只做了文件 MD5 精确匹配，未做近重复/相似图检测；类别不均衡（clothes 5327 张 vs battery 944 张），报告需如实说明。

## 复现步骤

```bash
# 1. 下载 10 个类别目录（约 900MB），放到 data/waste-garbage-management/<类别>/
#    来源：https://huggingface.co/datasets/steveharianto/waste-garbage-management-dataset
#    国内可用镜像 hf-mirror.com（逐文件下载）
# 2. 生成划分清单（与本仓库 data/splits/ 完全一致）
python train/prepare_data.py
```
