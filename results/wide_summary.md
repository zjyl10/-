# 扩数据实验小结（2026-12-26 凌晨）

> 用户指示：拉数据、可拓类、不 commit、不 push、中间不打断。最终**未做任何 git 提交**。

## 1. 新增外部数据（免费下载，去重后进入训练集）

| 来源 | 原始 | 去重后进入 wide train | 说明 |
| --- | ---: | ---: | --- |
| RealWaste（UCI，CC BY 4.0） | 4,752 | 4,667 | 9 类 → 映射到我们 7 类（Food Organics/Vegetation→biological，Miscellaneous Trash→trash，Textile Trash→clothes） |
| dmedhi/garbage-image-classification-detection（HF，CC BY 4.0） | 3,491 | 2,143 | Roboflow 实拍垃圾（7 类）；281 张 MD5 重复、1067 张与 WGMD val/test 近重复被剔 |
| indu22/Waste_classification（HF） | ~993 | 131 | 10 类小集，861 张 MD5 重复被剔 |
| TrashNet（HF） | 2,527 | 1 | 2,526 张 MD5 重复（TrashNet 基本被 WGMD 覆盖） |
| Qween0fPandora（5 类 11k）、griffinbholt、khoaliamle、keremberke、TACO 等 | — | 未用 | 部分因 HF 429 限流没下完，Qween 下载后未纳入 |

去重规则：MD5 对 WGMD 全集 + dHash 近重复（汉明距离 ≤ 6）对 WGMD val/test。
新增 6,942 张 → **wide train = 20,777**（原 13,835）。val 2,966 / test 2,961 与原版完全相同（可比）。
新增各类：biological 855、cardboard 714、clothes 310、glass 903、metal 1123、paper 966、plastic 1272、trash 784、battery 7、shoes 8。

## 2. 天池 175980 预训练（4 大类）

- 数据：`data/tianchi/output_train_dir` 14,683 张，内部 9:1 → train 13,212 / val 1,471
- 模型：MobileNetV2（ImageNet init）→ 10 epochs，lr 1e-4 → best val **0.9470**
- 权重：`models/wide_pretrain_tianchi_mobilenet_v2.pt`

## 3. 结果（`results/wide_comparison.csv`）

WGMD test = 2961 张（同分布，与原对比表可比）；天池 val = 4169 张（外部，按 4 大类一致率）。

| 模型 | val_acc | WGMD test acc | test F1 | 天池 val 一致率 | 其他 | 厨余 | 可回收物 | 有害 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline_cnn | 0.7701 | 0.7855 | 0.7473 | 0.5952 | 0.056 | 0.550 | 0.788 | 0.179 |
| baseline_mobilenet_v2 | 0.9606 | 0.9585 | 0.9488 | **0.6631** | 0.144 | 0.727 | **0.805** | 0.532 |
| baseline_resnet18 | 0.9562 | 0.9612 | 0.9525 | 0.6360 | 0.140 | 0.776 | 0.749 | 0.572 |
| wide_mobilenet_v2 | 0.9575 | 0.9541 | 0.9446 | 0.6120 | 0.215 | 0.704 | 0.707 | 0.567 |
| wide_pretrained_mobilenet_v2（天池预训练 init） | 0.9552 | 0.9541 | 0.9413 | 0.6387 | 0.264 | 0.725 | 0.729 | 0.584 |
| wide_resnet18 | 0.9521 | 0.9510 | 0.9409 | 0.6142 | 0.266 | 0.758 | 0.685 | 0.526 |
| **wide_efficientnet_v2_s** | **0.9710** | **0.9716** | **0.9654** | 0.6466 | **0.355** | **0.801** | 0.693 | **0.642** |

要点：
- **域内最佳变成 wide_efficientnet_v2_s**：WGMD test 0.9716（F1 0.9654），比之前最好的 0.9612 高约 1 个点。
- 扩数据对 MobileNetV2/ResNet18 的域内成绩小幅下降（0.9585→0.9541 / 0.9612→0.9510）。
- 天池 val 整体一致率没提升（0.6631 → 0.61–0.65），但结构变了：其他垃圾↑(0.14→0.36)、有害↑(0.53→0.64)、厨余↑(0.73→0.80)、可回收物↓(0.805→0.69–0.73)。
- 6 张圆柱干电池图（含 fimg_4064）：baseline 全判 metal → wide_efficientnet 4/6 判 battery（fimg_4064 → battery 1.00），wide_mobilenet 4/6（4064 → 0.82），wide_pretrained 3/6。
- 结论：扩数据 + 更强模型把域内提到 97.16% 并部分修好"圆柱电池"这一类，但跨数据集泛化没有整体改善。

## 4. 新增/修改文件（未 commit）

- 新增：`train/prepare_wide.py`、`train/run_wide_experiment.py`
- 修改：`train/model.py`（+efficientnet_v2_s 分支）
- 生成：`data/splits_wide/`、`data/extra/`、`models/wide_*.pt`、`results/wide_*`
- `models/best_model.pt` **未替换**（仍是原 MobileNetV2）
