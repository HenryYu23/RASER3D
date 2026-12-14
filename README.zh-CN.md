# RASER3D: Retrieval-Augmented Semantic Restoration for Open-Vocabulary 3D Semantic Segmentation

官方 PyTorch 实现（**AAAI 2027**）。

[English](README.md) | 简体中文

<p align="center">
  <img src="assets/teaser.png" alt="原始多视图投影语义特征与 RASER3D 修复后的效果对比" width="76%">
</p>

由多视图 2D 视觉语言模型投影融合得到的 3D 语义特征（如 [OpenScene](https://github.com/pengsongyou/openscene) 中使用的 LSeg 与 OpenSeg 特征）常存在视角相关噪声、遮挡伪影与边界渗色。**RASER3D** 借助冻结的 [Sonata](https://github.com/facebookresearch/sonata) 3D 结构表征，以**免训练（training-free）、无标签（label-free）**的方式对多视图语义特征进行检索增强修复，并输出格式完全兼容的 `.pt` 文件，可直接用于开放词汇前景评测或下游 3D 骨干网络蒸馏：

<p align="center">
  <img src="assets/pipeline.png" alt="RASER3D 三阶段方法框架总览" width="100%">
</p>

1. **可检索记忆库构建（**`build`**）**：在点级（`point`）或超点级（`superpoint`）粒度下，本方法默认从每个训练场景均匀采样最多 128 个基础条目与 512 个候选条目，基础条目用于构建 Retrievable Memory Bank (RMB)，候选条目用于 RMB 的重采样。
2. **StruCo 引导的语义值重采样（**`resample`**）**：基于跨空间关系一致性 **Structural Concordance（StruCo）**（默认在最多 32,768 个跨场景语义近邻上计算 2D 语义相似度与 3D 结构相似度的 Pearson 相关系数）评估记忆条目可靠性。针对分数较低的基础条目，在结构最相近的候选中按 `max(cosine, 0) * StruCo` 选出最高分候选，并在候选的 StruCo 高于原条目时更新语义值与来源，3D 结构键保持不变。
3. **跨场景特征修复（**`restore`**）**：默认检索最多 `K_M = 16` 个跨场景结构近邻，将归一化后的近邻语义均值与归一化输入特征融合，写回原多视图 `.pt` 格式。

## 本发布覆盖的数据集

验证集上的前景开放词汇 3D 语义分割结果：

| 数据集 | 2D 教师模型 | 方法 | `--unit` | 输出目录（相对于 `--output-root`） | f-mIoU (%) | f-mAcc (%) |
|---|---|---|---|---|---:|---:|
| ScanNet20（`val`，312 场景） | LSeg | OpenScene-2D（原始特征） | — | — | 58.0 | 71.7 |
| ScanNet20（`val`，312 场景） | LSeg | **RASER3D** | `point` | `scannet_lseg/point/features/` | 65.3 | 78.8 |
| ScanNet20（`val`，312 场景） | LSeg | **RASER3D-SP** | `superpoint` | `scannet_lseg/superpoint/features/` | **67.8** | **81.0** |
| Matterport3D（`val`，220/234 区域） | OpenSeg | OpenScene-2D（原始特征） | — | — | 47.3 | 62.0 |
| Matterport3D（`val`，220/234 区域） | OpenSeg | **RASER3D** | `point` | `matterport_openseg/point/features/` | 53.6 | 65.4 |
| Matterport3D（`val`，220/234 区域） | OpenSeg | **RASER3D-SP** | `superpoint` | `matterport_openseg/superpoint/features/` | **54.0** | **65.9** |

**评测协议说明**：

- 点级与超点级结果均在原始点云上评测，沿用 OpenScene 多视图逐点平均归一化与 [PLA](https://github.com/CVMI-Lab/PLA) 前景协议，仅在类别编号 2–18 的 17 个前景类内竞争预测（ScanNet20 排除 `wall`、`floor`、`otherfurniture`；Matterport3D 排除 `wall`、`floor`、`other`、`ceiling`），统计时跳过背景、忽略标签和无有效特征的点。
- Matterport3D 验证集中有 14 个区域在官方 OpenSeg 发布数据中缺少视图文件，缺失时程序会自动报告并跳过。
- 以上数值在 Python 3.10、PyTorch 2.5.1、CUDA 12.1 与 NumPy 1.26.4 环境下验证（CUDA 分类默认启用 TF32）。不同硬件或 CPU 环境下，复现结果可能与论文中存在差异。

## 环境安装

特征修复与评测需要 **Python >= 3.10**、**PyTorch >= 2.1** 与 **NumPy >= 1.23**。若在 `evaluate` 中读取含 NumPy 数组的原始点云元组 `.pth` 文件，需要 PyTorch >= 2.4（支持 `torch.serialization.safe_globals`）。

在仓库根目录安装（也可直接通过 `python -m raser3d` 运行）：

```bash
python -m pip install -e .
```

运行内置的 CPU 合成数据单元测试以验证安装（无需下载数据集）：

```bash
python -m unittest discover -s tests -v
```

> **提示**：仅当需要使用 `raser3d extract` 从原始 `.ply` 网格提取结构特征时，才需要安装 [Sonata](https://github.com/facebookresearch/sonata) 与 Open3D。如果已有预计算好的 Sonata `.npy` 特征，可直接运行 `build`、`resample`、`restore`、`evaluate` 及 [scripts/reproduce.sh](scripts/reproduce.sh)，无需安装上述依赖。

## 数据准备

只需准备计划运行的数据集即可。以下路径均相对于 `--data-root`，支持软链接。

### 1. OpenScene 融合语义特征与点级标签

在 [OpenScene](https://github.com/pengsongyou/openscene) 仓库中运行[融合特征下载脚本](https://github.com/pengsongyou/openscene/blob/main/scripts/download_fused_features.sh)和[三维数据下载脚本](https://github.com/pengsongyou/openscene/blob/main/scripts/download_dataset.sh)，保留所有编号 `.pt` 文件与掩码。`scannet_3d/` 与 `matterport_3d/` 中的点级语义标签**仅**用于 `evaluate` 评测，建库、重采样与修复过程完全不读取任何标签。

| 数据集 | `bash scripts/download_fused_features.sh` | `bash scripts/download_dataset.sh` |
|---|---|---|
| ScanNet20 | `1`（LSeg）-> `scannet_multiview_lseg/` | `0` -> `scannet_3d/` |
| Matterport3D | `2`（OpenSeg）-> `matterport_multiview_openseg/` | `2` -> `matterport_3d/` |

### 2. 原始网格与超点划分

各输入文件必须保持与原始网格一致的顶点顺序。已有 Sonata `.npy` 特征时可跳过 `.ply` 网格文件；包含 `segIndices` 的超点 JSON 文件仅在 `--unit superpoint` 时需要。

- **[ScanNet v2](https://github.com/ScanNet/ScanNet)**：`scans/{scene}/{scene}_vh_clean_2.ply` 与同目录下的 `{scene}_vh_clean_2.0.010000.segs.json`。
- **[Matterport3D](https://github.com/niessner/Matterport)**：解压后的 `region_segmentations` 目录下的 `region{n}.ply` 与 `region{n}.vsegs.json`。请勿使用 `poisson_meshes`，其顶点顺序与 OpenScene 点云不一致。

在仓库根目录创建 `./data` 并建立软链接（将示例路径替换为本机路径，按需保留所用数据集）：

```bash
mkdir -p data
openscene=/path/to/openscene
ln -s "$openscene/data/scannet_multiview_lseg" data/
ln -s "$openscene/data/scannet_3d" data/
ln -s "$openscene/data/matterport_multiview_openseg" data/
ln -s "$openscene/data/matterport_3d" data/
ln -s /path/to/ScanNet/scans data/scannet_scans
ln -s /path/to/Matterport3D data/matterport_region_segmentations
```

### 3. 目录结构与字段格式

完整预设路径见 [ScanNet 配置](raser3d/configs/scannet.json) 与 [Matterport3D 配置](raser3d/configs/matterport.json)。安装包已内置场景划分名单（`raser3d/splits/`）与预计算 CLIP 文本向量（`raser3d/text_embed/`），支持离线运行；若 `--data-root` 下存在同名划分名单则会优先使用。

```text
data/
  scannet_multiview_lseg/{scene}_{view}.pt
  scannet_3d/{train,val}/{scene}.pth
  scannet_scans/{scene}/{scene}_vh_clean_2.ply
  scannet_scans/{scene}/{scene}_vh_clean_2.0.010000.segs.json
  scannet_sonata/{scene}/{scene}_sonata_backbone.npy

  matterport_multiview_openseg/{house}_region{n}_{view}.pt
  matterport_3d/{train,val}/{house}_region{n}.pth
  matterport_region_segmentations/v1/scans/{house}/region_segmentations/region{n}.ply
  matterport_region_segmentations/v1/scans/{house}/region_segmentations/region{n}.vsegs.json
  matterport_sonata/{train,val}/{house}_region{n}_sonata_backbone.npy
```

ScanNet 网格与超点文件如已位于 `scannet_3d/{split}/` 下也会自动识别并优先使用。标签加载器同时支持 `{scene}.pth` 与 `{scene}_vh_clean_2.pth`，支持一维类别编号张量或原始 `(xyz, rgb, labels, ...)` 元组（ScanNet20 自动忽略 `255` 与 `-100`，Matterport3D 忽略 `255`）。

| 输入 / 字段 | 说明 |
|---|---|
| Sonata `.npy` | 形状为 `[N, D3]` 的浮点数组，每行对应一个原始顶点的结构键（`extract` 输出 `[N, 1232]` float16）。 |
| `segIndices` | 超点 JSON 中与顶点一一对应的整数超点编号列表。 |
| `feat` | 形状为 `[R, D]` 或 `[R, D, 1]` 的 PyTorch 浮点张量（LSeg 为 512 维，OpenSeg 为 768 维）。 |
| `mask_full` | 长度为 `N` 的二值向量；压缩张量的行按其真值下标升序排列，稠密张量满足 `R = N`。 |
| `mask` | 可选，长度为 `R` 的布尔向量或无重复整数行索引（稠密张量下会与 `mask_full` 取交集）。 |

### 4. 提取冻结 Sonata 结构特征

请参照 [Sonata 安装说明](https://github.com/facebookresearch/sonata#installation)（含用于网格读写的 Open3D）配置提取环境。若直接从源码使用 Sonata，可通过 `export PYTHONPATH="/path/to/sonata${PYTHONPATH:+:$PYTHONPATH}"` 指定路径。

```bash
python -m raser3d extract --dataset scannet    --data-root ./data --device cuda:0
python -m raser3d extract --dataset matterport --data-root ./data --device cuda:0
```

- 默认加载 `facebook/sonata` 官方权重；使用本地权重时可传 `--checkpoint /path/to/sonata.pth`（运行 [scripts/reproduce.sh](scripts/reproduce.sh) 时可设置环境变量 `SONATA_CHECKPOINT`）。
- 提取器读取顶点坐标、RGB 与法向量（缺少法向量时由网格自动计算），拼接各编码尺度特征并通过逆采样索引还原至原始顶点顺序，按场景保存 float16 的 `[N, 1232]` 数组，点级与超点级共享同一份特征。
- 每个场景提取前重置随机状态以保证可复现，重跑时自动跳过已完成的 `.npy` 文件。可使用 `--split val --scene scene0568_00` 对单个场景试跑。

## 运行与使用

### 一键复现四组前景实验

在仓库根目录执行：

```bash
bash scripts/reproduce.sh ./data ./outputs cuda:0
```

脚本会为每个数据集提取缺失的 Sonata 特征，依次完成点级与超点级的建库、重采样、验证集修复与前景评测，并将四组 `f-mIoU` / `f-mAcc` 结果写入 `./outputs/metrics/{dataset}_{unit}.json`。

### 分阶段运行单个配置

以 ScanNet20 超点级修复为例，切换数据集或粒度只需修改第一行参数：

```bash
args=(--dataset scannet --unit superpoint --data-root ./data --output-root ./outputs)
python -m raser3d build    "${args[@]}"
python -m raser3d resample "${args[@]}" --device cuda:0
python -m raser3d restore  "${args[@]}" --device cuda:0 --split val
python -m raser3d evaluate "${args[@]}" --device cuda:0 --output-json ./outputs/scannet_superpoint.json
```

常用命令行参数：

- `--dataset {scannet,matterport}` 与 `--unit {point,superpoint}`：选择数据集预设与修复粒度。
- `--split {train,val,all}`：指定 `extract` 或 `restore` 处理的划分（`evaluate` 默认为 `val`，也支持 `train`）。
- `--scene <ID>`（可重复传入）：仅处理指定的场景或区域。
- `--device {cuda:0,cpu,...}`：默认优先使用 CUDA；`--chunk-size`（`resample`/`restore` 默认 `256`，`evaluate` 默认整场景）可用于控制显存占用。
- `--text-embed path.pth`：在 `evaluate` 中替换内置 CLIP 文本嵌入（ScanNet20 为 ViT-B/32 `[20, 512]`，Matterport3D 为 ViT-L/14@336px `[21, 768]`，除 `otherfurniture` 与 `other` 使用原类名外提示词为 `a {class} in a scene`）。

### 导出训练集特征用于下游 3D 骨干网络蒸馏

如需生成修复后的训练集多视图特征供下游 3D 网络蒸馏训练（如 OpenScene 或 RegionPLC 的 MinkowskiNet 训练）：

```bash
args=(--dataset scannet --unit superpoint --data-root ./data --output-root ./outputs)
python -m raser3d restore "${args[@]}" --device cuda:0 --split train
```

下游数据加载器直接指向 `{output_root}/{dataset}_{teacher}/{unit}/features/`（如 `outputs/scannet_lseg/superpoint/features/`）即可：

- 导出的每个 `.pt` 文件与原多视图文件保持一致的文件名、形状、数据类型、掩码、无效行及元数据，有效行写入修复后的点级语义特征。
- 不含有效点的场景不参与建库，修复时原样保留。
- 全流程采用原子写入与来源指纹校验（`banks.pt`、`resampled.pt` 及 `state/` 下的场景状态记录），中断后重复同一命令即可安全断点续跑。运行 `build`、`resample`、`restore` 期间请保持训练输入不变；更换输入或配置时请使用新的 `--output-root`，同一组合同时仅启动一个写入进程。

## 许可证与致谢

本项目基于 [MIT License](LICENSE) 开源。

RASER3D 的实现参考或使用了 [OpenScene](https://github.com/pengsongyou/openscene)、[Sonata](https://github.com/facebookresearch/sonata)、[PLA](https://github.com/CVMI-Lab/PLA)、[ScanNet](https://github.com/ScanNet/ScanNet) 与 [Matterport3D](https://github.com/niessner/Matterport)。使用本仓库时请同时遵守上述数据集与预训练模型的许可协议。
