# RASER3D: Retrieval-Augmented Semantic Restoration for Open-Vocabulary 3D Semantic Segmentation

Official PyTorch implementation (**AAAI 2027**).

English | [简体中文](README.zh-CN.md)

<p align="center">
  <img src="assets/teaser.png" alt="Qualitative comparison between raw lifted semantic features and features restored by RASER3D" width="76%">
</p>

Multi-view 2D-to-3D lifted semantic features (such as the LSeg and OpenSeg features used in [OpenScene](https://github.com/pengsongyou/openscene)) often suffer from view-dependent noise, occlusion artifacts, and boundary bleeding. **RASER3D** restores these lifted 3D semantic features in a **training-free** and **label-free** manner using frozen 3D structural representations from [Sonata](https://github.com/facebookresearch/sonata), writing drop-in `.pt` multi-view files for direct open-vocabulary inference or downstream 3D backbone distillation:

<p align="center">
  <img src="assets/pipeline.png" alt="Overview of the three-stage RASER3D framework" width="100%">
</p>

1. **Retrievable Memory Bank Construction (`build`)**: At either `point` or `superpoint` granularity, uniformly samples up to 128 base entries and 512 candidate entries per training scene by default—base entries form the Retrievable Memory Bank (RMB), while candidate entries are used for RMB resampling.
2. **StruCo-Guided Value Resampling (`resample`)**: Evaluates memory entry reliability via **Structural Concordance (StruCo)** (computed by default as the Pearson correlation between 2D semantic similarities and 3D structural similarities over up to 32,768 cross-scene semantic neighbors). For lower-scoring base entries, it selects the highest-scoring candidate among structurally nearest candidates according to `max(cosine, 0) * StruCo`, updating the semantic value and provenance when the candidate's StruCo exceeds that of the original entry while keeping 3D structural keys fixed.
3. **Cross-Scene Feature Restoration (`restore`)**: Retrieves up to `K_M = 16` cross-scene structural neighbors by default, fuses the normalized mean neighbor semantics with the normalized input feature, and writes the restored features back in the original multi-view `.pt` format.

## Datasets Covered in This Release

Foreground open-vocabulary 3D semantic segmentation results on the validation splits:

| Dataset | 2D Teacher | Method | `--unit` | Output Directory (under `--output-root`) | f-mIoU (%) | f-mAcc (%) |
|---|---|---|---|---|---:|---:|
| ScanNet20 (`val`, 312 scenes) | LSeg | OpenScene-2D *(raw)* | — | — | 58.0 | 71.7 |
| ScanNet20 (`val`, 312 scenes) | LSeg | **RASER3D** | `point` | `scannet_lseg/point/features/` | 65.3 | 78.8 |
| ScanNet20 (`val`, 312 scenes) | LSeg | **RASER3D-SP** | `superpoint` | `scannet_lseg/superpoint/features/` | **67.8** | **81.0** |
| Matterport3D (`val`, 220/234 regions) | OpenSeg | OpenScene-2D *(raw)* | — | — | 47.3 | 62.0 |
| Matterport3D (`val`, 220/234 regions) | OpenSeg | **RASER3D** | `point` | `matterport_openseg/point/features/` | 53.6 | 65.4 |
| Matterport3D (`val`, 220/234 regions) | OpenSeg | **RASER3D-SP** | `superpoint` | `matterport_openseg/superpoint/features/` | **54.0** | **65.9** |

**Evaluation protocol**:
- Both `point` and `superpoint` outputs are evaluated at the point level following OpenScene multi-view averaging and the [PLA](https://github.com/CVMI-Lab/PLA) foreground protocol over class IDs 2–18 (17 foreground classes; excludes `wall`, `floor`, `otherfurniture` on ScanNet20 and `wall`, `floor`, `other`, `ceiling` on Matterport3D). Background, ignored, and uncovered points are excluded from counts.
- On Matterport3D `val`, 14 regions lack multi-view files in the official OpenSeg release and are automatically reported and skipped when absent.
- Verified with Python 3.10, PyTorch 2.5.1, CUDA 12.1, and NumPy 1.26.4 (with TF32 enabled by default for CUDA classification). Reproduced results may vary from those reported in the paper across different hardware or CPU environments.

## Installation

Restoration and evaluation require **Python >= 3.10**, **PyTorch >= 2.1**, and **NumPy >= 1.23**. Reading raw NumPy tuple point clouds (`.pth`) during `evaluate` requires PyTorch >= 2.4 with `torch.serialization.safe_globals`.

Install from the repository root (or run directly via `python -m raser3d`):

```bash
python -m pip install -e .
```

Verify the installation with the offline synthetic CPU unit tests (no dataset downloads required):

```bash
python -m unittest discover -s tests -v
```

> **Note**: [Sonata](https://github.com/facebookresearch/sonata) and Open3D are only needed if you run `raser3d extract` to compute structural features from raw `.ply` meshes. If precomputed Sonata `.npy` arrays are already present, `build`, `resample`, `restore`, `evaluate`, and [scripts/reproduce.sh](scripts/reproduce.sh) run without either dependency.

## Data Preparation

Prepare only the datasets you plan to run. All input paths below are relative to `--data-root` and support symlinks.

### 1. OpenScene Lifted Features and 3D Labels

Run the [fused feature downloader](https://github.com/pengsongyou/openscene/blob/main/scripts/download_fused_features.sh) and [3D data downloader](https://github.com/pengsongyou/openscene/blob/main/scripts/download_dataset.sh) from the [OpenScene](https://github.com/pengsongyou/openscene) repository. Keep all numbered `.pt` files and their masks. Point labels in `scannet_3d/` and `matterport_3d/` are used **strictly** by `evaluate` and are never accessed during `build`, `resample`, or `restore`.

| Dataset | `bash scripts/download_fused_features.sh` | `bash scripts/download_dataset.sh` |
|---|---|---|
| ScanNet20 | `1` (LSeg) -> `scannet_multiview_lseg/` | `0` -> `scannet_3d/` |
| Matterport3D | `2` (OpenSeg) -> `matterport_multiview_openseg/` | `2` -> `matterport_3d/` |

### 2. Meshes and Superpoint Partitions

All inputs must share the original mesh vertex order. Skip `.ply` meshes if you already have precomputed Sonata `.npy` arrays. Segmentation JSON files (`segIndices`) are only required for `--unit superpoint`.

- **[ScanNet v2](https://github.com/ScanNet/ScanNet)**: `scans/{scene}/{scene}_vh_clean_2.ply` and `{scene}_vh_clean_2.0.010000.segs.json`.
- **[Matterport3D](https://github.com/niessner/Matterport)**: extracted `region_segmentations` archives containing `region{n}.ply` and `region{n}.vsegs.json`. Do not use `poisson_meshes`, whose vertex indexing differs from OpenScene point clouds.

Link the prepared directories into `./data` (replace the example paths with your local paths and omit unused datasets):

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

### 3. Expected Directory Layout and Formats

See the [ScanNet preset](raser3d/configs/scannet.json) and [Matterport3D preset](raser3d/configs/matterport.json) for full configuration details. Scene split lists (`raser3d/splits/`) and precomputed CLIP text embeddings (`raser3d/text_embed/`) are bundled in the package for offline use; split lists placed under `--data-root` take precedence if present.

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

ScanNet mesh and segmentation files under `scannet_3d/{split}/` are also supported and take precedence over `scannet_scans/`. Label loaders accept both `{scene}.pth` and `{scene}_vh_clean_2.pth`, either as a 1D class-ID tensor or as the original `(xyz, rgb, labels, ...)` tuple (ignoring `255` or `-100` on ScanNet20 and `255` on Matterport3D).

| Input / Field | Specification |
|---|---|
| Sonata `.npy` | Floating-point array of shape `[N, D3]` with one structural key per vertex (`[N, 1232]` float16 from `extract`). |
| `segIndices` | Integer superpoint ID per vertex in the segmentation JSON. |
| `feat` | Floating-point PyTorch tensor of shape `[R, D]` or `[R, D, 1]` (`D = 512` for LSeg, `D = 768` for OpenSeg). |
| `mask_full` | Length-`N` binary vector; compressed rows correspond to its true indices in ascending order, dense tensors have `R = N`. |
| `mask` | Optional length-`R` boolean vector or distinct integer row indices into `feat` (intersected with `mask_full` for dense tensors). |

### 4. Extracting Frozen Sonata Structural Features

Follow the [Sonata installation guide](https://github.com/facebookresearch/sonata#installation) (including Open3D for mesh I/O) and run extraction in that environment. If using a standalone checkout of Sonata, expose its root with `export PYTHONPATH="/path/to/sonata${PYTHONPATH:+:$PYTHONPATH}"`.

```bash
python -m raser3d extract --dataset scannet    --data-root ./data --device cuda:0
python -m raser3d extract --dataset matterport --data-root ./data --device cuda:0
```

- Loads official `facebook/sonata` weights by default. Pass `--checkpoint /path/to/sonata.pth` (or set `SONATA_CHECKPOINT` when using [scripts/reproduce.sh](scripts/reproduce.sh)) to use a local checkpoint.
- Extracts vertex coordinates, RGB, and normals (computing missing normals from the mesh), concatenates all encoder scales, maps features back to the original PLY vertex order via inverse sampling indices, and saves one float16 `[N, 1232]` array per scene/region shared by both `point` and `superpoint` modes.
- Resets RNG state per scene for reproducibility and skips already-completed `.npy` files on reruns. Use `--split val --scene scene0568_00` to test extraction on a single scene.

## Running Experiments

### Reproduce All Four Foreground Benchmarks

Run the end-to-end reproduction script from the repository root:

```bash
bash scripts/reproduce.sh ./data ./outputs cuda:0
```

This script extracts any missing Sonata features once per dataset, builds and resamples the memory bank for each granularity (`point` and `superpoint`), restores validation features, and saves foreground `f-mIoU` / `f-mAcc` summaries to `./outputs/metrics/{dataset}_{unit}.json`.

### Run a Single Setting Stage by Stage

To run a single dataset and granularity (e.g., ScanNet20 superpoint restoration), execute the four stages individually:

```bash
args=(--dataset scannet --unit superpoint --data-root ./data --output-root ./outputs)
python -m raser3d build    "${args[@]}"
python -m raser3d resample "${args[@]}" --device cuda:0
python -m raser3d restore  "${args[@]}" --device cuda:0 --split val
python -m raser3d evaluate "${args[@]}" --device cuda:0 --output-json ./outputs/scannet_superpoint.json
```

Useful CLI options:
- `--dataset {scannet,matterport}` and `--unit {point,superpoint}` select the preset and granularity.
- `--split {train,val,all}` controls which split `extract` or `restore` processes (`evaluate` defaults to `val` and also supports `train`).
- `--scene <ID>` (repeatable) restricts `extract`, `restore`, or `evaluate` to specific scene/region IDs.
- `--device {cuda:0,cpu,...}` defaults to CUDA when available; `--chunk-size` (default `256` in `resample`/`restore`; full scene in `evaluate`) caps query batch size to control memory usage.
- `--text-embed path.pth` in `evaluate` overrides the bundled CLIP text embeddings (`[20, 512]` for ScanNet20 ViT-B/32, `[21, 768]` for Matterport3D ViT-L/14@336px, using prompt `a {class} in a scene` except bare `otherfurniture` and `other`).

### Exporting Training Features for Downstream 3D Distillation

To generate restored multi-view training features for downstream 3D backbone distillation (e.g., OpenScene or RegionPLC MinkowskiNet training):

```bash
args=(--dataset scannet --unit superpoint --data-root ./data --output-root ./outputs)
python -m raser3d restore "${args[@]}" --device cuda:0 --split train
```

Point the downstream dataset loader to `{output_root}/{dataset}_{teacher}/{unit}/features/` (e.g., `outputs/scannet_lseg/superpoint/features/`). Only `features/` is needed downstream:
- Every exported `.pt` file retains the original filename, tensor shape, dtype, masks, inactive rows, and extra fields; active rows receive the restored features shared across views.
- Scenes with zero active rows contribute no bank entries and pass through unchanged.
- All stages use atomic file writes and verify input/bank provenance (`banks.pt`, `resampled.pt`, and per-scene completion records under `state/`). Interrupted runs resume cleanly by repeating the same command. Keep training inputs available during `build`, `resample`, and `restore`, use a fresh `--output-root` when inputs or parameters change, and run one writer per dataset/unit pair.

## License and Acknowledgements

This project is released under the [MIT License](LICENSE).

RASER3D builds upon [OpenScene](https://github.com/pengsongyou/openscene), [Sonata](https://github.com/facebookresearch/sonata), [PLA](https://github.com/CVMI-Lab/PLA), [ScanNet](https://github.com/ScanNet/ScanNet), and [Matterport3D](https://github.com/niessner/Matterport). Please respect the respective licenses and terms of use of these datasets and pretrained models.
