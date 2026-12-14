"""Point-level foreground mIoU and mAcc for ScanNet20 and Matterport3D."""

from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import pickle

import numpy as np
try:
    from numpy._core.multiarray import _reconstruct as _rebuild_array
except ImportError:
    from numpy.core.multiarray import _reconstruct as _rebuild_array
import torch
from torch.nn.functional import normalize

from .layout import preset, scene_path, select_scenes, split_ids, stamp, view_index
from .views import average_views

# The two label sets share foreground IDs 2 through 18.
FOREGROUND = range(2, 19)


def _reconstruct(*args):
    return _rebuild_array(*args)


# NumPy 2 moved _reconstruct to numpy._core. Older point clouds use this name.
_reconstruct.__module__ = "numpy.core.multiarray"


def load_labels(path: Path, classes: int, ignore: int) -> torch.Tensor:
    """Read a point label tensor or the original (xyz, rgb, labels, ...) tuple."""
    allowed = [np.ndarray, np.dtype, _rebuild_array, _reconstruct]
    allowed.extend(type(np.dtype(t)) for t in (np.float32, np.float64, np.int32, np.int64, np.uint8))
    scope = getattr(torch.serialization, "safe_globals", None)
    try:
        with scope(allowed) if scope else nullcontext():
            obj = torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as exc:
        raise ValueError(
            f"{path}: cannot load labels. Use a tensor or PyTorch 2.4+ for NumPy point clouds."
        ) from exc
    if isinstance(obj, (tuple, list)) and len(obj) >= 3:
        labels = np.asarray(obj[2])
        if any(np.asarray(v).size != 3 * labels.size for v in obj[:2]):
            raise ValueError(f"{path}: point and label counts differ")
    elif isinstance(obj, (np.ndarray, torch.Tensor)):
        labels = np.asarray(obj)
    else:
        raise ValueError(f"{path}: expected a label tensor or (xyz, rgb, labels, ...) tuple")
    if labels.ndim == 2 and labels.shape[1] == 1:
        labels = labels[:, 0]
    # ScanNet20 uses 255 in OpenScene and -100 in PointGroup/PLA.
    if classes == 20 and ignore == -100:
        labels = np.where(labels == 255, np.int64(ignore), labels)
    if labels.ndim != 1 or not labels.size or not np.isin(labels, [*range(classes), ignore]).all():
        raise ValueError(f"{path}: expected one valid class ID or {ignore} per point")
    return torch.from_numpy(labels.astype(np.int64, copy=False))


def _load_text(path: Path, shape: tuple[int, int], device: str) -> torch.Tensor:
    text = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(text, torch.Tensor) or text.shape != shape or not text.is_floating_point():
        raise ValueError(f"{path}: expected a floating-point text embedding of shape {shape}")
    if not torch.isfinite(text).all() or (text.norm(dim=1) == 0).any():
        raise ValueError(f"{path}: invalid text embedding")
    # Normalize on CPU in float32, then re-normalize on the target device.
    text = normalize(text.float(), dim=1, eps=1e-6).to(device)
    return normalize(text, dim=1, eps=1e-6)


@contextmanager
def _classifier_precision(device: torch.device):
    """Enable TF32 float32 matmul precision on CUDA during classification."""
    if device.type != "cuda":
        yield
        return
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


def scene_counts(views, labels: torch.Tensor, text: torch.Tensor, chunk: int | None) -> torch.Tensor:
    """Count GT/prediction pairs, once per covered foreground point."""
    points, values = average_views(views, len(labels), text.shape[1])
    chunk = chunk or max(1, len(points))
    size = len(FOREGROUND)
    counts = torch.zeros(size * size, dtype=torch.long)
    for start in range(0, len(points), chunk):
        sl = slice(start, start + chunk)
        target = labels[points[sl]] - FOREGROUND.start
        valid = (target >= 0) & (target < size)
        if not valid.any():
            continue
        # Normalize view-averaged float32 features per point before classification.
        x = values[sl].numpy()
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)
        with _classifier_precision(text.device):
            logits = torch.from_numpy(x).to(text.device) @ text.T
        # Restrict argmax itself, as in PLA foreground inference.
        pred = logits[:, FOREGROUND.start:FOREGROUND.stop].argmax(dim=1).cpu()
        counts += torch.bincount(target[valid] * size + pred[valid], minlength=size * size)
    return counts.view(size, size)


def foreground_metrics(counts: torch.Tensor, names: list[str]) -> dict:
    """Macro-average both metrics over classes with GT support across all scenes."""
    target = counts.sum(dim=1)
    intersection = counts.diagonal()
    union = target + counts.sum(dim=0) - intersection
    per_class = []
    for i, cls in enumerate(FOREGROUND):
        gt, inter, total = int(target[i]), int(intersection[i]), int(union[i])
        per_class.append(dict(
            class_id=cls, class_name=names[cls], gt_count=gt,
            intersection=inter, union=total,
            iou=inter / total if gt else None, acc=inter / gt if gt else None,
        ))
    supported = [c for c in per_class if c["gt_count"]]
    if not supported:
        raise ValueError("No foreground points with valid features in the requested scenes")
    return dict(
        f_miou=sum(c["iou"] for c in supported) / len(supported),
        f_macc=sum(c["acc"] for c in supported) / len(supported),
        n_classes=len(supported), n_eval_points=int(target.sum()), per_class=per_class,
    )


@torch.inference_mode()
def evaluate(
    data_root: Path, output_root: Path, dataset: str, unit: str, *,
    split: str = "val", scenes: list[str] | None = None, device: str = "cpu",
    chunk_size: int | None = None, text_embed: Path | None = None,
) -> dict:
    """Evaluate exported features without loading training inputs or memory banks."""
    if split not in ("train", "val") or (chunk_size is not None and chunk_size <= 0):
        raise ValueError("Expected a train or val split and a positive chunk size")
    cfg = preset(dataset, unit)
    ids = list(select_scenes({split: split_ids(data_root / cfg[split], dataset)}, split, scenes))
    root = output_root / f"{dataset}_{cfg['teacher']}" / unit
    views = view_index(root / "features")
    names = cfg["classes"]
    path = text_embed or Path(__file__).parent / "text_embed" / cfg["text_embed"]
    text = _load_text(path, (len(names), cfg["channels"]), device)
    total = torch.zeros((len(FOREGROUND), len(FOREGROUND)), dtype=torch.long)
    missing = []
    for i, sid in enumerate(ids, 1):
        paths = views.get(sid, [])
        marker = root / "state" / f"{sid}.json"
        if marker.exists():
            outputs = json.loads(marker.read_text())["outputs"]
            if not outputs or outputs != [stamp(p) for p in paths]:
                raise ValueError(f"{sid}: incomplete or modified features. Run restore again.")
        if not paths:
            if split == "val" and sid in cfg["optional_val_views"]:
                missing.append(sid)
                continue
            raise FileNotFoundError(f"No restored views for {sid} in {root / 'features'}")
        gt = scene_path(data_root, cfg["labels"], split, sid)
        labels = load_labels(gt, len(names), cfg["ignore_label"])
        total += scene_counts(paths, labels, text, chunk_size)
        if i % 25 == 0:
            print(f"[{i}/{len(ids)}] Evaluated {sid}", flush=True)
    return dict(
        dataset=dataset, unit=unit, split=split, n_scenes=len(ids) - len(missing),
        scenes=ids, missing=missing, text_embed=path.name, **foreground_metrics(total, names),
    )
