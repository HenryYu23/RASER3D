"""Fuse OpenScene views and preserve their original row layout during export."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn.functional import normalize

from .layout import Files


@dataclass
class Scene:
    keys: Tensor
    values: Tensor
    # Maps the original mesh vertices to compact rows. -1 denotes inactive points.
    row_for_point: Tensor
    counts: Tensor
    # Point keys stay memory mapped. Superpoint keys are already compact.
    key_indices: Tensor | None = None

    def key_rows(self, rows: Tensor | slice) -> Tensor:
        if self.key_indices is not None:
            rows = self.key_indices[rows]
        keys = self.keys[rows].float()
        if not torch.isfinite(keys).all():
            raise ValueError("Non-finite structural features")
        return keys


def read_view(path: Path, n_points: int, channels: int):
    """Return the source dict, (R,D) feature view, active rows and mesh indices."""
    raw = torch.load(path, map_location="cpu", weights_only=True)
    feat, full = raw["feat"], raw["mask_full"]
    if not isinstance(feat, Tensor) or not feat.is_floating_point():
        raise ValueError(f"{path}: expected a floating-point feature tensor")
    if feat.ndim == 3 and feat.shape[-1] == 1:
        feat = feat[..., 0]
    if feat.ndim != 2 or feat.shape[1] != channels:
        raise ValueError(f"{path}: expected feat [R,{channels}] or [R,{channels},1]")
    full = torch.as_tensor(full).flatten()
    if len(full) != n_points or not ((full == 0) | (full == 1)).all():
        raise ValueError(f"{path}: mask_full must cover {n_points} points")
    selected = full.nonzero().flatten()
    dense = len(feat) == n_points
    if not dense and len(feat) != len(selected):
        raise ValueError(f"{path}: feature rows do not match mask_full")

    if "mask" not in raw:
        rows = selected if dense else torch.arange(len(feat))
    else:
        mask = torch.as_tensor(raw["mask"]).flatten()
        if mask.dtype == torch.bool:
            if len(mask) != len(feat):
                raise ValueError(f"{path}: boolean mask length must match feature rows")
            rows = mask.nonzero().flatten()
        elif mask.dtype in (torch.int32, torch.int64):
            rows = mask.long()
            if (rows < 0).any() or (rows >= len(feat)).any() or len(rows.unique()) != len(rows):
                raise ValueError(f"{path}: invalid or duplicate feature indices")
        else:
            raise ValueError(f"{path}: mask must be boolean or an integer row list")
        if dense:
            rows = rows[full[rows].bool()]

    points = rows if dense else selected[rows]
    return raw, feat, rows, points


def average_views(views, n_points, channels):
    """Return unique active point IDs and their mean features before normalization."""
    # A single view already contains at most one feature per point. Preserve
    # the ascending point order used when reducing multiple views.
    if len(views) == 1:
        path = views[0]
        _, feat, rows, points = read_view(path, n_points, channels)
        points, order = points.sort()
        values = feat[rows[order]].float()
        if not torch.isfinite(values).all():
            raise ValueError(f"{path}: non-finite values in active rows")
        return points, values
    sums = torch.zeros((n_points, channels), dtype=torch.float32)
    counts = torch.zeros(n_points, dtype=torch.long)
    for path in views:
        raw, feat, rows, points = read_view(path, n_points, channels)
        active = feat[rows].float()
        if not torch.isfinite(active).all():
            raise ValueError(f"{path}: non-finite values in active rows")
        sums.index_add_(0, points, active)
        counts[points] += 1
        del raw, feat, active
    points = counts.nonzero().flatten()
    values = sums[points] / counts[points, None]
    return points, values


def _group_mean(features, groups, size):
    # Accumulate in float64 chunks without allocating a full-scene float64 copy.
    sums = torch.zeros(size, features.shape[1], dtype=torch.float64)
    for start in range(0, len(groups), 8192):
        part = slice(start, start + 8192)
        sums.index_add_(0, groups[part], features[part].double())
    counts = torch.bincount(groups, minlength=size)
    return sums / counts[:, None].clamp_min(1), counts


def load_scene(files: Files, channels: int) -> Scene:
    keys = torch.from_numpy(np.load(files.keys, mmap_mode="c", allow_pickle=False))
    if keys.ndim != 2 or min(keys.shape) <= 0 or not keys.is_floating_point():
        raise ValueError(f"{files.keys}: expected floating-point Sonata keys [N,D]")
    points, values = average_views(files.views, len(keys), channels)
    values = normalize(values, dim=1, eps=1e-6)
    mapping = torch.full((len(keys),), -1, dtype=torch.long)
    if files.segments is None:
        mapping[points] = torch.arange(len(points))
        return Scene(keys, values, mapping, torch.ones_like(points), points)

    segments = torch.as_tensor(json.loads(files.segments.read_text())["segIndices"])
    if segments.shape != (len(keys),) or segments.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{files.segments}: expected one integer superpoint ID per vertex")
    unique, groups = segments.unique(sorted=True, return_inverse=True)
    # Geometry covers the entire superpoint. Only valid features contribute to semantics.
    structural, _ = _group_mean(keys, groups, len(unique))
    semantic, counts = _group_mean(values, groups[points], len(unique))
    valid = counts > 0
    mapping[points] = valid.long().cumsum(0)[groups[points]] - 1
    pooled = normalize(semantic[valid], dim=1, eps=1e-6)
    return Scene(structural[valid].float(), pooled.float(), mapping, counts[valid])


def repaired_view(path: Path, mapping: Tensor, restored: Tensor) -> dict:
    """Broadcast only to valid rows. All other fields and inactive rows survive."""
    raw, _, rows, points = read_view(path, len(mapping), restored.shape[1])
    units = mapping[points]
    if (units < 0).any():
        raise ValueError(f"{path}: active rows changed during restoration")
    # Clone also protects any metadata that aliases the original tensor storage.
    raw["feat"] = raw["feat"].clone()
    target = raw["feat"]
    if target.ndim == 3:
        target = target[..., 0]
    target[rows] = restored[units].to(target.dtype)
    return raw
