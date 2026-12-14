"""Extract vertex features with the frozen backbone from github.com/facebookresearch/sonata."""

from pathlib import Path

import numpy as np
import torch

from .layout import preset, scene_path, select_scenes, split_ids, view_index
from .pipeline import atomic_file


def _mesh(path: Path, o3d) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Missing input mesh: {path}")
    mesh = o3d.io.read_triangle_mesh(str(path))
    if mesh.is_empty() or not mesh.has_vertex_colors():
        raise ValueError(f"{path}: expected a mesh with vertex colors")
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()
    return dict(
        coord=np.asarray(mesh.vertices, dtype=np.float32),
        color=np.asarray(mesh.vertex_colors, dtype=np.float32) * 255.0,
        normal=np.asarray(mesh.vertex_normals, dtype=np.float32),
    )


@torch.no_grad()
def _encode(vertices, model, transform, device):
    n = len(vertices["coord"])
    sample = transform(vertices)
    point = model({
        k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in sample.items()
    })
    # Concatenate every encoder scale, then undo grid sampling in original PLY order.
    while "pooling_parent" in point:
        parent = point.pop("pooling_parent")
        child = point["feat"][point.pop("pooling_inverse")]
        parent["feat"] = torch.cat((parent["feat"], child), dim=1)
        point = parent
    features = point["feat"].cpu().numpy().astype(np.float16, copy=False)
    features = features[point["inverse"].cpu().numpy()]
    if features.shape != (n, 1232):
        raise ValueError(f"Expected Sonata vertex features [{n}, 1232], got {features.shape}")
    return features


def extract(
    data_root: Path, dataset: str, *, split: str = "all", scenes: list[str] | None = None,
    device: str = "cuda:0", checkpoint: Path | None = None,
):
    cfg = preset(dataset)
    parts = ("train", "val") if split == "all" else (split,)
    splits = {part: split_ids(data_root / cfg[part], dataset) for part in parts}
    selected = select_scenes(splits, split, scenes)
    views = view_index(data_root / cfg["views"]) if cfg["optional_val_views"] else {}
    jobs = []
    for sid, part in selected.items():
        if not scenes and part == "val" and sid in cfg["optional_val_views"] and sid not in views:
            continue
        output = scene_path(data_root, cfg["keys"], part, sid)
        if not output.is_file():
            jobs.append((scene_path(data_root, cfg["mesh"], part, sid), output))
    if not jobs:
        print(f"{dataset}: no new Sonata features to extract")
        return

    # These dependencies live in the upstream Sonata environment only.
    try:
        import open3d as o3d
        import sonata
    except ImportError as exc:
        raise ImportError(
            "Run extract in the Sonata environment with Open3D installed. "
            "See https://github.com/facebookresearch/sonata"
        ) from exc

    if checkpoint is not None and not checkpoint.is_file():
        raise FileNotFoundError(f"Missing Sonata checkpoint: {checkpoint}")
    config = None
    if sonata.model.flash_attn is None:
        config = dict(enable_flash=False, enc_patch_size=[1024] * 5)
    sonata.utils.set_seed(24525867)
    model = sonata.load(str(checkpoint or "sonata"), custom_config=config).to(device).eval()
    transform = sonata.transform.default()
    # Keep the same starting point as a fresh single-scene run. Sonata samples
    # voxels with NumPy and shuffles serialization order with the CPU torch RNG.
    grid_state, order_state = np.random.get_state(), torch.get_rng_state()
    for i, (path, output) in enumerate(jobs, 1):
        np.random.set_state(grid_state)
        torch.set_rng_state(order_state)
        features = _encode(_mesh(path, o3d), model, transform, device)
        with atomic_file(output) as stream:
            np.save(stream, features, allow_pickle=False)
        print(f"[{i}/{len(jobs)}] {output} {features.shape}", flush=True)
        del features
