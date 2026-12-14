"""Resolve dataset presets, split lists and precomputed views."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re


def fingerprint(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def stamp(path: Path) -> list:
    info = path.stat()
    return [path.name, info.st_size, info.st_mtime_ns]


@dataclass(frozen=True)
class Files:
    scene: str
    views: tuple[Path, ...]
    keys: Path
    segments: Path | None

    def signature(self) -> list:
        paths = [*self.views, self.keys]
        if self.segments is not None:
            paths.append(self.segments)
        return [self.scene, [stamp(p) for p in paths]]


def preset(dataset: str, unit: str = "point") -> dict:
    if dataset not in ("scannet", "matterport") or unit not in ("point", "superpoint"):
        raise ValueError("Unsupported dataset or unit")
    return json.loads((Path(__file__).parent / "configs" / f"{dataset}.json").read_text())


def view_index(directory: Path) -> dict[str, list[Path]]:
    views: dict[str, list[Path]] = {}
    for path in sorted(directory.glob("*.pt")):
        scene, _, view = path.stem.rpartition("_")
        if view.isdigit():
            views.setdefault(scene, []).append(path)
    return views


def split_ids(path: Path, dataset: str) -> list[str]:
    if not path.exists():
        path = Path(__file__).parent / "splits" / path.name
    entries = [s.strip() for s in path.read_text().splitlines() if s.strip()]
    pattern = r"scene[0-9]+_[0-9]+" if dataset == "scannet" else r"[a-zA-Z0-9]+_region[0-9]+"
    if not entries or len(entries) != len(set(entries)):
        raise ValueError(f"Empty or duplicate scene list in {path}")
    for scene in entries:
        if not re.fullmatch(pattern, scene):
            raise ValueError(f"Invalid {dataset} ID {scene!r} in {path}")
    return entries


def scene_path(root: Path, pattern: str, split: str, scene: str) -> Path:
    house, _, region = scene.partition("_region")
    path = root / pattern.format(split=split, scene=scene, house=house, region=region)
    # OpenScene keeps the mesh suffix in ScanNet label filenames. Raw mesh
    # and segmentation files can also live under the original scans/ tree.
    if pattern.startswith("scannet_3d/") and not path.exists():
        if path.suffix == ".pth":
            return path.with_name(f"{scene}_vh_clean_2.pth")
        return root / "scannet_scans" / scene / path.name
    return path


def select_scenes(splits: dict[str, list[str]], split: str, scenes: list[str] | None):
    selected = {
        sid: part for part, ids in splits.items() if split in ("all", part) for sid in ids
    }
    if not scenes:
        return selected
    unknown = set(scenes) - selected.keys()
    if unknown:
        raise ValueError(f"Scenes outside requested split: {sorted(unknown)}")
    return {sid: selected[sid] for sid in scenes}


class Dataset:
    def __init__(self, root: Path, dataset: str, unit: str):
        self.root = root.resolve()
        self.unit = unit
        self.dataset = dataset
        self.config = preset(dataset, unit)
        self.name = f"{dataset}_{self.config['teacher']}"
        self.channels = self.config["channels"]
        self.view_dir = self.root / self.config["views"]
        self.splits = {s: split_ids(self.root / self.config[s], dataset) for s in ("train", "val")}
        # A scene rescan or another region of the same house must stay in the same split.
        train, val = [{s.rsplit("_", 1)[0] for s in ids} for ids in self.splits.values()]
        if train & val:
            raise ValueError(f"Training and validation groups overlap: {sorted(train & val)[:3]}")
        self.views = view_index(self.view_dir)

    def inputs(self, split: str, scene: str) -> Files | None:
        views = tuple(self.views.get(scene, ()))
        if not views:
            if split == "val" and scene in self.config["optional_val_views"]:
                return None
            raise FileNotFoundError(f"No views for {scene} in {self.view_dir}")
        keys = scene_path(self.root, self.config["keys"], split, scene)
        segments = None
        if self.unit == "superpoint":
            segments = scene_path(self.root, self.config["segments"], split, scene)
        return Files(scene, views, keys, segments)

    def training_inputs(self) -> list[Files]:
        files = []
        for scene in self.splits["train"]:
            entry = self.inputs("train", scene)
            if entry is None:
                raise FileNotFoundError(f"Missing training views for {scene}")
            files.append(entry)
        return files
