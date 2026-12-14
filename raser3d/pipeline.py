"""Stage boundaries, training provenance and resumable scene export."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile
from uuid import uuid4

import torch

from .layout import Dataset, Files, fingerprint, select_scenes, stamp
from .memory import BASE_SIZE, CANDIDATE_SIZE, MIN_SP_POINTS, REFERENCE_K, TOP_M, build_banks, resample
from .restore import BETA, K_M, Restorer
from .views import load_scene, repaired_view


@contextmanager
def atomic_file(path: Path):
    """Publish a complete file on the same filesystem, including after a retry."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".partial-", delete=False) as tmp:
        try:
            yield tmp
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def _save(data, path: Path):
    with atomic_file(path) as stream:
        if path.suffix == ".json":
            stream.write(json.dumps(data, indent=2).encode())
        else:
            torch.save(data, stream)


def _export(
    files: Files, output: Path, run_id: str, restorer: Restorer, code: int | None, channels: int
) -> bool:
    targets = [output / "features" / path.name for path in files.views]
    marker = output / "state" / f"{files.scene}.json"
    signature = fingerprint([run_id, files.signature(), K_M, BETA])
    if marker.exists():
        state = json.loads(marker.read_text())
        if state["signature"] != signature:
            raise ValueError(f"{files.scene}: different source or bank. Use a new output root.")
        if all(p.is_file() for p in targets) and state["outputs"] == [stamp(p) for p in targets]:
            return False
    elif any(p.exists() for p in targets):
        raise FileExistsError(f"{files.scene}: refusing to replace unmanaged features")

    scene = load_scene(files, channels)
    restored = restorer(scene, code)
    # A pending marker owns incomplete views but cannot be mistaken for success.
    _save({"signature": signature, "outputs": []}, marker)
    for src, dst in zip(files.views, targets):
        _save(repaired_view(src, scene.row_for_point, restored), dst)
    _save({"signature": signature, "outputs": [stamp(p) for p in targets]}, marker)
    return True


class Pipeline:
    def __init__(self, dataset: Dataset, output_root: Path):
        self.data = dataset
        self.output = output_root.resolve() / dataset.name / dataset.unit
        self.banks = self.output / "banks.pt"
        self.refined = self.output / "resampled.pt"
        self.inputs = dataset.training_inputs()
        self.train_codes = {f.scene: i for i, f in enumerate(self.inputs)}
        self.meta = {
            "format": 1,
            "dataset": dataset.name,
            "unit": dataset.unit,
            "train": list(self.train_codes),
            "sources": fingerprint([f.signature() for f in self.inputs]),
            "budgets": [BASE_SIZE, CANDIDATE_SIZE],
            "min_points": MIN_SP_POINTS if dataset.unit == "superpoint" else 1,
        }
        self.refined_meta = {**self.meta, "resample": [REFERENCE_K, TOP_M]}
        for folder in (self.output, self.output / "features", self.output / "state"):
            if folder.is_symlink() or folder.resolve().is_relative_to(dataset.view_dir.resolve()):
                raise ValueError(
                    "Output folders must be separate from the original feature directory"
                )

    def _load(self, path: Path, stage: str):
        if not path.is_file():
            raise FileNotFoundError(f"Run '{stage}' first. Missing {path}")
        record = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        expected = self.meta if stage == "build" else self.refined_meta
        if record.get("meta") != expected or record.get("stage") != stage:
            raise ValueError(
                f"{path}: incompatible training inputs or preset. Use a new output root."
            )
        for key in ["base", "candidates"] if stage == "build" else ["bank"]:
            bank = record[key]
            n = len(bank["keys"])
            if not n or bank["keys"].ndim != 2 or bank["values"].shape != (n, self.data.channels):
                raise ValueError(f"{path}: inconsistent feature dimensions")
            for field in ["scene"] if stage == "build" else ["scene", "origin"]:
                ids = bank[field]
                if (
                    ids.dtype != torch.long
                    or ids.shape != (n,)
                    or ids.min() < 0
                    or ids.max() >= len(self.inputs)
                    or (field == "scene" and (ids[1:] < ids[:-1]).any())
                ):
                    raise ValueError(f"{path}: invalid training scene indices")
        return record

    def build(self):
        if self.banks.exists():
            self._load(self.banks, "build")
            print(f"Reusing {self.banks}")
            return
        if self.refined.exists():
            raise FileExistsError("Existing resampled bank. Use a new output root to rebuild.")
        base, candidates = build_banks(self.inputs, self.data.unit, self.data.channels)
        record = dict(
            stage="build", meta=self.meta, id=uuid4().hex, base=base, candidates=candidates
        )
        _save(record, self.banks)
        print(
            f"Saved {len(base['scene'])} base and {len(candidates['scene'])} candidate rows to {self.banks}"
        )

    def resample(self, device: str, chunk: int):
        record = self._load(self.banks, "build")
        if self.refined.exists():
            existing = self._load(self.refined, "resample")
            if existing.get("parent") != record["id"]:
                raise ValueError("Different base bank. Use a new output root.")
            print(f"Reusing {self.refined}")
            return
        bank = resample(record["base"], record["candidates"], self.data.unit, device, chunk)
        _save(
            dict(
                stage="resample", meta=self.refined_meta, parent=record["id"], id=uuid4().hex,
                bank=bank,
            ),
            self.refined,
        )
        print(f"Saved resampled RMB to {self.refined}")

    def restore(self, device: str, chunk: int, split: str, scenes: list[str] | None = None):
        record = self._load(self.refined, "resample")
        queries = select_scenes(self.data.splits, split, scenes)

        restore = Restorer(record["bank"], device, chunk)
        written = reused = missing = 0
        for i, (sid, part) in enumerate(queries.items(), 1):
            files = self.data.inputs(part, sid)
            if files is None:
                print(f"Known missing validation views: {sid}", flush=True)
                missing += 1
                continue
            changed = _export(
                files,
                self.output,
                record["id"],
                restore,
                self.train_codes.get(sid),
                self.data.channels,
            )
            if changed:
                written += 1
                print(f"[{i}/{len(queries)}] {sid}: saved {len(files.views)} views", flush=True)
            else:
                reused += 1
        print(
            f"Scenes written={written} reused={reused} missing={missing} -> {self.output / 'features'}"
        )
