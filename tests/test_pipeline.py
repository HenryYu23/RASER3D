"""Synthetic end-to-end checks. Run with python -m unittest discover -s tests."""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.functional import normalize

from raser3d.cli import main
from raser3d.layout import Dataset
from raser3d.memory import _donors, resample, struco
from raser3d.pipeline import Pipeline, atomic_file
from raser3d.restore import Restorer
from raser3d.views import Scene, load_scene, read_view, repaired_view


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def fixture(root, ds):
    """Four training scenes and one held-out scene without any semantic labels."""
    scan = ds == "scannet"
    ids = [f"scene{i:04d}_00" if scan else f"House{i}_region0" for i in range(5)]
    views = root / ("scannet_multiview_lseg" if scan else "matterport_multiview_openseg")
    views.mkdir()
    write(
        root / ("scannet_3d/scannetv2_train.txt" if scan else "matterport_train_full.txt"),
        "\n".join(ids[:-1]),
    )
    write(root / ("scannet_3d/scannetv2_val.txt" if scan else "matterport_val.txt"), ids[-1])
    rng = torch.Generator().manual_seed(1234)
    for i, sid in enumerate(ids):
        part = "val" if sid == ids[-1] else "train"
        suffix = f"{sid}_sonata_backbone.npy"
        if scan:
            keys = root / "scannet_sonata" / sid / suffix
            sp = root / "scannet_3d" / part / f"{sid}_vh_clean_2.0.010000.segs.json"
        else:
            keys = root / "matterport_sonata" / part / suffix
            sp = (
                root
                / f"matterport_region_segmentations/v1/scans/House{i}/region_segmentations/region0.vsegs.json"
            )
        keys.parent.mkdir(parents=True, exist_ok=True)
        np.save(keys, torch.randn(16, 8, generator=rng).numpy())
        write(sp, json.dumps({"segIndices": [5] * 8 + [42] * 8}))
        for view in range(2):
            full = torch.ones(16, dtype=torch.bool)
            full[[view, view + 8]] = False
            raw = {"mask_full": full, "metadata": {"view": view, "id": sid}}
            if scan:
                raw["feat"] = torch.randn(14, 512, 1, generator=rng).half()
                raw["mask"] = torch.arange(1, 14, dtype=torch.long)
            else:
                raw["feat"] = torch.randn(14, 768, generator=rng).half()
            torch.save(raw, views / f"{sid}_{view}.pt")
    return ids


class PipelineTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dest = self.root / "output"

    def pipeline(self, unit="point"):
        fixture(self.root, "scannet")
        return Pipeline(Dataset(self.root, "scannet", unit), self.dest)

    def test_four_presets_and_resume(self):
        for ds in ("scannet", "matterport"):
            ids = fixture(self.root, ds)
            for unit in ("point", "superpoint"):
                with self.subTest(dataset=ds, unit=unit), contextlib.redirect_stdout(io.StringIO()):
                    data = Dataset(self.root, ds, unit)
                    src = data.inputs("val", ids[-1])
                    original = [hashlib.sha256(p.read_bytes()).digest() for p in src.views]
                    args = [
                        "--dataset",
                        ds,
                        "--unit",
                        unit,
                        "--data-root",
                        str(self.root),
                        "--output-root",
                        str(self.dest),
                    ]
                    main(["build", *args])
                    args += ["--device", "cpu", "--chunk-size", "3"]
                    main(["resample", *args])
                    out = self.dest / data.name / unit
                    record = load(out / "banks.pt")
                    self.assertEqual(record["meta"]["train"], ids[:-1])
                    self.assertLess(record["base"]["scene"].max(), len(ids) - 1)
                    refined = load(out / "resampled.pt")
                    self.assertEqual(refined["meta"]["resample"], [32768, 8])
                    bank = refined["bank"]
                    self.assertTrue(torch.equal(bank["keys"], record["base"]["keys"]))
                    if unit == "point":
                        self.assertTrue(torch.equal(bank["scene"], bank["origin"]))
                    main(["restore", *args, "--split", "val"])
                    exported = out / "features"
                    self.assertEqual(len(list(exported.glob("*.pt"))), 2)
                    # Only the optional evaluation step sees the point labels.
                    gt = self.root / data.config["labels"].format(split="val", scene=ids[-1])
                    gt.parent.mkdir(exist_ok=True, parents=True)
                    torch.save(torch.full((16,), 2), gt)
                    report_path = out / "val.json"
                    main(["evaluate", *args, "--output-json", str(report_path)])
                    report = json.loads(report_path.read_text())
                    self.assertEqual(report["n_eval_points"], 14 if ds == "scannet" else 16)
                    self.assertEqual(report["n_classes"], 1)
                    self.assertEqual(report["f_miou"], report["f_macc"])
                    times = {p: p.stat().st_mtime_ns for p in exported.glob("*.pt")}
                    main(["restore", *args])
                    self.assertEqual(len(list(exported.glob("*.pt"))), 10)
                    self.assertEqual(times, {p: p.stat().st_mtime_ns for p in times})
                    self.assertEqual(
                        original, [hashlib.sha256(p.read_bytes()).digest() for p in src.views]
                    )
                    for p in src.views:
                        raw, feat, rows, points = read_view(p, 16, data.channels)
                        result, new, out_rows, out_points = read_view(
                            exported / p.name, 16, data.channels
                        )
                        self.assertEqual(result["metadata"], raw["metadata"])
                        self.assertEqual(result["feat"].shape, raw["feat"].shape)
                        self.assertEqual(new.dtype, feat.dtype)
                        self.assertTrue(torch.equal(raw["mask_full"], result["mask_full"]))
                        self.assertTrue(
                            torch.equal(out_rows, rows) and torch.equal(out_points, points)
                        )
                        if ds == "scannet":
                            self.assertTrue(torch.equal(result["mask"], raw["mask"]))
                            self.assertTrue(torch.equal(new[0], feat[0]))
                        self.assertFalse(torch.equal(feat[rows], new[rows]))
                        if unit == "superpoint":
                            self.assertTrue(torch.equal(new[rows[0]], new[rows[1]]))
                    # A missing or truncated output invalidates only its scene.
                    path = exported / src.views[0].name
                    path.write_bytes(b"truncated")
                    main(["restore", *args, "--scene", ids[-1]])
                    self.assertTrue(torch.isfinite(load(path)["feat"]).all())

    def test_interrupted_scene_retries(self):
        pipe = self.pipeline()
        pipe.build()
        pipe.resample("cpu", 8)
        with patch("raser3d.pipeline.repaired_view", side_effect=[{}, OSError("interrupted")]):
            with self.assertRaises(OSError):
                pipe.restore("cpu", 8, "val")
        pipe.restore("cpu", 8, "val")
        self.assertEqual(len(list((pipe.output / "features").glob("*.pt"))), 2)
        for p in (pipe.output / "features").glob("*.pt"):
            self.assertIn("feat", load(p))

    def test_no_mixed_inputs_or_banks(self):
        pipe = self.pipeline()
        pipe.build()
        bad = load(pipe.banks)
        bad["base"]["scene"][0] = 100
        torch.save(bad, pipe.banks)
        with self.assertRaisesRegex(ValueError, "scene indices"):
            pipe.resample("cpu", 3)
        write(self.root / "scannet_3d/scannetv2_val.txt", "scene0000_01")
        with self.assertRaisesRegex(ValueError, "overlap"):
            Dataset(self.root, "scannet", "point")

    def test_atomic_failure_leaves_existing_file(self):
        p = self.root / "file"
        write(p, "original")
        with self.assertRaises(OSError):
            with atomic_file(p) as stream:
                stream.write(b"partial")
                raise OSError("interrupted")
        self.assertEqual(p.read_text(), "original")
        self.assertEqual(list(self.root.iterdir()), [p])

    def test_dense_boolean_and_invalid_index(self):
        p = self.root / "a.pt"
        raw = dict(
            feat=torch.zeros(4, 2),
            mask_full=torch.tensor([0, 1, 0, 1]),
            mask=torch.tensor([False, True, True, False]),
        )
        torch.save(raw, p)
        out = repaired_view(p, torch.tensor([-1, 0, -1, 1]), torch.eye(2))
        self.assertEqual(out["feat"][:, 0].tolist(), [0, 1, 0, 0])
        raw["mask"] = torch.tensor([-1, 1])
        torch.save(raw, p)
        with self.assertRaisesRegex(ValueError, "invalid"):
            read_view(p, 4, 2)

    def test_empty_and_missing_inputs(self):
        pipe = self.pipeline()
        data = pipe.data
        for p in pipe.inputs[0].views:
            raw = load(p)
            raw["mask"] = torch.empty(0, dtype=torch.long)
            torch.save(raw, p)
        pipe = Pipeline(data, self.dest)
        pipe.build()
        self.assertNotIn(0, load(pipe.banks)["base"]["scene"])
        pipe.resample("cpu", 8)
        pipe.restore("cpu", 8, "train", [pipe.inputs[0].scene])
        for p in pipe.inputs[0].views:
            target = pipe.output / "features" / p.name
            self.assertTrue(torch.equal(load(target)["feat"], load(p)["feat"]))
        with self.assertRaises(FileNotFoundError):
            data.inputs("train", "scene9999_00")

    def test_superpoint_pooling_uses_all_keys_but_only_valid_values(self):
        pipe = self.pipeline("superpoint")
        files = pipe.inputs[0]
        keys = np.load(files.keys)
        pooled = load_scene(files, pipe.data.channels)
        np.testing.assert_allclose(pooled.keys[0].numpy(), keys[:8].mean(0), atol=1e-6)
        # Both masks exclude vertices 0 and 1, even though each view samples one.
        self.assertEqual(pooled.counts.tolist(), [6, 8])
        self.assertEqual(pooled.row_for_point.tolist(), [-1, -1] + [0] * 6 + [1] * 8)
        a, b = (load(p)["feat"].float().squeeze(-1) for p in files.views)
        expected = normalize(normalize(a[1:7] + b[1:7]).mean(0), dim=0)
        torch.testing.assert_close(pooled.values[0], expected)

    def test_source_change_invalidates_bank(self):
        pipe = self.pipeline()
        pipe.build()
        path = pipe.inputs[0].views[0]
        raw = load(path)
        raw["extra"] = torch.zeros(50)
        torch.save(raw, path)
        fresh = Pipeline(pipe.data, self.dest)
        with self.assertRaisesRegex(ValueError, "incompatible training inputs"):
            fresh.resample("cpu", 8)

    def test_refuses_unmanaged_outputs(self):
        pipe = self.pipeline()
        pipe.build()
        pipe.resample("cpu", 8)
        original = pipe.inputs[0].views[0]
        target = pipe.output / "features" / original.name
        write(target, "external")
        with self.assertRaises(FileExistsError):
            pipe.restore("cpu", 8, "train")
        self.assertEqual(target.read_text(), "external")
        with self.assertRaisesRegex(ValueError, "separate"):
            Pipeline(pipe.data, pipe.data.view_dir)

    def test_struco_matches_cross_scene_reference(self):
        g = torch.Generator().manual_seed(42)
        b = dict(
            keys=torch.randn(13, 6, generator=g),
            values=torch.randn(13, 5, generator=g),
            scene=torch.arange(13) % 3,
        )
        actual = struco(b, b, "cpu", 4)
        expected = []
        for i, code in enumerate(b["scene"]):
            x, y = [
                normalize(b[k])[b["scene"] != code] @ normalize(b[k])[i] for k in ("keys", "values")
            ]
            expected.append((1 + np.corrcoef(x, y)[0, 1]) * 0.5)
        np.testing.assert_allclose(actual, expected, atol=2e-6)

    def test_donor_scopes(self):
        base = {"scene": torch.tensor([0]), "keys": torch.tensor([[1.0, 0.0]])}
        candidates = {"scene": torch.tensor([0, 1]), "keys": torch.tensor([[0.0, 1.0], [1.0, 0.0]])}
        for unit, expected in (("point", 0), ("superpoint", 1)):
            result = list(
                _donors(base, candidates, torch.tensor([0]), torch.ones(2), unit, "cpu", 1)
            )
            self.assertEqual(result[0][1].item(), expected)

    def test_both_units_rank_by_product(self):
        # Joint ranking max(cosine, 0) * StruCo prefers 1.0*0.5 over 0.6*0.75.
        base = {"scene": torch.tensor([0]), "keys": torch.tensor([[1.0, 0.0]])}
        candidates = {"scene": torch.tensor([0, 0]), "keys": torch.tensor([[1., 0.], [0.6, 0.8]])}
        for unit in ("point", "superpoint"):
            pairs = list(_donors(
                base, candidates, torch.tensor([0]), torch.tensor([0.5, 0.75]), unit, "cpu", 1
            ))
            self.assertEqual(pairs[0][1].item(), 0)

    def test_resampling_updates_value_and_origin_when_struco_improves(self):
        base = dict(keys=torch.eye(6), values=torch.eye(6), scene=torch.tensor([0, 0, 0, 1, 1, 1]))
        candidates = dict(keys=torch.eye(6), values=base["values"].flip(0), scene=1 - base["scene"])
        scores = [torch.tensor([.4, .5, .6, .7, .8, .9]), torch.tensor([.45, .5, .55, .9, .9, .9])]
        # A less relevant, higher-scoring alternative must not be used as a fallback.
        candidates["keys"][3, 2] = 0.1
        for unit in ("point", "superpoint"):
            pool = candidates if unit == "superpoint" else {**candidates, "scene": base["scene"]}
            with self.subTest(unit=unit):
                with patch("raser3d.memory.struco", side_effect=scores):
                    out = resample(base, pool, unit, "cpu", 1)
                torch.testing.assert_close(out["keys"], base["keys"])
                for field, source in (("values", "values"), ("origin", "scene")):
                    torch.testing.assert_close(out[field][:1], pool[source][:1])
                    torch.testing.assert_close(out[field][1:], base[source][1:])

    def test_resample_reuse_and_metadata_validation(self):
        pipe = self.pipeline()
        pipe.build()
        main([
            "resample", "--data-root", str(self.root), "--output-root", str(self.dest),
            "--dataset", "scannet", "--unit", "point", "--device", "cpu",
        ])
        refined = load(pipe.refined)
        self.assertEqual(refined["meta"]["resample"], [32768, 8])
        pipe.resample("cpu", 3)
        self.assertEqual(load(pipe.refined)["id"], refined["id"])
        pipe.restore("cpu", 3, "val")
        original_parent = refined["parent"]
        refined["parent"] = "other"
        torch.save(refined, pipe.refined)
        with self.assertRaisesRegex(ValueError, "Different base bank"):
            pipe.resample("cpu", 3)
        refined["parent"] = original_parent
        refined["meta"]["resample"] = [32768, 4]
        torch.save(refined, pipe.refined)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            pipe.restore("cpu", 3, "val")

    def test_cli_version(self):
        with contextlib.redirect_stdout(io.StringIO()) as stdout, self.assertRaises(SystemExit) as cm:
            main(["--version"])
        self.assertEqual(cm.exception.code, 0)
        self.assertEqual(stdout.getvalue().strip(), "raser3d 1.0.0")

    def test_excludes_key_and_value_source_during_train_restore(self):
        bank = {
            "keys": torch.ones(3, 2),
            "values": torch.eye(3),
            "scene": torch.tensor([0, 1, 2]),
            "origin": torch.tensor([1, 0, 2]),
        }
        query = Scene(
            torch.ones(1, 2), torch.tensor([[1.0, 0.0, 0.0]]), torch.tensor([0]), torch.tensor([1])
        )
        out = Restorer(bank, "cpu", 2)(query, 0)
        torch.testing.assert_close(out, normalize(torch.tensor([[0.3, 0.0, 0.7]])))
