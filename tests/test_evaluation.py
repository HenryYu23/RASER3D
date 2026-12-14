"""Synthetic foreground evaluation with known point counts and class means."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from raser3d.cli import main
from raser3d.evaluation import evaluate, load_labels
from raser3d.layout import preset
from raser3d.views import average_views


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)
        self.output = self.data / "out"

    def setup_split(self, ds, unit, ids, split="val"):
        self.cfg = preset(ds, unit)
        listing = self.data / self.cfg[split]
        listing.parent.mkdir(parents=True, exist_ok=True)
        listing.write_text("\n".join(ids))
        self.features = self.output / f"{ds}_{self.cfg['teacher']}" / unit / "features"
        self.features.mkdir(parents=True)
        self.text = self.data / "text.pth"
        torch.save(torch.eye(len(self.cfg["classes"]), self.cfg["channels"]), self.text)

    def labels(self, sid, ids, split="val"):
        path = self.data / self.cfg["labels"].format(split=split, scene=sid)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(torch.tensor(ids), path)
        return path

    def view(self, sid, pred, index=0, **fields):
        # All background scores beat the intended foreground prediction.
        features = torch.zeros(len(pred), self.cfg["channels"], dtype=torch.float16)
        features[:, :2] = 3
        features[:, 19:len(self.cfg["classes"])] = 4
        features[torch.arange(len(pred)), pred] = 1
        fields.setdefault("mask_full", torch.ones(len(pred), dtype=torch.bool))
        path = self.features / f"{sid}_{index}.pt"
        torch.save(dict(feat=features, **fields), path)
        return path

    def test_foreground_only_cli(self):
        for ds, sid in (("scannet", "scene0001_00"), ("matterport", "House_region0")):
            for unit in ("point", "superpoint"):
                with self.subTest(dataset=ds, unit=unit):
                    self.setup_split(ds, unit, [sid])
                    gt = [2, 2, 3, 3, 4, 5, 0, 1, 19, self.cfg["ignore_label"]]
                    if ds == "matterport":
                        gt.append(20)
                    self.labels(sid, gt)
                    # Class 5 has no valid feature. Class 6 is predicted without any GT.
                    self.view(sid, [2, 3, 3, 6, 3] + [2] * (len(gt) - 5),
                              mask=torch.arange(len(gt)) != 5)
                    report = self.data / "summary.json"
                    with contextlib.redirect_stdout(io.StringIO()) as stdout:
                        main([
                            "evaluate", "--data-root", str(self.data), "--output-root", str(self.output),
                            "--dataset", ds, "--unit", unit, "--device", "cpu", "--chunk-size", "2",
                            "--text-embed", str(self.text), "--output-json", str(report),
                        ])
                    r = json.loads(report.read_text())
                    self.assertEqual((r["n_eval_points"], r["n_classes"]), (5, 3))
                    self.assertEqual([c["class_id"] for c in r["per_class"]], list(range(2, 19)))
                    # IoUs are 1/2, 1/4, 0. Accuracies are 1/2, 1/2, 0.
                    self.assertAlmostEqual(r["f_miou"], 0.25)
                    self.assertAlmostEqual(r["f_macc"], 1 / 3)
                    self.assertEqual(r["per_class"][4]["union"], 1)
                    self.assertIsNone(r["per_class"][4]["iou"])
                    self.assertIsNone(r["per_class"][4]["acc"])
                    self.assertNotIn("all_class", r)
                    self.assertIn("f-mIoU = 25.0000%", stdout.getvalue())
                    self.assertIn("f-mAcc = 33.3333%", stdout.getvalue())

    def test_fuse_before_classification_and_sum_counts_before_averaging(self):
        a, b = "scene0001_00", "scene0002_00"
        self.setup_split("scannet", "point", [a, b])
        self.labels(a, [2, 2, 5])
        self.labels(b, [2, 3])
        first = self.view(a, [3, 2], mask_full=torch.tensor([1, 1, 0]))
        second = torch.zeros(1, 512, 1)
        second[0, 2] = 2
        torch.save(dict(feat=second, mask_full=torch.tensor([1, 0, 0])), self.features / f"{a}_1.pt")
        self.view(b, [3, 3])
        args = self.data, self.output, "scannet", "point"
        r = evaluate(*args, text_embed=self.text)
        self.assertEqual(r["n_eval_points"], 4)
        self.assertAlmostEqual(r["f_miou"], (2 / 3 + 1 / 2) / 2)
        self.assertAlmostEqual(r["f_macc"], (2 / 3 + 1) / 2)
        one = evaluate(*args, text_embed=self.text, scenes=[a, a])
        self.assertEqual((one["n_scenes"], one["n_eval_points"], one["f_miou"]), (1, 2, 1))
        with self.assertRaisesRegex(ValueError, "outside requested split"):
            evaluate(*args, scenes=["scene9999_00"])
        marker = first.parent.parent / "state" / f"{a}.json"
        marker.parent.mkdir()
        marker.write_text('{"outputs": []}')
        with self.assertRaisesRegex(ValueError, "incomplete"):
            evaluate(*args)

    def test_bundled_embeddings_and_optional_views(self):
        for ds, sid in (("scannet", "scene0001_00"), ("matterport", "House_region0")):
            missing = [] if ds == "scannet" else ["8194nk5LbLH_region7"]
            self.setup_split(ds, "superpoint", [sid, *missing])
            self.labels(sid, [2, 18])
            import raser3d
            path = Path(raser3d.__file__).parent / "text_embed" / self.cfg["text_embed"]
            text = torch.load(path, map_location="cpu", weights_only=True)
            file = self.features / f"{sid}_0.pt"
            torch.save(dict(feat=text[[2, 18]], mask_full=torch.ones(2)), file)
            args = self.data, self.output, ds, "superpoint"
            result = evaluate(*args)
            self.assertEqual((result["f_miou"], result["f_macc"]), (1, 1))
            self.assertEqual(result["missing"], missing)
            file.unlink()
            with self.assertRaisesRegex(FileNotFoundError, "No restored views"):
                evaluate(*args)

    def test_train_and_invalid_labels(self):
        sid = "scene0001_00"
        self.setup_split("scannet", "point", [sid], split="train")
        self.view(sid, [2, 2])
        args = self.data, self.output, "scannet", "point"
        self.labels(sid, [0, -100], "train")
        with self.assertRaisesRegex(ValueError, "No foreground"):
            evaluate(*args, split="train")
        self.labels(sid, [2, 20], "train")
        with self.assertRaisesRegex(ValueError, "valid class ID"):
            evaluate(*args, split="train")
        self.labels(sid, [2, 3], "train")
        torch.save(torch.eye(17, 512), self.text)
        with self.assertRaisesRegex(ValueError, "shape"):
            evaluate(*args, split="train", text_embed=self.text)

    def test_openscene_scannet_name_and_uint8_ignore(self):
        sid = "scene0001_00"
        self.setup_split("scannet", "point", [sid])
        self.view(sid, [2, 3, 4])
        gt = self.data / "scannet_3d" / "val" / f"{sid}_vh_clean_2.pth"
        gt.parent.mkdir()
        torch.save(torch.tensor([2, 3, 255], dtype=torch.uint8), gt)
        result = evaluate(self.data, self.output, "scannet", "point", text_embed=self.text)
        self.assertEqual(result["n_eval_points"], 2)
        self.assertEqual((result["f_miou"], result["f_macc"]), (1, 1))

    @unittest.skipUnless(hasattr(torch.serialization, "safe_globals"), "NumPy .pth needs safe_globals")
    def test_preprocessed_numpy_point_cloud(self):
        p = self.data / "cloud.pth"
        xyz = np.ones((3, 3), dtype=np.float32)
        torch.save((xyz, xyz, np.array([2., 3., -100.]), np.zeros(3)), p)
        self.assertEqual(load_labels(p, 20, -100).tolist(), [2, 3, -100])
        torch.save((xyz, xyz, np.array([2, 3])), p)
        with self.assertRaisesRegex(ValueError, "counts differ"):
            load_labels(p, 20, -100)

    def test_single_view_matches_repeated_views_with_unsorted_mask(self):
        path = self.data / "view.pt"
        torch.save(dict(feat=torch.eye(4), mask_full=torch.ones(4), mask=torch.tensor([3, 0])), path)
        single = average_views([path], 4, 4)
        multi = average_views([path, path], 4, 4)
        self.assertEqual(single[0].tolist(), [0, 3])
        for a, b in zip(single, multi):
            self.assertTrue(torch.equal(a, b))


if __name__ == "__main__":
    unittest.main()
