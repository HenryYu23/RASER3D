"""Exercise the optional Sonata interface without downloading weights."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from raser3d.cli import main
from raser3d.layout import Dataset, preset, split_ids


class ExtractionTest(unittest.TestCase):
    def test_packaged_lists(self):
        with tempfile.TemporaryDirectory() as tmp:
            for ds, sizes in (("scannet", [1201, 312]), ("matterport", [1446, 234])):
                data = Dataset(Path(tmp), ds, "point")
                self.assertEqual([len(data.splits[k]) for k in ("train", "val")], sizes)

    def test_extract_and_resume(self):
        for ds, sid in (("scannet", "scene0001_00"), ("matterport", "House_region1")):
            with self.subTest(ds=ds), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                cfg = preset(ds)
                listing = root / cfg["val"]
                listing.parent.mkdir(exist_ok=True)
                listing.write_text(sid)
                self.assertEqual(split_ids(listing, ds), [sid])
                if ds == "scannet":
                    ply = root / "scannet_scans" / sid / f"{sid}_vh_clean_2.ply"
                else:
                    ply = root / "matterport_region_segmentations/v1/scans/House/region_segmentations/region1.ply"
                ply.parent.mkdir(parents=True)
                ply.touch()
                o3d, sonata = Mock(), Mock()
                mesh = o3d.io.read_triangle_mesh.return_value
                mesh.is_empty.return_value = False
                mesh.has_vertex_normals.return_value = ds == "matterport"
                mesh.vertices = mesh.vertex_colors = mesh.vertex_normals = np.eye(3)
                sonata.transform.default.return_value = lambda x: x
                model = sonata.load.return_value.to.return_value.eval.return_value
                # Undo two pooling levels and a nontrivial vertex-to-voxel map.
                model.return_value = dict(
                    feat=torch.ones(1, 1230), pooling_inverse=torch.tensor([0, 0]),
                    pooling_parent=dict(
                        feat=torch.tensor([[1.], [2.]]), pooling_inverse=torch.tensor([1, 0]),
                        pooling_parent=dict(feat=torch.tensor([[4.], [5.]]), inverse=torch.tensor([1, 0, 1])),
                    ),
                )
                args = ["extract", "--dataset", ds, "--split", "val", "--scene", sid,
                        "--device", "cpu", "--data-root", tmp]
                with patch.dict("sys.modules", open3d=o3d, sonata=sonata):
                    main(args)
                o3d.io.read_triangle_mesh.assert_called_once_with(str(ply))
                self.assertEqual(mesh.compute_vertex_normals.called, ds == "scannet")
                feat = np.load(root / cfg["keys"].format(split="val", scene=sid))
                self.assertEqual((feat.shape, feat.dtype), ((3, 1232), np.float16))
                np.testing.assert_array_equal(feat[:, :3], [[5, 1, 1], [4, 2, 1], [5, 1, 1]])
                with patch.dict("sys.modules", open3d=None, sonata=None):
                    main(args)  # Existing keys do not need either optional dependency.
