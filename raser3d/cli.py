"""Extract Sonata keys, restore semantic features and evaluate f-mIoU and f-mAcc."""

import argparse
import json
from pathlib import Path

import torch

from . import __version__
from .evaluation import evaluate
from .extract import extract
from .layout import Dataset
from .pipeline import Pipeline, atomic_file


def main(argv=None):
    parser = argparse.ArgumentParser(prog="raser3d", description=__doc__)
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="stage", required=True)
    inputs = argparse.ArgumentParser(add_help=False)
    inputs.add_argument(
        "--dataset",
        required=True,
        choices=["scannet", "matterport"],
        help="ScanNet20 with LSeg, or Matterport3D with OpenSeg",
    )
    inputs.add_argument("--data-root", type=Path, default=Path("data"))
    extractor = commands.add_parser(
        "extract", parents=[inputs], help="Extract frozen Sonata features from PLY meshes"
    )
    extractor.add_argument("--checkpoint", type=Path, help="Local sonata.pth (default: official weights)")
    extractor.add_argument("--split", choices=["train", "val", "all"], default="all")
    common = argparse.ArgumentParser(add_help=False, parents=[inputs])
    common.add_argument("--unit", required=True, choices=["point", "superpoint"])
    common.add_argument("--output-root", type=Path, default=Path("outputs"))
    commands.add_parser("build", parents=[common], help="Sample the training RMB and candidates")
    device = argparse.ArgumentParser(add_help=False, parents=[common])
    for cmd in (extractor, device):
        cmd.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    compute = argparse.ArgumentParser(add_help=False, parents=[device])
    compute.add_argument(
        "--chunk-size", type=int, default=256, help="Query rows per matrix product"
    )
    commands.add_parser(
        "resample", parents=[compute], help="Compute StruCo and resample RMB values"
    )
    export = commands.add_parser(
        "restore", parents=[compute], help="Write compatible multi-view features"
    )
    export.add_argument("--split", choices=["train", "val", "all"], default="all")
    score = commands.add_parser(
        "evaluate", parents=[device], help="Compute f-mIoU and f-mAcc on restored features"
    )
    score.add_argument("--split", choices=["train", "val"], default="val", help="Default: val")
    score.add_argument("--chunk-size", type=int, help="Points per batch (default: one scene)")
    score.add_argument("--text-embed", type=Path, help="Override the bundled class embedding tensor")
    score.add_argument("--output-json", type=Path, help="Save both scores and foreground class counts")
    for cmd in (extractor, export, score):
        cmd.add_argument(
            "--scene", action="append", help="Restrict to one scene or region ID. Repeatable."
        )
    args = parser.parse_args(argv)
    if getattr(args, "chunk_size", None) is not None and args.chunk_size <= 0:
        parser.error("--chunk-size must be positive")
    # Small feature gathers slow down with high default host thread counts.
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    if args.stage == "extract":
        extract(
            args.data_root, args.dataset, split=args.split, scenes=args.scene,
            device=args.device, checkpoint=args.checkpoint,
        )
        return
    if args.stage == "evaluate":
        if args.output_json and args.output_json.suffix != ".json":
            parser.error("--output-json must be a .json file")
        result = evaluate(
            args.data_root, args.output_root, args.dataset, args.unit, split=args.split,
            scenes=args.scene, device=args.device, chunk_size=args.chunk_size,
            text_embed=args.text_embed,
        )
        if result["missing"]:
            print("Known missing validation views:", ", ".join(result["missing"]))
        print(
            f"{args.dataset} {args.unit} {args.split}  f-mIoU = {result['f_miou']:.4%}  "
            f"f-mAcc = {result['f_macc']:.4%}  "
            f"classes={result['n_classes']} points={result['n_eval_points']} "
            f"scenes={result['n_scenes']}/{len(result['scenes'])}"
        )
        if args.output_json:
            with atomic_file(args.output_json) as stream:
                stream.write((json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
        return
    pipeline = Pipeline(Dataset(args.data_root, args.dataset, args.unit), args.output_root)
    if args.stage == "build":
        pipeline.build()
    elif args.stage == "resample":
        pipeline.resample(args.device, args.chunk_size)
    else:
        pipeline.restore(args.device, args.chunk_size, args.split, args.scene)
