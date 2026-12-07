"""Entry points of the offline tools (docs/film-dust.md):

    film-dust-data inventory SCANS --out WORK/inventory.json
    film-dust-data prepare --inventory WORK/inventory.json --work WORK
    film-dust-data split --inventory WORK/inventory.json --out WORK/split.json [--groups groups.json]
    film-dust-data label --work WORK [--review-dir WORK/review]
    film-dust-data crops --work WORK --partition validation|test
    film-dust-data synthesize --out WORK/synth/train --partition train --count N
    film-dust-train --config FILE
    film-dust-export CHECKPOINT --out PACK
    film-dust-evaluate --regions ... --annotations ... --split ... --predictions DIR

`prepare` writes, per frame, WORK/canonical/ID (the native canonical tensors),
WORK/ir/ID (the native infrared analysis) and WORK/registration/ID; nothing is
written next to the original scans."""
from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path


def data_main(argv=None):
    p = argparse.ArgumentParser(prog="film-dust-data")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("inventory", help="header facts, native verdicts and grouping hints of a scan folder")
    s.add_argument("scans", type=Path)
    s.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("prepare", help="canonical tensors, IR analysis and registration per frame (native)")
    s.add_argument("--inventory", type=Path, required=True)
    s.add_argument("--work", type=Path, required=True)
    s.add_argument("--strict", type=float, default=0.6)
    s.add_argument("--candidate", type=float, default=0.85)
    s.add_argument("--only", nargs="*", help="frame ids")
    s = sub.add_parser("split", help="group-level train/validation/test split, made once")
    s.add_argument("--inventory", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--groups", type=Path, help="JSON frame id -> group (roll/scene) overrides")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--force", action="store_true")
    s = sub.add_parser("label", help="three-state IR labels for training frames")
    s.add_argument("--work", type=Path, required=True)
    s.add_argument("--split", type=Path, help="default WORK/split.json")
    s.add_argument("--review", type=Path, help="JSON component id -> dust/hair/scratch/ambiguous/false, per frame id")
    s.add_argument("--sheets", action="store_true", help="write review crops for uncertain components")
    for f in fields(__import__("film_dust.labels", fromlist=["Policy"]).Policy):
        if f.type in ("int", "float"):
            s.add_argument(f"--{f.name.replace('_', '-')}", type=float, default=None)
    s = sub.add_parser("crops", help="fixed annotation regions for validation or test frames")
    s.add_argument("--work", type=Path, required=True)
    s.add_argument("--partition", choices=("validation", "test"), required=True)
    s.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("synthesize", help="synthetic monochrome pairs")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--partition", choices=("train", "validation", "test"), required=True)
    s.add_argument("--count", type=int, required=True)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--sources", type=Path, help="folder of linear developed RAW crops (.tif/.npy)")
    s.add_argument("--exemplars", type=Path, help="folder of defect exemplar masks (.png), no scratches")
    s.add_argument("--size", type=int, default=512)
    a = p.parse_args(argv)

    if a.command == "inventory":
        from . import inventory
        manifest = inventory.inventory(a.scans)
        inventory.write(manifest, a.out)
        print(json.dumps(manifest["summary"], indent=2))
    elif a.command == "prepare":
        from . import native, registration
        manifest = json.loads(a.inventory.read_text())
        for frame in manifest["frames"]:
            if a.only and frame["id"] not in a.only:
                continue
            if not frame.get("native", {}).get("ok"):
                print(f"{frame['id']}: skipped: {frame.get('native', {}).get('error') or frame.get('error')}")
                continue
            can, ir, reg = (a.work / k / frame["id"] for k in ("canonical", "ir", "registration"))
            native.canonical(Path(frame["path"]), can)
            if frame.get("usable_infrared"):
                native.ir_analysis(Path(frame["path"]), ir, a.strict, a.candidate)
                rep = registration.check(can, ir, reg)
                print(f"{frame['id']}: shift {rep['shift']} from {rep['measured_windows']} windows")
            else:
                print(f"{frame['id']}: canonical only (no usable infrared)")
    elif a.command == "split":
        from . import split
        manifest = json.loads(a.inventory.read_text())
        overrides = json.loads(a.groups.read_text()) if a.groups else None
        result = split.make(manifest, a.out, a.seed, overrides, a.force)
        print(json.dumps({k: result[k] for k in ("counts", "group_counts", "exploratory", "reasons")}, indent=2))
    elif a.command == "label":
        from . import labels
        split_doc = json.loads((a.split or a.work / "split.json").read_text())
        review = json.loads(a.review.read_text()) if a.review else {}
        cast = {"int": int, "float": float}
        policy = labels.Policy(**{f.name: cast[f.type](getattr(a, f.name)) for f in fields(labels.Policy)
                                  if f.type in cast and getattr(a, f.name, None) is not None})
        for fid, part in sorted(split_doc["frames"].items()):
            if part != "train":
                continue  # IR labels are training supervision only
            reg = a.work / "registration" / fid / "registration.json"
            if not (a.work / "ir" / fid / "meta.json").exists():
                continue
            shift = json.loads(reg.read_text()).get("shift") if reg.exists() else None
            out = a.work / "labels" / fid
            meta = labels.make(a.work / "canonical" / fid, a.work / "ir" / fid, out, policy, shift, review.get(fid))
            print(f"{fid}: {meta.get('counts') or meta.get('reason')}")
            if a.sheets and meta.get("usable"):
                labels.review_sheet(a.work / "canonical" / fid, a.work / "ir" / fid, out, a.work / "review" / fid)
    elif a.command == "crops":
        from . import crops
        split_doc = json.loads((a.work / "split.json").read_text())
        result = crops.make(split_doc, a.work / "canonical", a.work / "regions" / a.partition, a.partition, a.seed)
        print(f"{len(result['regions'])} regions")
    elif a.command == "synthesize":
        from . import synth
        sources = sorted(a.sources.glob("*")) if a.sources else []
        exemplars = sorted(a.exemplars.glob("*.png")) if a.exemplars else []
        stats = synth.run(a.out, a.count, a.seed, synth.SynthConfig(size=a.size), a.partition, sources, exemplars)
        print(json.dumps(stats))


def train_main(argv=None):
    from .train import main
    main(argv)


def export_main(argv=None):
    from .export import main
    main(argv)


def evaluate_main(argv=None):
    from .evaluate import main
    main(argv)
