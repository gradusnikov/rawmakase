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


def adoptable(frame: dict, can: Path, ir: Path, reg: Path, wanted: dict) -> bool:
    """Whether outputs prepared before stamps existed can be shown to come from this
    frame's file as it is now: their own metadata names this path, the file hasn't been
    modified since they were written, it still has the digest the inventory recorded,
    the canonical metadata was made in the same mode, and the infrared analysis at the
    same thresholds. Anything less (a moved or replaced file) is prepared again."""
    from .inventory import quick_digest
    meta = complete(can / "meta.json")
    if meta is None or not (can / "intensity.npy").exists() or (can / "intensity.npy").stat().st_size == 0:
        return False
    if meta.get("input") != frame["path"]:
        return False
    try:
        if Path(frame["path"]).stat().st_mtime > (can / "meta.json").stat().st_mtime:
            return False
    except OSError:
        return False
    if ("camera_gain" in meta and meta["camera_gain"] is not None) != wanted["camera"]:
        return False
    try:
        if quick_digest(Path(frame["path"])) != wanted["digest"]:
            return False
    except OSError:
        return False
    if wanted["ir"] is not None:
        ir_meta = complete(ir / "meta.json")
        if ir_meta is None or complete(reg / "registration.json") is None:
            return False
        # The native analysis records its thresholds as f32: equal within f32 rounding.
        t = ir_meta.get("ir_analysis", {}).get("thresholds", {})
        for key, value in zip(("strict", "candidate"), wanted["ir"]):
            if t.get(key) is None or abs(t[key] - value) > 1e-6:
                return False
    return True


def complete(meta: Path) -> dict | None:
    """The JSON at `meta` when it was written whole, else `None` (missing, empty or cut
    off: an output whose run stopped before it finished)."""
    try:
        return json.loads(meta.read_text())
    except (OSError, ValueError):
        return None


def data_main(argv=None):
    p = argparse.ArgumentParser(prog="film-dust-data")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("inventory", help="header facts, native verdicts and grouping hints of a scan folder")
    s.add_argument("scans", type=Path)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--include", nargs="*", help="only these top-level folders of SCANS")
    s = sub.add_parser("inventory-camera", help="add negatives digitized with a camera, one roll per folder")
    s.add_argument("--inventory", type=Path, required=True, help="the inventory to add them to")
    s.add_argument("--roll", nargs="+", required=True, metavar="NAME=FOLDER")
    s.add_argument("--kind", default="camera-bw")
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
    s.add_argument("--grain-calibration", type=Path, help="JSON from `grain-calibrate`")
    s.add_argument("--jobs", type=int, default=1)
    s.add_argument("--defect-scale", type=float, nargs=2, metavar=("LO", "HI"),
                   help="defect size factor range relative to 3600 dpi (camera-digitized negatives: about 0.3 0.45)")
    s = sub.add_parser("develop-sources", help="camera RAWs developed natively into clean linear sources")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--assign", nargs="+", required=True, metavar="FOLDER=PARTITION",
                   help="each shoot folder and the partition all its frames go to")
    s.add_argument("--limit", type=int, default=0, help="frames per shoot, at most (0: all)")
    s.add_argument("--reassign", action="store_true", help="allow moving developed sources to another partition")
    s = sub.add_parser("grain-calibrate", help="fit the generator's grain ranges to training frames of one film kind")
    s.add_argument("--work", type=Path, required=True)
    s.add_argument("--inventory", type=Path, required=True)
    s.add_argument("--kind", default="silver-bw")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--frames", type=int, default=40, help="training frames measured, at most")
    a = p.parse_args(argv)

    if a.command == "inventory":
        from . import inventory
        manifest = inventory.inventory(a.scans, include=a.include)
        inventory.write(manifest, a.out)
        print(json.dumps(manifest["summary"], indent=2))
    elif a.command == "inventory-camera":
        from . import inventory
        folders = {}
        for item in a.roll:
            name, _, folder = item.partition("=")
            if not folder:
                raise SystemExit(f"{item}: expected NAME=FOLDER")
            if name in folders:
                raise SystemExit(f"roll {name!r} is given twice")
            folders[inventory.check_roll(name)] = folder
        frames = inventory.camera_inventory({k: Path(v) for k, v in folders.items()}, a.kind)
        manifest = inventory.merge(json.loads(a.inventory.read_text()), frames)
        inventory.write(manifest, a.inventory)
        print(json.dumps(manifest["summary"]["film_kinds"]))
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
            camera = bool(frame.get("native", {}).get("camera"))
            wanted = {"digest": frame.get("digest"), "camera": camera,
                      "ir": [a.strict, a.candidate] if frame.get("usable_infrared") else None}
            stamp = can / "prepared.json"
            if complete(stamp) == wanted:
                continue  # prepared from this file, in this mode, at these thresholds
            if not stamp.exists() and adoptable(frame, can, ir, reg, wanted):
                stamp.write_text(json.dumps(wanted) + "\n")
                continue
            # Marked as being refreshed, not removed: if this attempt fails, what is left
            # is never mistaken for older outputs to adopt.
            stamp.parent.mkdir(parents=True, exist_ok=True)
            stamp.write_text(json.dumps({"state": "refreshing"}) + "\n")
            native.canonical(Path(frame["path"]), can, camera=camera)
            if frame.get("usable_infrared"):
                native.ir_analysis(Path(frame["path"]), ir, a.strict, a.candidate)
                rep = registration.check(can, ir, reg)
                print(f"{frame['id']}: shift {rep['shift']} from {rep['measured_windows']} windows")
            else:
                print(f"{frame['id']}: canonical only (no usable infrared)")
            stamp.write_text(json.dumps(wanted) + "\n")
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
        sources = sorted(a.sources.iterdir()) if a.sources else []
        exemplars = sorted(a.exemplars.glob("*.png")) if a.exemplars else []
        cfg = synth.SynthConfig(size=a.size)
        if a.grain_calibration:
            cfg = cfg.calibrated(a.grain_calibration)
        if a.defect_scale:
            from dataclasses import replace
            cfg = replace(cfg, defect_scale=tuple(a.defect_scale))
        stats = synth.run(a.out, a.count, a.seed, cfg, a.partition, sources, exemplars, a.jobs)
        print(json.dumps(stats))

    elif a.command == "develop-sources":
        from . import native, synth
        a.out.mkdir(parents=True, exist_ok=True)
        record = synth.read_sources_record(a.out)
        # The record exists before anything is developed: a folder with a record never
        # gives an unrecorded source a partition (`synth.source_partition`).
        synth.write_sources_record(a.out, record)
        # Frames already developed, by content (a digest of the RAW's size and first and
        # last MiB): a copy in another shoot's folder, in this run or an earlier one,
        # stays with its first shoot and partition. File names don't identify a frame:
        # a camera's numbering wraps, so different photos share them.
        from .inventory import quick_digest

        def content_of(name: str, entry: dict) -> str | None:
            if entry.get("content"):
                return entry["content"]
            source = (complete(a.out / name / "meta.json") or {}).get("input")
            return quick_digest(Path(source)) if source and Path(source).exists() else None
        for name, entry in record.items():
            if entry.get("content_source") != "developed":
                # Hashed now, from whatever lies at the recorded path: evidence, not proof,
                # of the bytes developed then.
                entry["content"] = entry.get("content") or content_of(name, entry)
                entry["content_source"] = "migrated"
        seen = {entry["content"]: name for name, entry in record.items() if entry.get("content")}
        # Sources whose content wasn't recorded when they were developed (older records,
        # or a RAW now offline or replaced): any RAW with the same file name might be a
        # copy of one, so it is skipped rather than allowed into another partition.
        unresolved = {entry["frame"]: name for name, entry in record.items()
                      if entry.get("content_source") != "developed"}
        plan = []
        for item in a.assign:
            folder, part = item.rsplit("=", 1)
            if part not in ("train", "validation", "test"):
                raise SystemExit(f"{item}: the partition must be train, validation or test")
            raws = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in (".cr2", ".cr3", ".nef", ".arw", ".raf"))
            if a.limit:
                raws = raws[:a.limit]
            shoot = Path(folder).name.replace(" ", "_")
            for raw in raws:
                name = f"{shoot}__{raw.stem}"
                content = quick_digest(raw)
                if raw.stem in unresolved and unresolved[raw.stem] != name:
                    print(f"{raw}: skipped, may be a copy of {unresolved[raw.stem]}, whose RAW is offline")
                    continue
                if content in seen and seen[content] != name:
                    print(f"{raw}: skipped, same frame as {seen[content]}")
                    continue
                seen[content] = name
                known = record.get(name)
                # An entry whose content couldn't be established (its development was cut
                # off) is this RAW when its frame and shoot match: it is simply redone.
                same = known and known["shoot"] == shoot and (
                    known.get("content") == content or (not known.get("content") and known["frame"] == raw.stem))
                if known and not same:
                    raise SystemExit(f"{raw} would be developed as {name}, which is already frame "
                                     f"{known['frame']} of shoot {known['shoot']}. Nothing was developed.")
                if any(n == name and r != raw for r, n, *_ in plan):
                    raise SystemExit(f"{raw} and another RAW would both be developed as {name}. Nothing was developed.")
                earlier = record.get(name, {}).get("partition", part)
                if earlier != part and not a.reassign:
                    raise SystemExit(f"{name} is already a {earlier} source; pass --reassign to move it "
                                     "(only before any synthetic set was made from it). Nothing was developed.")
                plan.append((raw, name, shoot, part, content))
        # Every conflict is found before anything is developed; each source is recorded
        # as soon as it exists, so none is ever left without its partition.
        for raw, name, shoot, part, content in plan:
            # `meta.json` is written last: without it a folder is a failed development.
            # A complete folder is reused only for the RAW its own meta.json names.
            done = a.out / name / "meta.json"
            made = complete(done)
            if made is None and (a.out / name).exists():
                import shutil
                shutil.rmtree(a.out / name)  # cut off mid-write: develop it again
            if made is not None:
                made_from = made.get("input")
                if made_from != str(raw):
                    raise SystemExit(f"{a.out / name} was developed from {made_from}, not {raw}; "
                                     "remove it or rename one of the RAWs")
            else:
                try:
                    native.run("develop-source", raw, "--out", a.out / name)
                except RuntimeError as e:
                    import shutil
                    shutil.rmtree(a.out / name, ignore_errors=True)
                    print(f"{raw}: {e}")
                    continue
            record[name] = {"partition": part, "frame": raw.stem, "shoot": shoot, "content": content,
                            "content_source": "developed"}
            synth.write_sources_record(a.out, record)
        counts = {p: sum(e["partition"] == p for e in record.values()) for p in ("train", "validation", "test")}
        print(json.dumps(counts))
    elif a.command == "grain-calibrate":
        import random

        from . import grainstats
        split_doc = json.loads((a.work / "split.json").read_text())
        manifest = json.loads(a.inventory.read_text())
        kind = {f["id"]: f.get("film_kind") for f in manifest["frames"]}
        frames = sorted(f for f, part in split_doc["frames"].items()
                        if part == "train" and kind.get(f) == a.kind and (a.work / "canonical" / f / "intensity.npy").exists())
        random.Random(0).shuffle(frames)
        frames = frames[:a.frames]
        if not frames:
            raise SystemExit(f"no prepared training frames of kind {a.kind}")
        real = grainstats.summarize(grainstats.measure_frames(a.work / "canonical", frames))
        real["frames"] = frames
        result = grainstats.calibrate(real)
        grainstats.write(a.out, result)
        print(json.dumps({k: result.get(k) for k in ("grain_amount", "grain_size", "covered", "note")}, indent=2))


def train_main(argv=None):
    from .train import main
    main(argv)


def export_main(argv=None):
    from .export import main
    main(argv)


def evaluate_main(argv=None):
    from .evaluate import main
    main(argv)
