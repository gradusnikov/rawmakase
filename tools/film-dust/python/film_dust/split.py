"""Train/validation/test splits by whole groups, made once before any tile is cut.

A frame's group is its acquisition session unless `groups.json` (frame id -> group)
says otherwise; possible rescans are merged into one group so related frames never
cross splits. Groups are assigned to aim at 70/15/15 of frames, holding out the
largest independent groups for test and validation first when there are few. When
three defensible groups can't be formed, the split is marked exploratory: results on
it are not an independent generalization claim. An existing split is never
overwritten unless forced, and then the old one is kept beside it."""
from __future__ import annotations

import datetime as dt
import json
import random
from pathlib import Path

TARGETS = {"train": 0.70, "validation": 0.15, "test": 0.15}


def groups(manifest: dict, overrides: dict[str, str] | None = None) -> dict[str, list[str]]:
    """Frame ids by group, with possible duplicates merged (union-find)."""
    overrides = overrides or {}
    frames = [f for f in manifest["frames"] if f.get("header") is not None]
    parent = {f["id"]: f["id"] for f in frames}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        parent[find(a)] = find(b)

    by_key: dict[str, str] = {}
    for f in frames:
        key = overrides.get(f["id"], f.get("session", "unknown"))
        if key in by_key:
            union(f["id"], by_key[key])
        else:
            by_key[key] = f["id"]
        for d in f.get("possible_duplicates", []):
            if d in parent:
                union(f["id"], d)
    out: dict[str, list[str]] = {}
    for f in frames:
        out.setdefault(find(f["id"]), []).append(f["id"])
    # Name each merged group after its sorted members' first id, for stable output.
    return {f"group-{sorted(v)[0]}": sorted(v) for v in out.values()}


def assign(grouped: dict[str, list[str]], seed: int) -> tuple[dict[str, str], list[str]]:
    """Group -> split, and the reasons recorded for the assignment."""
    names = sorted(grouped)
    rng = random.Random(seed)
    rng.shuffle(names)
    total = sum(len(v) for v in grouped.values())
    reasons = []
    out: dict[str, str] = {}
    if len(names) < 3:
        reasons.append(f"only {len(names)} independent group(s): every frame goes to training; "
                       "validation/test results would be exploratory")
        for n in names:
            out[n] = "train"
        return out, reasons
    # Hold out test, then validation, filling each to its target from the shuffled order,
    # never taking the last group that would leave training empty.
    counts = {k: 0 for k in TARGETS}
    remaining = list(names)
    for split in ("test", "validation"):
        target = TARGETS[split] * total
        while remaining and counts[split] < target and len(remaining) > 1:
            g = remaining.pop(0)
            out[g] = split
            counts[split] += len(grouped[g])
            reasons.append(f"{g} ({len(grouped[g])} frames) -> {split}: filling {split} toward {target:.1f} frames")
            if counts[split] >= target:
                break
    for g in remaining:
        out[g] = "train"
        counts["train"] += len(grouped[g])
    reasons.append(f"remaining {len(remaining)} group(s) -> train")
    return out, reasons


def make(manifest: dict, out: Path, seed: int, overrides: dict[str, str] | None = None, force: bool = False) -> dict:
    if out.exists():
        if not force:
            raise SystemExit(f"{out} exists: a split is made once. Pass --force to replace it (the old one is kept).")
        out.rename(out.with_suffix(f".replaced-{dt.datetime.now():%Y%m%d%H%M%S}.json"))
    grouped = groups(manifest, overrides)
    assignment, reasons = assign(grouped, seed)
    frames = {fid: assignment[g] for g, ids in grouped.items() for fid in ids}
    counts = {k: sum(1 for v in frames.values() if v == k) for k in TARGETS}
    group_counts = {k: sum(1 for v in assignment.values() if v == k) for k in TARGETS}
    exploratory = group_counts["validation"] == 0 or group_counts["test"] == 0 or len(grouped) < 3
    result = {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "seed": seed,
        "targets": TARGETS,
        "counts": counts,
        "group_counts": group_counts,
        "exploratory": exploratory,
        "groups": {g: {"split": assignment[g], "frames": ids} for g, ids in sorted(grouped.items())},
        "frames": dict(sorted(frames.items())),
        "reasons": reasons,
        "dependence": "groups are acquisition sessions (date and film) with suspected rescans merged; "
                      "frames of one roll scanned on different days are only kept together if groups.json says so",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    return result


def check_isolation(split: dict) -> list[str]:
    """Problems with a split: a group whose frames are in more than one split."""
    problems = []
    for g, info in split["groups"].items():
        found = {split["frames"][f] for f in info["frames"]}
        if len(found) != 1:
            problems.append(f"{g} spans {sorted(found)}")
    return problems
