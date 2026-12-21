"""Read only first frames, captions and controls. Row ordinals define benchmark seeds."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np
from PIL import Image

WIDTH, HEIGHT, FRAMES, FPS = 704, 384, 124, 24
SOURCE = (1344, 768)


@dataclass(frozen=True)
class Case:
    index: int
    clip_id: str
    root: Path
    caption: str
    bench: bool
    demo: bool = False

    def noise_seed(self, seed):
        return seed + 700000 + self.index


def select(root, *, indices=None, ids=None, start=0, limit=None, all_cases=False):
    root = Path(root)
    demo = (root / "cases.jsonl").is_file()
    bench = not demo and (root / "manifest.jsonl").is_file()
    path = root / ("cases.jsonl" if demo else "manifest.jsonl" if bench else "captions.jsonl")
    if demo and (indices or start or limit is not None):
        raise ValueError("Select demos by ID")
    if not path.is_file():
        raise FileNotFoundError(f"Expected cases.jsonl, manifest.jsonl or captions.jsonl in {root}")
    if sum(map(bool, (indices, ids, all_cases, limit is not None))) > 1 or (
        start and (indices or ids)
    ):
        raise ValueError("Choose indices, IDs, or a range")
    if min([start, *(indices or [])]) < 0 or (limit is not None and limit < 1):
        raise ValueError("Indices are zero-based and --limit must be positive")
    requested = indices or ids
    if requested and len(set(requested)) != len(requested):
        raise ValueError("Duplicate selection")
    wanted = set(requested or [])
    found = set()
    stop = None if requested or all_cases or demo else start + (limit or 1)
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            if stop is not None and i >= stop:
                break
            if i < start or (indices and i not in wanted):
                continue
            row = json.loads(line)
            key = row["id" if bench or demo else "clip_id"]
            if ids and key not in wanted:
                continue
            if not re.fullmatch(r"[a-z0-9_]+" if demo else "[0-9a-f]{32}", key):
                raise ValueError(f"Invalid clip ID at row {i}")
            if not isinstance(row["caption"], str) or not row["caption"].strip():
                raise ValueError(f"Missing caption at row {i}")
            found.add(key if ids else i)
            yield Case(i, key, root, row["caption"], bench, demo)
            if wanted and found == wanted:
                break
    if wanted - found:
        raise ValueError(f"Unknown IDs or indices: {sorted(wanted - found)}")
    if not found:
        raise ValueError("Empty selection")


def first_frame(case):
    if case.demo:
        with Image.open(case.root / "frames" / f"{case.clip_id}.png") as im:
            if im.size != (WIDTH, HEIGHT):
                raise ValueError(f"Bad demo frame geometry for {case.clip_id}")
            return im.convert("RGB")
    stem = case.root / "media" / case.clip_id
    if case.bench:
        with Image.open(stem.with_suffix(".png")) as im:
            image = im.convert("RGB")
    else:
        with av.open(str(stem.with_suffix(".mp4"))) as f:
            image = next(f.decode(video=0)).to_image()
    if image.size != SOURCE:
        raise ValueError(f"{case.clip_id}: expected {SOURCE}, got {image.size}")
    return image.resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)


def tracks(case, seed, points):
    rng = np.random.default_rng([seed, case.index])
    path = case.root / ("drags" if case.bench else "tracks") / (case.clip_id + ".npz")
    with np.load(path, allow_pickle=False) as data:
        if case.demo:
            if points is not None:
                raise ValueError("Demo examples have fixed point selections")
            xy, valid, colors = data["tracks_xy"], data["valid"], data["color_ids"]
            if (
                colors.ndim != 1
                or colors.dtype.kind not in "iu"
                or len(np.unique(colors)) != len(colors)
            ):
                raise ValueError(f"Invalid color IDs for {case.clip_id}")
        elif case.bench:
            xy = np.concatenate([data["object_xy"], data["lattice_xy"]], axis=1)
            xy = xy * (np.array(SOURCE, dtype=np.float32) - 1)
            valid = np.concatenate([data["object_ok"], data["lattice_ok"]], axis=1)
            colors = rng.permutation(16384)[: xy.shape[1]]
        else:
            mask = data["valid"]
            eligible = np.flatnonzero(mask[0])
            if points is not None and not 1 <= points <= len(eligible):
                raise ValueError(
                    f"{case.clip_id}: requested {points} points, available {len(eligible)}"
                )
            n = points if points is not None else min(1500, len(eligible))
            subset = rng.choice(eligible, n, replace=False)
            xy = data["tracks_xy"][:, subset]
            valid = mask[:, subset]
            colors = rng.choice(16384, n, replace=False)
    if xy.shape != (FRAMES, len(colors), 2) or valid.shape != xy.shape[:2] or not len(colors):
        raise ValueError(f"Bad trajectory shape for {case.clip_id}")
    if valid.dtype != np.bool_ or not valid[0].all() or not np.isfinite(xy[valid]).all():
        raise ValueError(f"Invalid trajectory observations for {case.clip_id}")
    if case.demo:
        return np.ascontiguousarray(xy, dtype=np.float32), np.ascontiguousarray(valid), colors
    scale = np.array([WIDTH / SOURCE[0], HEIGHT / SOURCE[1]], np.float32)
    resized = (xy.astype(np.float32) + 0.5) * scale - 0.5
    return np.ascontiguousarray(resized), np.ascontiguousarray(valid), colors
