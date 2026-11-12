"""Build, store and load datasets.

Layout (one folder per dataset, e.g. data/ml/synthetic_v1/):
  index.jsonl          one line of metadata per example (tayf.ml.spec.ExampleMeta)
  iq_<label>.npy       (n, SNIPPET_LEN, 2) float16, each example scaled to unit RMS
  info.json            how it was made (version, seeds, counts, generator settings)
"""
from __future__ import annotations

import json
import time
import zlib
from pathlib import Path

import numpy as np

from .labels import MOD_CLASSES
from .spec import DATASET_VERSION, SNIPPET_LEN, SYNTH_GROUP_SIZE, ExampleMeta, split_of
from .synth import GENERATORS, group_impairments, make_example


def _seed(base: int, label: str, i: int) -> int:
    return (base * 1_000_003 + zlib.crc32(label.encode()) * 7919 + i) % (2 ** 32)


def generate_synthetic(out_dir: str | Path, per_class: int = 2000, seed: int = 0,
                       classes: list[str] | None = None, progress=print) -> dict:
    """Generate per_class examples of every class (reproducible from `seed`)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    classes = classes or [c for c in MOD_CLASSES if c in GENERATORS]
    t0 = time.time()
    counts = {}
    with open(out / "index.jsonl", "w", encoding="utf-8") as idx:
        for label in classes:
            arr = np.zeros((per_class, SNIPPET_LEN, 2), np.float16)
            imp = None
            for i in range(per_class):
                group = f"syn-{label}-{i // SYNTH_GROUP_SIZE:03d}"
                if i % SYNTH_GROUP_SIZE == 0:        # a new "session": new receiver conditions
                    imp = group_impairments(np.random.default_rng(_seed(seed, group, 0)))
                s = _seed(seed, label, i)
                y, m = make_example(label, np.random.default_rng(s), imp=imp)
                y = y / np.sqrt(np.mean(np.abs(y) ** 2) + 1e-30)
                arr[i, :, 0], arr[i, :, 1] = y.real, y.imag
                meta = ExampleMeta(id=f"syn-{label}-{i:05d}", source="synthetic", label=label, group=group,
                                   split=split_of(group), seed=s, **{k: m[k] for k in
                                   ("fs_hz", "n", "snr_db", "obw_hz", "level_dbfs", "airtime", "params", "impairments")})
                idx.write(json.dumps(meta.to_dict()) + "\n")
            np.save(out / f"iq_{label}.npy", arr)
            counts[label] = per_class
            progress(f"{label:6s} {per_class} examples ({time.time() - t0:.0f} s)")
    info = {"dataset_version": DATASET_VERSION, "source": "synthetic", "seed": seed, "per_class": per_class,
            "snippet_len": SNIPPET_LEN, "group_size": SYNTH_GROUP_SIZE, "counts": counts,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "seconds": round(time.time() - t0, 1)}
    (out / "info.json").write_text(json.dumps(info, indent=2))
    return info


def load(folder: str | Path, split: str | None = None, labels: list[str] | None = None):
    """(I/Q complex64 array (n, SNIPPET_LEN), list of metadata dicts), optionally filtered."""
    folder = Path(folder)
    metas = [json.loads(l) for l in open(folder / "index.jsonl", encoding="utf-8")]
    by_label: dict[str, list[int]] = {}
    for i, m in enumerate(metas):
        by_label.setdefault(m["label"], []).append(i)
    xs, keep = [], []
    for label, rows in by_label.items():
        if labels and label not in labels:
            continue
        arr = np.load(folder / f"iq_{label}.npy", mmap_mode="r")
        for j, i in enumerate(rows):
            if split and metas[i]["split"] != split:
                continue
            keep.append(metas[i])
            xs.append(arr[j, :, 0].astype(np.float32) + 1j * arr[j, :, 1].astype(np.float32))
    return (np.array(xs, np.complex64) if xs else np.zeros((0, SNIPPET_LEN), np.complex64)), keep


FEATURES_FILE = "features.csv"
META_COLUMNS = ["id", "label", "group", "split", "snr_db", "fs_hz", "obw_hz", "airtime"]


def extract_features(folder: str | Path, workers: int | None = None, progress=print) -> Path:
    """Run the shared feature extractor (tayf.ml.features) on every example of a dataset and
    write <folder>/features.csv: one row per example, the metadata columns META_COLUMNS
    (same order as index.jsonl) followed by one column per feature."""
    import csv
    import time

    from .features import FEATURE_NAMES, extract_many

    folder = Path(folder)
    x, metas = load(folder)
    t0 = time.time()
    feats = extract_many(x, [m["fs_hz"] for m in metas], workers=workers,
                         progress=(lambda d, n: progress(f"  features {d}/{n}")) if progress else None)
    out = folder / FEATURES_FILE
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(META_COLUMNS + FEATURE_NAMES)
        for m, row in zip(metas, feats):
            w.writerow([m.get(c) for c in META_COLUMNS] + [f"{v:.6g}" for v in row])
    if progress:
        progress(f"{len(metas)} examples, {len(FEATURE_NAMES)} features, {time.time() - t0:.0f} s -> {out}")
    return out


def load_features(folder: str | Path):
    """The features table as a pandas DataFrame (metadata columns + feature columns)."""
    import pandas as pd
    return pd.read_csv(Path(folder) / FEATURES_FILE)
