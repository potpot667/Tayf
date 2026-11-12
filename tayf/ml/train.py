"""Train and evaluate modulation classifiers on a features table (tayf.ml.dataset.load_features).

The split is the dataset's own per-group split column (train / val / test), never a random
per-example split, so examples generated together (or cut from one recording) never sit on
both sides.
"""
from __future__ import annotations

import numpy as np

from .features import FEATURE_NAMES

# Features minus those that mostly encode the GENERATOR's choices rather than the modulation:
# airtime (the generator decides per class how often a signal is bursty; notebook 05 section 6b
# shows the forest misreads bursty analog FM/AM with it and not without it).
SHORTCUT_FEATURES = ["airtime"]
CLASSIFIER_FEATURES = [f for f in FEATURE_NAMES if f not in SHORTCUT_FEATURES]


def xy(df, split: str | None = None, features: list[str] | None = None):
    """(X, y, rows) for one split (None = all rows)."""
    d = df if split is None else df[df["split"] == split]
    cols = features or CLASSIFIER_FEATURES
    return d[cols].to_numpy(np.float32), d["label"].to_numpy(), d


def train_rf(df, features: list[str] | None = None, seed: int = 0, **kw):
    """Random Forest on the train split. Defaults: the 22 CLASSIFIER_FEATURES (no airtime; decided
    2026-11-12, notebook 05 section 6b), 300 trees, balanced classes, min 2 per leaf."""
    from sklearn.ensemble import RandomForestClassifier
    X, y, _ = xy(df, "train", features)
    p = dict(n_estimators=300, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=seed)
    p.update(kw)
    return RandomForestClassifier(**p).fit(X, y)


def evaluate(model, df, split: str = "val", features: list[str] | None = None) -> dict:
    """Accuracy, per-class accuracy (recall), confusion matrix (rows = true, row-normalised) and
    accuracy per SNR bin (noise examples have no SNR and are left out of that curve)."""
    from sklearn.metrics import confusion_matrix
    X, y, rows = xy(df, split, features)
    pred = model.predict(X)
    proba = model.predict_proba(X)
    classes = list(model.classes_)
    cm = confusion_matrix(y, pred, labels=classes).astype(float)
    cm_norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    per_class = {c: float(cm_norm[i, i]) for i, c in enumerate(classes)}
    snr = rows["snr_db"].to_numpy(float)
    edges = np.arange(-5, 31, 5)
    by_snr = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (snr >= lo) & (snr < hi)
        by_snr.append({"snr_lo": float(lo), "snr_hi": float(hi), "n": int(m.sum()),
                       "acc": float(np.mean(pred[m] == y[m])) if m.any() else np.nan})
    return {"split": split, "acc": float(np.mean(pred == y)), "classes": classes, "per_class": per_class,
            "cm": cm, "cm_norm": cm_norm, "by_snr": by_snr, "y": y, "pred": pred,
            "confidence": proba.max(1), "snr": snr}

