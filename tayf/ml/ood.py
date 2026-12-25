"""Out-of-distribution guard: is this signal like the training examples of the class the model named?

A classifier always names one of the classes it knows; a signal it never saw (GMSK when it only knows
GFSK) gets its closest sibling's name with a high score. The guard measures how far the signal's
windows lie from the training examples of the named class, in the same 22 features the model uses:

  - per class, a Gaussian fitted to the synthetic TRAIN windows (features standardized over all
    classes; covariance with Ledoit-Wolf shrinkage, stable with 22 correlated features);
  - window distance = Mahalanobis distance / the class's own 95th-percentile window distance
    (1.0 = the edge of the 95 % region of that class);
  - RELATIVE distance of a window = its distance to the named class / its distance to the closest
    OTHER class (< 1: the window is nearer the named class than to any other). Absolute distances do
    not work on real signals: every real recording sits 1.1-2.5x outside the synthetic classes (the
    synthetic-to-real gap moves it away from all classes alike), further than an unseen synthetic
    sibling. The ratio cancels that common shift; an unseen sibling lies between classes instead
    (step-3 evaluation: absolute limit kept 0 of 35 real answers, the ratio 38 of 39);
  - signal value = median over the signal's valid windows (one odd window does not decide);
  - threshold per class = 95th percentile of the signal value of the class's own TRAIN groups
    (20 windows sharing receiver conditions: the same unit the Inspector decides on). Fixed from
    training data only, never tuned on validation or real recordings.

A named class whose value is above its threshold is vetoed (Unknown, "unlike the trained examples":
not clearly nearer the named class than another one). Fitted per model: the open-set diagnostic model gets its own guard without the held-out
classes (otherwise the evaluation would cheat). Files: data/ml/models/<model>_ood.npz.
"""
from __future__ import annotations

import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..paths import ML_DIR
from .features import FEATURE_NAMES
from .train import CLASSIFIER_FEATURES

MODELS_DIR = ML_DIR / "models"
SYN_DIR = ML_DIR / "synthetic_v1"
WINDOW_Q = 0.95          # window distance is normalized by this quantile of the class's own train windows
GROUP_Q = 0.95           # threshold = this quantile of the class's train-group median distances
MIN_GROUP = 3            # train groups with fewer valid windows are skipped in calibration


def path_for(model_name: str) -> Path:
    return MODELS_DIR / f"{model_name}_ood.npz"


class OODGuard:
    def __init__(self, classes, features, mu0, sd0, loc, prec, wq, thr):
        self.classes = [str(c) for c in classes]
        self.features = list(features)
        self.cols = [FEATURE_NAMES.index(f) for f in self.features]
        self.mu0, self.sd0, self.loc, self.prec, self.wq, self.thr = mu0, sd0, loc, prec, wq, thr
        self._i = {c: i for i, c in enumerate(self.classes)}

    def window_distance(self, F: np.ndarray, cls: str) -> np.ndarray:
        """Normalized distance of each window (rows of F in FEATURE_NAMES order) to class `cls`."""
        i = self._i[cls]
        Z = (np.asarray(F, np.float64)[:, self.cols] - self.mu0) / self.sd0 - self.loc[i]
        return np.sqrt(np.einsum("ij,jk,ik->i", Z, self.prec[i], Z)) / self.wq[i]

    def relative(self, F: np.ndarray, cls: str, exclude=()) -> np.ndarray:
        """Per window: distance to `cls` / distance to the closest class not in {cls} | exclude."""
        others = [c for c in self.classes if c != cls and c not in exclude]
        d = self.window_distance(F, cls)
        if not others:
            return d
        o = np.min(np.stack([self.window_distance(F, c) for c in others], 1), 1)
        return d / np.maximum(o, 1e-9)

    def check(self, F: np.ndarray, cls: str, exclude=()) -> dict:
        """{'class', 'distance' (median relative distance over the windows), 'threshold', 'ok'} for
        valid windows F. exclude: classes left out of the comparison (the family check leaves out the
        family's other classes: being near a sibling is no objection to the family)."""
        if cls not in self._i or len(F) == 0:
            return {"class": cls, "distance": None, "threshold": None, "ok": True, "checked": False}
        d = float(np.median(self.relative(F, cls, exclude)))
        t = float(self.thr[self._i[cls]])
        return {"class": cls, "distance": round(d, 3), "threshold": round(t, 3), "ok": d <= t, "checked": True}

    def distances(self, F: np.ndarray, cls: str) -> dict:
        """Both distances of the valid windows F to `cls`, side by side; nothing is decided here.

        absolute  median over windows of d(cls) = Mahalanobis distance / the 95th percentile of the class's
                  own training windows. 1.0 is that percentile by construction, not a tuned limit. Answers "does it
                  look like the training data?". Real signals are often > 1 (synthetic-to-real gap).
        relative  median over windows of d(cls) / d(closest other class), and the limit check() uses.
                  Answers "is it clearly nearer this class than another?".
        per_class median absolute distance to every class.
        They can disagree both ways, so neither replaces the other. The decision uses the relative one (unchanged)."""
        if cls not in self._i or len(F) == 0:
            return {"class": cls, "available": False}
        d = {c: self.window_distance(F, c) for c in self.classes}
        med = {c: float(np.median(v)) for c, v in d.items()}
        others = sorted((c for c in self.classes if c != cls), key=med.get)
        chk = self.check(F, cls)
        return {"class": cls, "available": True, "windows": int(len(F)),
                "absolute": {"value": round(med[cls], 3), "reference": 1.0, "inside": med[cls] <= 1.0,
                             "windows_inside_pct": round(100 * float(np.mean(d[cls] <= 1.0)), 1), "used_for_decision": False},
                "relative": {"value": chk["distance"], "limit": chk["threshold"], "within_limit": chk["ok"],
                             "nearest_other": others[0] if others else None, "used_for_decision": True},
                "per_class": {c: round(v, 3) for c, v in sorted(med.items(), key=lambda kv: kv[1])}}

    def save(self, path: Path, meta: dict | None = None):
        np.savez(path, classes=np.array(self.classes), features=np.array(self.features), mu0=self.mu0, sd0=self.sd0,
                 loc=self.loc, prec=self.prec, wq=self.wq, thr=self.thr)
        path.with_suffix(".json").write_text(json.dumps({**(meta or {}), "classes": self.classes,
                                                         "thresholds": dict(zip(self.classes, map(float, self.thr)))}, indent=1))


def fit(windows_df, classes=None, features=None) -> OODGuard:
    """Fit on a features table (synthetic features.csv rows: 'label', 'group' + FEATURE_NAMES columns),
    train split only, valid windows only (as signal_level.valid_windows)."""
    from sklearn.covariance import LedoitWolf
    from . import signal_level as sl
    from .inspector_eval import _features
    features = list(features or CLASSIFIER_FEATURES)
    df = windows_df[windows_df["split"] == "train"]
    Fall = _features(df)
    keep = sl.valid_windows(Fall)
    df, Fall = df[keep], Fall[keep]
    classes = sorted(set(df["label"].astype(str))) if classes is None else [str(c) for c in classes]
    cols = [FEATURE_NAMES.index(f) for f in features]
    lab = df["label"].astype(str).to_numpy()
    X = Fall[:, cols].astype(np.float64)
    inc = np.isin(lab, classes)
    mu0, sd0 = X[inc].mean(0), X[inc].std(0) + 1e-9
    loc, prec, wq = [], [], []
    groups = df["group"].astype(str).to_numpy()
    for c in classes:
        Z = (X[lab == c] - mu0) / sd0
        lw = LedoitWolf().fit(Z)
        D = Z - lw.location_
        d = np.sqrt(np.einsum("ij,jk,ik->i", D, lw.precision_, D))
        loc.append(lw.location_); prec.append(lw.precision_); wq.append(float(np.quantile(d, WINDOW_Q)))
    g = OODGuard(classes, features, mu0, sd0, np.array(loc), np.array(prec), np.array(wq), np.full(len(classes), np.inf))
    Fk = Fall.astype(np.float64)
    for i, c in enumerate(classes):                      # thresholds from the class's own train groups
        m = lab == c
        r, gg = g.relative(Fk[m], c), groups[m]
        med = [np.median(r[gg == k]) for k in np.unique(gg) if (gg == k).sum() >= MIN_GROUP]
        g.thr[i] = float(np.quantile(med, GROUP_Q)) if med else np.inf
    return g


def build(model_name: str, classes, syn_dir: Path = SYN_DIR) -> OODGuard:
    """Fit the guard for a model (its own classes) from the synthetic training features and save it."""
    import pandas as pd
    g = fit(pd.read_csv(syn_dir / "features.csv"), classes)
    g.save(path_for(model_name), {"model": model_name, "trained_on": str(syn_dir), "split": "train",
                                  "window_q": WINDOW_Q, "group_q": GROUP_Q, "created": time.strftime("%Y-%m-%d %H:%M:%S")})
    load.cache_clear()
    return g


@lru_cache(maxsize=4)
def load(model_name: str) -> OODGuard | None:
    """The saved guard for a model, or None (then no distance check is made; the result says so)."""
    p = path_for(model_name)
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=False)
    return OODGuard(z["classes"], z["features"], z["mu0"], z["sd0"], z["loc"], z["prec"], z["wq"], z["thr"])
