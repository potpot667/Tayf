"""Phase 4 model benchmark: several classifiers on the same features and the same group split.

Rules (notebook 07):
  - every model sees the same CLASSIFIER_FEATURES (22, no airtime) and the dataset's own
    per-group split; tuning = fit on 'train', score on 'val' (macro F1); the 'test' split is
    never touched here (it stays for the final report);
  - every model is wrapped in Encoded so it takes and returns the class NAMES and exposes
    predict_proba (the Unknown decision uses the top probability);
  - open-set check: refit without some classes, then ask whether their examples get LOW
    confidence (that is what "Unknown" relies on).
"""
from __future__ import annotations

import time

import numpy as np

from .train import CLASSIFIER_FEATURES

HELD_OUT_CLASSES = ["GMSK", "16QAM", "NBFM"]     # each has a close sibling (GFSK, QPSK, WBFM): the hard open-set case


class Encoded:
    """Wrap any sklearn-style classifier: string labels in/out, optional feature scaling."""

    def __init__(self, est, scale: bool = False):
        self.est, self.scale = est, scale

    def fit(self, X, y, **fit_kw):
        from sklearn.preprocessing import StandardScaler
        self.classes_ = np.array(sorted(set(y)))
        self._idx = {c: i for i, c in enumerate(self.classes_)}
        self.scaler = StandardScaler().fit(X) if self.scale else None
        Xs = self.scaler.transform(X) if self.scale else X
        self.est.fit(Xs, np.array([self._idx[c] for c in y]), **fit_kw)
        return self

    def _x(self, X):
        return self.scaler.transform(X) if self.scaler is not None else X

    def predict_proba(self, X):
        return self.est.predict_proba(self._x(X))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), 1)]


def _rf(p):
    from sklearn.ensemble import RandomForestClassifier
    return Encoded(RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=0, **p))


def _et(p):
    from sklearn.ensemble import ExtraTreesClassifier
    return Encoded(ExtraTreesClassifier(n_estimators=400, class_weight="balanced", n_jobs=-1, random_state=0, **p))


def _xgb(p):
    from xgboost import XGBClassifier
    return Encoded(XGBClassifier(n_estimators=600, tree_method="hist", subsample=0.8, colsample_bytree=0.8,
                                 n_jobs=-1, random_state=0, verbosity=0, **p))


def _hgb(p):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return Encoded(HistGradientBoostingClassifier(max_iter=500, early_stopping=True, validation_fraction=0.1,
                                                  n_iter_no_change=20, random_state=0, **p))


def _svm(p):
    from sklearn.svm import SVC
    return Encoded(SVC(kernel="rbf", gamma="scale", probability=True, class_weight="balanced", random_state=0, **p), scale=True)


def _mlp(p):
    from sklearn.neural_network import MLPClassifier
    return Encoded(MLPClassifier(max_iter=400, early_stopping=True, n_iter_no_change=15, random_state=0, **p), scale=True)


def _lr(p):
    from sklearn.linear_model import LogisticRegression
    return Encoded(LogisticRegression(max_iter=3000, class_weight="balanced", **p), scale=True)


# name -> (factory, grid). Grids are small on purpose: a quick, fair comparison, not a tuning contest.
CANDIDATES = {
    "Random Forest": (_rf, [{"max_features": mf, "min_samples_leaf": l} for mf in ("sqrt", 0.5) for l in (1, 2, 5)]),
    "Extra Trees": (_et, [{"max_features": mf, "min_samples_leaf": l} for mf in ("sqrt", 0.5) for l in (1, 2, 5)]),
    "XGBoost": (_xgb, [{"max_depth": d, "learning_rate": lr} for d in (4, 6, 8) for lr in (0.05, 0.1)]),
    "HistGradientBoosting": (_hgb, [{"learning_rate": lr, "max_leaf_nodes": n} for lr in (0.05, 0.1) for n in (31, 63)]),
    "SVM (RBF)": (_svm, [{"C": c} for c in (3.0, 10.0, 30.0)]),
    "MLP": (_mlp, [{"hidden_layer_sizes": h, "alpha": a} for h in ((128, 64), (256, 128)) for a in (1e-4, 1e-3)]),
    "Logistic regression": (_lr, [{"C": c} for c in (1.0, 10.0)]),
}


def split(df, name: str, features=None, classes=None):
    if name == "test":
        raise ValueError("the test split is kept for the final report: not used in model selection")
    d = df[df["split"] == name]
    if classes is not None:
        d = d[d["label"].isin(classes)]
    return d[features or CLASSIFIER_FEATURES].to_numpy(np.float32), d["label"].astype(str).to_numpy(), d


def tune(df, name: str, features=None, progress=print):
    """Fit every grid point on train, score macro F1 on val. Returns (best model, best params, table)."""
    from sklearn.metrics import f1_score
    make, grid = CANDIDATES[name]
    Xtr, ytr, _ = split(df, "train", features)
    Xva, yva, _ = split(df, "val", features)
    rows, best = [], (None, None, -1.0)
    for p in grid:
        t0 = time.time()
        m = make(p).fit(Xtr, ytr)
        f1 = f1_score(yva, m.predict(Xva), average="macro")
        rows.append({"model": name, **{k: str(v) for k, v in p.items()}, "val macro F1": round(f1, 4), "fit s": round(time.time() - t0, 1)})
        if progress:
            progress(f"  {name} {p}: F1 {f1:.4f} ({time.time() - t0:.0f} s)")
        if f1 > best[2]:
            best = (m, p, f1)
    return best[0], best[1], rows


def ece(conf: np.ndarray, correct: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error: average |confidence - accuracy| over confidence bins (0 = perfect)."""
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(e)


def reliability(conf: np.ndarray, correct: np.ndarray, bins: int = 10):
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            out.append({"confidence": float(conf[m].mean()), "accuracy": float(correct[m].mean()), "n": int(m.sum())})
    return out


def evaluate(model, X, y, snr=None, unknown_at: float = 0.6) -> dict:
    from sklearn.metrics import f1_score, log_loss
    P = model.predict_proba(X)
    pred = model.classes_[P.argmax(1)]
    conf = P.max(1)
    ok = pred == y
    keep = conf >= unknown_at
    onehot = (model.classes_[None, :] == y[:, None]).astype(float)
    return {"pred": pred, "conf": conf, "correct": ok, "acc": float(ok.mean()),
            "macro_f1": float(f1_score(y, pred, average="macro")),
            "ece": ece(conf, ok), "brier": float(np.mean(np.sum((P - onehot) ** 2, 1))),
            "log_loss": float(log_loss(y, np.clip(P, 1e-6, 1), labels=list(model.classes_))),
            "answered": float(keep.mean()), "acc_answered": float(ok[keep].mean()) if keep.any() else np.nan,
            "wrong_answered": float((~ok & keep).mean())}


def open_set(df, name: str, params: dict, held=HELD_OUT_CLASSES, features=None, accept_known: float = 0.9) -> dict:
    """Refit without `held` classes; their val examples should get LOW top confidence.
    Reports AUROC (known vs held-out by confidence) and the share of held-out examples rejected
    at the threshold that still accepts `accept_known` of the known val examples."""
    from sklearn.metrics import roc_auc_score
    known = [c for c in sorted(set(df["label"].astype(str))) if c not in held]
    Xtr, ytr, _ = split(df, "train", features, known)
    m = CANDIDATES[name][0](params).fit(Xtr, ytr)
    Xk, yk, dk = split(df, "val", features, known)
    Xu, yu, du = split(df, "val", features, held)
    ck, cu = m.predict_proba(Xk).max(1), m.predict_proba(Xu).max(1)
    hi_k, hi_u = (dk["snr_db"].fillna(99) >= 10).to_numpy(), (du["snr_db"].fillna(99) >= 10).to_numpy()
    t = float(np.quantile(ck, 1 - accept_known))
    auroc = roc_auc_score(np.r_[np.zeros(len(cu)), np.ones(len(ck))], np.r_[cu, ck])
    auroc_hi = roc_auc_score(np.r_[np.zeros(hi_u.sum()), np.ones(hi_k.sum())], np.r_[cu[hi_u], ck[hi_k]])
    pred_u = m.classes_[m.predict_proba(Xu).argmax(1)]
    return {"auroc": float(auroc), "auroc_snr10": float(auroc_hi), "threshold": t,
            "rejected_heldout": float(np.mean(cu < t)), "rejected_heldout_at_0.6": float(np.mean(cu < 0.6)),
            "rejected_known_at_0.6": float(np.mean(ck < 0.6)),
            "heldout_called": {c: dict(zip(*np.unique(pred_u[yu == c], return_counts=True))) for c in held},
            "conf_known": ck, "conf_heldout": cu}


def speed(model, X, repeats: int = 30) -> dict:
    """Model-only inference time (features already computed): one example, and a batch."""
    one = X[:1]
    est = model.est
    jobs = getattr(est, "n_jobs", None)
    if jobs is not None:                          # one example: one thread (starting 16 threads costs ~100 ms)
        est.set_params(n_jobs=1)
    model.predict_proba(one)
    t = []
    for _ in range(repeats):
        t0 = time.perf_counter(); model.predict_proba(one); t.append(time.perf_counter() - t0)
    if jobs is not None:
        est.set_params(n_jobs=jobs)
    t0 = time.perf_counter(); model.predict_proba(X); tb = time.perf_counter() - t0
    return {"single_ms": float(np.median(t) * 1e3), "batch_us_per_example": float(tb / len(X) * 1e6)}


def counterfactual(per_class: int = 60, snr=(10.0, 30.0), seed: int = 10_000_000):
    """Features of fresh examples with burstiness forced off and on (the airtime test of notebook 05)."""
    import pandas as pd

    from .features import FEATURE_NAMES, extract_many
    from .labels import MOD_CLASSES
    from .synth import make_example
    rows, X = [], []
    for cond in (False, True):
        for ci, lab in enumerate(c for c in MOD_CLASSES if c != "Noise"):
            for s in range(per_class):
                rng = np.random.default_rng(seed + 1000 * ci + s + (500 if cond else 0))
                y, m = make_example(lab, rng, snr_db=float(rng.uniform(*snr)), force_bursty=cond)
                X.append(y)
                rows.append({"label": lab, "condition": "forced bursty" if cond else "forced continuous", "fs_hz": m["fs_hz"]})
    cf = pd.DataFrame(rows)
    return pd.concat([cf, pd.DataFrame(extract_many(np.array(X), cf["fs_hz"].to_numpy()), columns=FEATURE_NAMES)], axis=1)
