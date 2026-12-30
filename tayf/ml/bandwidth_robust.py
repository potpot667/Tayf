"""Experiment 12.1, robustness of the width: wrong readings, and classes the model never saw. Test code: production never imports it.

    python -m tayf.ml.bandwidth_robust errors V0 V1      # every width multiplied by 0.5 ... 2, answers of A, B, C again
    python -m tayf.ml.bandwidth_robust unseen V0 V1      # models without GMSK, 16QAM, NBFM: how often is such a signal named?
"""
import sys
import time

import numpy as np
import pandas as pd

from . import bandwidth_eval as bw, compare_v1 as c, compare_v2 as c2, decision_eval as de, feature_eval as fe

FACTORS = (.5, .7, .85, 1., 1.2, 1.4, 2.)
HELD = ("GMSK", "16QAM", "NBFM")


def scaled(T, k): return T.assign(obw_m=T.obw_m * k, **{bw.BW: T[bw.BW] + np.log10(k)})


def groups_of(v): d = bw.data23(c.SETS[v]); return d[d.split == "val"].assign(kind=lambda q: q.label, sid=lambda q: q.group)


def errors(versions):
    W = bw.real_obw(de.windows(), "real"); W["kind"] = W.sid.map(fe.real_signals().set_index("sid").label); O = c2.outside_signals(); R = []
    for v in versions:
        f = bw.OUT / f"errors_{v}.csv"
        if f.exists(): continue
        R = []
        for a in "AB":
            for s in c.SEEDS:
                M = bw.fit(c.SETS[v], a, s)
                for name, T in (("real", W), ("own validation", groups_of(v)), ("other software", O)):
                    for k in FACTORS: R.append(c2.answers(M, scaled(T, k), "sid", "kind").assign(version=v, approach=a, seed=s, set=name, factor=k))
                print(v, a, s, flush=True)
        pd.concat(R).to_csv(f, index=False)


def unseen(versions):
    O = c2.outside_signals()
    for v in versions:
        f = bw.OUT / f"unseen_{v}.csv"
        if f.exists(): continue
        R = []
        for a in "AB":
            for s in c.SEEDS:
                M = bw.fit(c.SETS[v], a, s, HELD)
                for name, T in (("own validation", groups_of(v)), ("other software", O)): R.append(c2.answers(M, T[T.kind.isin(HELD)], "sid", "kind").assign(version=v, approach=a, seed=s, set=name))
                print(v, a, s, "unseen", flush=True)
        pd.concat(R).to_csv(f, index=False)


if __name__ == "__main__":
    t = time.time(); dict(errors=errors, unseen=unseen)[sys.argv[1]](sys.argv[2:]); print(f"{time.time() - t:.0f} s")
