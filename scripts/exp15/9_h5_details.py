"""Every per-signal detail of the generator files -> <g>_details.csv, read back and compared (torchsig environment)."""
import csv, sys, h5py, numpy as np
for g in ("gr", "ts"):
    h = h5py.File(f"data/ml/exp12/outside/{g}_long.h5", "r"); m = h["meta"] if "meta" in h else h; K = [k for k in m if isinstance(m[k], h5py.Dataset) and m[k].ndim == 1]
    C = [[v.decode() if isinstance(v, bytes) else repr(v.item()) if hasattr(v, "item") else str(v) for v in m[k][:]] for k in K]; p = f"data/ml/exp12/outside/{g}_details.csv"
    with open(p, "w", newline="", encoding="utf8") as f: w = csv.writer(f); w.writerow(K); w.writerows(zip(*C))
    R = list(csv.reader(open(p, newline="", encoding="utf8"))); assert R[0] == K and [list(c) for c in zip(*R[1:])] == C; print(g, len(K), "fields", len(R) - 1, "signals; other groups:", [k for k in h], dict(h.attrs) and list(h.attrs))
    import json; q = f"data/ml/exp12/outside/{g}_recipe.json"; A = {k: v.decode() if isinstance(v, bytes) else v.tolist() if hasattr(v, "tolist") else v for k, v in h.attrs.items()}
    json.dump(A, open(q, "w", encoding="utf8"), indent=1, default=str); print(q, len(json.load(open(q, encoding="utf8"))), "settings, seed", A["seed"])
