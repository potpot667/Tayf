"""Which narrow-FM recipe? V0's, V1b's handheld radio, or the mixture of both kinds (waveforms_v2). Same small models as generator_eval; only the NBFM examples differ."""
import numpy as np, pandas as pd, tayf
from tayf.ml import generator_eval as g, bandwidth_eval as bw
from tayf.ml.train import CLASSIFIER_FEATURES as CF
S = g.sources(); V = {"V0": pd.read_csv(g.c2.c.SETS["V0"] / "features.csv"), "handheld (V1b)": pd.read_csv(g.c2.c.SETS["V1b"] / "features.csv")}; R = []
for name in ("V0", "handheld (V1b)", "mixture"):
    d = S["ours"]
    if name != "mixture":
        n = V[name]; n = n[(n.label == "NBFM") & (n.snr_est_db >= 6)].sample(g.PER, random_state=0).assign(kind="NBFM"); d = pd.concat([d[d.kind != "NBFM"], n])
    for seed in (0, 1, 2):
        m = g.learn(d, seed)
        for t in ("GNU Radio", "TorchSig"):
            p = m.predict(S[t][CF].to_numpy(np.float32)); k = S[t].kind.to_numpy(); R.append(dict(recipe=name, test=t, NBFM_found=100 * np.mean(p[k == "NBFM"] == "NBFM"), others_called_NBFM=100 * np.mean(p[k != "NBFM"] == "NBFM"), others_right=100 * np.mean(p[k != "NBFM"] == k[k != "NBFM"])))
R = pd.DataFrame(R); R.to_csv(g.OUT / "nbfm.csv", index=False); print(R.groupby(["recipe", "test"]).mean().round(1).to_string())
