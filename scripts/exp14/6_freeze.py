"""Notebook 14, step 6: store the chosen version so that nothing can change before the new recording day. python 6_freeze.py"""
import hashlib, importlib, json, shutil, sys; sys.path.insert(0, "scripts/exp14")
from pathlib import Path
import joblib, numpy as np, pandas as pd, tayf, sklearn, xgboost
from tayf.ml import candidate as k, compare_v1 as c, neural_data as nd
m4 = importlib.import_module("4_teach_8psk"); F = Path("data/ml/candidate_v1"); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert not F.exists(), "already frozen"; (F / "code").mkdir(parents=True); J = []
for s in c.SEEDS: j = joblib.load(nd.OUT / f"psk13_{s}.pkl")["judge"]; j.g.thr = j.limits; joblib.dump(j, F / f"model_seed{s}.joblib"); J.append(j)
CODE = [*(f"tayf/ml/{n}.py" for n in ("candidate", "chirp_eval", "feature_lab", "feature_eval", "bandwidth_eval", "decision_eval", "dataset_v2", "signal_level", "ood", "classify", "labels", "features")), "tayf/dsp/inspect.py", "tayf/dsp/preprocess.py", "tayf/dsp/verify.py", "scripts/exp14/4_teach_8psk.py"]
for p in CODE: shutil.copy2(p, F / "code" / p.replace("/", "__"))
info = dict(name="candidate v1: V2e, 25 features, 13 classes (8PSK added)", frozen="2026-12-28", classes=[str(x) for x in J[0].classes], features=k.F25, limits=dict(zip(map(str, J[0].classes), np.round(J[0].limits, 4).tolist())), answer="at least 2 of the 3 seeds agree", chain="Inspector -> cut 4 x width (carrier floor 8 kHz) -> up to 32 windows -> XGBoost -> vote 0.6 / 0.6 / 3 windows -> distance check, whole-signal limits -> family -> FM named by the Inspector's width (30 kHz) -> chirp check outranks",
            options=dict(limits="signals", rule="obw", chirp=True), family_added="8PSK in PSK/QAM", five_tests=pd.read_csv(nd.OUT / "five_tests.csv").astype(str).to_dict("records"), versions=dict(python=sys.version.split()[0], numpy=np.__version__, sklearn=sklearn.__version__, xgboost=xgboost.__version__))
(F / "info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
q = {n: pd.read_csv(k.TAB / f"{n}.csv") for n in ("real",)}; A = pd.concat([joblib.load(F / f"model_seed{s}.joblib") .answers(joblib.load(F / f"model_seed{s}.joblib").ready(q["real"]), **info["options"]).assign(seed=s) for s in c.SEEDS]); B = pd.concat([joblib.load(nd.OUT / f"psk13_{s}.pkl")["A"]["real"] for s in c.SEEDS]); assert (A.final.to_numpy() == B.final.to_numpy()).all(), "frozen files answer differently"
A[["id", "true", "final", "status", "seed"]].to_csv(F / "answers_on_the_98_known_signals.csv", index=False); files = sorted(p for p in F.rglob("*") if p.is_file()); (F / "checksums.sha").write_text("".join(f"{sha(p)}  {p.as_posix()}\n" for p in files), newline="\n"); print(len(files), "files frozen; answers identical on", A.id.nunique(), "known signals")
