"""The V0 / V1 comparison of notebook 10: counting rules, data used, and that production stays out of it."""
import pandas as pd
import pytest
import tayf  # noqa: F401
from tayf.ml import compare_v1 as c
from tayf.ml import classify

needs_data = pytest.mark.skipif(not all((p / "features.csv").exists() for p in c.SETS.values()), reason="datasets not on this PC")


def test_two_of_three_seeds_decide():
    assert c.majority(pd.Series(["right", "unknown", "right"])) == "right"
    assert c.majority(pd.Series(["right", "wrong", "right family"])) == "unknown"


def test_december_is_found_by_folder_name():
    R = pd.DataFrame([dict(sid=s, session=d, true="WBFM", version=v, outcome="right") for s, d in (("a", "26-12-2026-home"), ("b", "16-11-2026-home")) for v in ("V0", "V1") for _ in range(3)])
    assert c.paired(R).set_index("sid").december.to_dict() == {"a": True, "b": False}


@needs_data
def test_only_wbfm_differs_and_the_test_split_is_not_read():
    a, b = c.data("V0"), c.data("V1")
    assert "test" not in set(a.split) | set(b.split)
    assert a[a.label != "WBFM"].equals(b[b.label != "WBFM"]) and not a[a.label == "WBFM"].equals(b[b.label == "WBFM"])


def test_models_stay_away_from_the_app():
    assert c.OUT not in classify.MODEL_PATH.parents and classify.MODEL_NAME == "xgb_synthetic_v1"
