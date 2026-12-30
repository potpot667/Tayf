"""Experiment 14: the frozen candidate stays what it was, and 8PSK never leaks into the app."""
import hashlib
from pathlib import Path

import pytest

import tayf  # noqa: F401
from tayf.ml import labels

ROOT = Path(tayf.__file__).parent.parent
SUMS = ROOT / "data/ml/candidate_v1/checksums.sha"


def test_the_app_does_not_know_8psk():
    assert labels.mod_family("8PSK") is None


@pytest.mark.skipif(not SUMS.exists(), reason="frozen candidate not on this machine")
def test_the_frozen_candidate_is_unchanged():
    for line in SUMS.read_text().splitlines():
        s, p = line.split("  "); assert hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == s, p
