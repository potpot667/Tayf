"""Where Tayf keeps its data, independent of the folder a command is started from.

DATA_DIR = $TAYF_DATA if set, else <project>/data (the folder next to pyproject.toml; the
package is installed editable, so this is the repository). Before 2026-11-16 the default was
the relative path "data", so starting `python -m tayf serve` from another folder (e.g. the
Radioconda prompt's home folder) silently created a second, empty data folder there: new
database, no receiver profile, recordings in the wrong place.
"""
from __future__ import annotations

import os
from pathlib import Path

_PROJECT = Path(__file__).resolve().parents[1]


def _data_dir() -> Path:
    env = os.environ.get("TAYF_DATA")
    if env:
        return Path(env).expanduser().resolve()
    if (_PROJECT / "pyproject.toml").exists():
        return _PROJECT / "data"
    return Path("data").resolve()          # installed as a normal package: fall back to the current folder


DATA_DIR = _data_dir()
RECORDINGS_DIR = DATA_DIR / "recordings"
OBSERVATIONS_DIR = DATA_DIR / "observations"
RECEIVER_DIR = DATA_DIR / "receiver"
ML_DIR = DATA_DIR / "ml"
REAL_DIR = DATA_DIR / "real"
