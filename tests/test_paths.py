"""The data folder must not depend on the folder a command is started from (bug 2026-11-16)."""
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


def test_data_dir_is_the_project_folder_from_any_working_directory(tmp_path):
    code = ("import tayf; from tayf.paths import DATA_DIR; from tayf.receiver.profile import PROFILE_DIR; "
            "from tayf.store.layout import DEFAULT; print(DATA_DIR); print(PROFILE_DIR); print(DEFAULT.sessions)")
    out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, check=True,
                         env={k: v for k, v in __import__("os").environ.items() if k != "TAYF_DATA"}).stdout.split("\n")
    assert Path(out[0]) == PROJECT / "data"
    assert Path(out[1]).is_relative_to(PROJECT / "data") and Path(out[2]).is_relative_to(PROJECT / "data")


def test_tayf_data_environment_variable_overrides(tmp_path):
    code = "import tayf; from tayf.paths import DATA_DIR; print(DATA_DIR)"
    env = dict(__import__("os").environ, TAYF_DATA=str(tmp_path / "elsewhere"))
    out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, check=True, env=env).stdout
    assert Path(out.strip()) == (tmp_path / "elsewhere").resolve()
