"""Back up everything about the recordings except the samples: SigMF headers, session.json, labels.csv and the
database (a consistent copy, also while Tayf runs), plus a SHA-512 of every raw sample file.

    python scripts/backup_metadata.py before_ids            # -> data/backups/before_ids_<time>/
    python scripts/backup_metadata.py --verify <folder>     # are the raw samples still the same? (names may differ)
"""
import hashlib
import json
import shutil
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from tayf.paths import DATA_DIR

ROOT = Path(DATA_DIR).resolve()
HOMES = ("sessions", "unsorted", "test-signals")


def sha(p: Path) -> dict:
    h = hashlib.sha512()
    with open(p, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return {"file": p.relative_to(ROOT).as_posix(), "bytes": p.stat().st_size, "sha512": h.hexdigest()}


def raw() -> list[dict]:
    files = [p for h in HOMES for p in sorted((ROOT / h).rglob("*.sigmf-data"))]
    with ThreadPoolExecutor(3) as ex:
        return list(ex.map(sha, files))


def main():
    if sys.argv[1] == "--verify":
        old = json.loads((Path(sys.argv[2]) / "raw_checksums.json").read_text())
        now = raw()
        a, b = sorted(x["sha512"] for x in old), sorted(x["sha512"] for x in now)
        print(f"{len(old)} raw files before, {len(now)} now: samples", "IDENTICAL" if a == b else "DIFFERENT")
        sys.exit(a != b)
    out = ROOT / "backups" / f"{sys.argv[1]}_{datetime.now():%Y-%m-%d_%H-%M-%S}"
    out.mkdir(parents=True)
    n = 0
    for h in HOMES:
        for p in (ROOT / h).rglob("*"):
            if p.is_file() and p.suffix != ".sigmf-data":
                q = out / p.relative_to(ROOT)
                q.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, q); n += 1
    if (ROOT / "current_session.json").exists():
        shutil.copy2(ROOT / "current_session.json", out)
    a, b = sqlite3.connect(f"file:{(ROOT / 'tayf.db').as_posix()}?mode=ro", uri=True), sqlite3.connect(out / "tayf.db")
    a.backup(b)
    ok = b.execute("PRAGMA integrity_check").fetchone()[0]
    b.close(); a.close()
    (out / "raw_checksums.json").write_text(json.dumps(raw(), indent=1))
    print(f"{out}: {n} metadata files, database {ok}")


main()
