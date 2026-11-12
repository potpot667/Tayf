"""Dataset conventions shared by synthetic, real and public data.

ONE EXAMPLE
  - SNIPPET_LEN complex samples of the signal's OWN CHANNEL: shifted to 0 Hz and sampled at
    about 3-8x its occupied bandwidth (the Signal Inspector's channelizer produces exactly
    this from a live/recorded capture, so real examples are cut the same way).
  - stored normalised to unit RMS (float16 I and Q); the original level is kept in the
    metadata (level_dbfs), so features must not depend on absolute scale.

SNR (in-band)
  snr_db = 10 log10( P_on / N_obw )
    P_on  = the signal's power WHILE TRANSMITTING (bursty signals: during their bursts)
    N_obw = noise power inside the signal's 99 % occupied bandwidth (OBW)
  The Signal Inspector reports SNR from the AVERAGE power, so for a bursty signal it reads
  lower by 10 log10(airtime). Noise examples have no SNR (None).

SPLITS
  Examples belong to GROUPS (a real recording session; for synthetic data a block of
  examples generated together). Train / validation / test are assigned per group, never per
  example, so near-identical snippets cannot leak from training into testing.

METADATA (one JSON line per example)
  id, source (synthetic | real | public:<name>), label, family (or None), group, split,
  fs_hz, n, snr_db, obw_hz (measured), level_dbfs, airtime, params {...}, impairments {...},
  seed; real data adds recording/observation ids, frequency, gains, antenna.
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field

SNIPPET_LEN = 4096
CHANNEL_OVERSAMPLE = (3.0, 8.0)      # fs_channel / OBW, the range examples may have (features must not depend on it)
SNR_RANGE_DB = (-5.0, 30.0)
SPLIT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
SYNTH_GROUP_SIZE = 20                # synthetic examples per group (a stand-in "session"; 100 groups per class)
DATASET_VERSION = "1"


@dataclass
class ExampleMeta:
    id: str
    source: str
    label: str
    group: str
    split: str
    fs_hz: float
    n: int
    snr_db: float | None
    obw_hz: float
    level_dbfs: float
    airtime: float
    seed: int
    family: str | None = None
    params: dict = field(default_factory=dict)
    impairments: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def split_of(group: str) -> str:
    """Deterministic train/val/test assignment of a whole group (stable across runs)."""
    u = int(hashlib.sha1(group.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    acc = 0.0
    for name, frac in SPLIT_FRACTIONS.items():
        acc += frac
        if u < acc:
            return name
    return "test"
