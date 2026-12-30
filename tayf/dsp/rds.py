"""Station name and text of an FM broadcast (RDS), block after block, beside the sound.

The station sends 1187.5 bit/s on a 57 kHz carrier inside the FM signal. Steps: shift 57 kHz to zero ->
matched filter for one bit (two opposite halves) -> bit clock from the filter's own power -> each bit is
"phase turned or not" since the last one -> blocks of 26 bits (16 data + 10 check) -> groups of 4 blocks.

A block is only used when its check word is right AND it stands where a block must stand: a random block
passes the check in 0.1 % of the cases, so nothing is shown before several blocks fit together.
Standard: ITU-R BS.643 / EN 50067.
"""
from __future__ import annotations

import re
from collections import deque

import numpy as np
from scipy import signal

F_RDS, BITRATE = 57_000.0, 1187.5
POLY = 0x5B9
OFFSETS = {"A": 0x0FC, "B": 0x198, "C": 0x168, "C'": 0x350, "D": 0x1B4}
ORDER = ("A", "B", "C", "D")
SYNC_BLOCKS = 4                     # valid blocks in the right places before the frame is believed
WINDOW, LOST_BELOW = 40, 8          # synchronised: at least 8 of the last 40 blocks must be right
PI_SEEN = 3
PTY = ("", "News", "Current affairs", "Information", "Sport", "Education", "Drama", "Culture", "Science", "Varied",
       "Pop music", "Rock music", "Easy listening", "Light classical", "Serious classical", "Other music", "Weather",
       "Finance", "Children", "Social affairs", "Religion", "Phone in", "Travel", "Leisure", "Jazz", "Country",
       "National music", "Oldies", "Folk music", "Documentary", "Alarm test", "Alarm")
PHONE = re.compile(r"(?<![\d.+])(?:\+961[ -]?\d{1,2}|0\d|[78]\d)[ -]?\d{3}[ -]?\d{3}(?!\d)")
# Pieces of a scrolling name that name nothing: a frequency, or a label in front of a number ("Beirut:")
_PIECE = re.compile(r"\d{2,3}[.,]\d|mhz|[:;,]$|^(tel|phone|mobile|call|sms|whatsapp|fm)\W*$", re.I)
_CUT = re.compile(r"\s{2,}|\s\|\s|\*{2,}|\s\+?\d[\d .-]{4,}")
_EXTRA = "áàéèíìóòúùÑÇŞß¡Ĳâäêëîïôöûüñçşǧıĳ"         # 0x80-0x9F of the RDS character table


def _syndrome(v: int) -> int:
    for i in range(25, 9, -1):
        if v >> i & 1:
            v ^= POLY << (i - 10)
    return v & 0x3FF


_H = np.array([[_syndrome(1 << (25 - i)) >> (9 - j) & 1 for j in range(10)] for i in range(26)])
_NAME = {v: k for k, v in OFFSETS.items()}


def block(data: int, name: str) -> int:
    """26-bit block for 16 data bits (for the tests and the simulator)."""
    return (data << 10) | (_syndrome(data << 10) ^ OFFSETS[name])


def _chars(*bytes_) -> str:
    return "".join(chr(b) if 32 <= b < 127 else _EXTRA[b - 128] if 128 <= b < 160 else "\r" if b == 13 else "·" for b in bytes_)


class RDS:
    """process(mpx): the FM signal's frequency swing (any scale) at fs. Read `status()`."""

    def __init__(self, fs: float):
        self.fs = fs
        self.dec = max(1, int(fs // 24_000))
        self.r = fs / self.dec                                  # ~25 kHz
        self.T = self.r / BITRATE                               # samples per bit
        self._lp = signal.firwin(16 * self.dec + 1, 3_000, fs=fs).astype(np.float32)
        step = F_RDS / fs                                       # the 57 kHz oscillator repeats: kept as a table
        self._period = next((q for q in range(1, 5001) if abs(step * q - round(step * q)) < 1e-9), None)
        if self._period:
            self._osc = np.exp(-2j * np.pi * (step * np.arange(2 * self._period) % 1)).astype(np.complex64)
        t = (np.arange(int(np.ceil(self.T)) + 1) - np.ceil(self.T) / 2) / self.T
        self._mf = np.where(np.abs(t) <= 0.5, -np.sin(2 * np.pi * t), 0)       # one bit: up then down
        self.pi: int | None = None
        self._new_station()
        self.reset()

    def reset(self) -> None:
        """The samples do not follow the last ones: find the bits again. What was read stays."""
        self._n = 0
        self._raw = np.zeros(len(self._lp) - 1, np.complex64)   # shifted samples still needed by the filter
        self._zmf = np.zeros(len(self._mf) - 1, complex)
        self._m = np.empty(0, complex)                          # matched filter output not used yet
        self._m0 = 0                                            # its first sample's number
        self._clock, self._next, self._last = 0j, None, 0j
        self._bits = np.empty(0, np.int8)
        self._sync: int | None = None                           # which block comes next (0-3), None: searching
        self._ok: deque = deque(maxlen=WINDOW)
        self._group: list = [None] * 4
        self._pi_votes: dict = {}
        self._ps, self._ps_next = [None] * 4, 0

    def _new_station(self) -> None:
        self.ps, self.text, self.partial = "", "", ""
        self.pty = 0
        self.tp = self.ta = False
        self.clock: str | None = None
        self.groups = 0
        self.log: list[dict] = []                               # {kind, text, n}: newest last
        self._ps: list = [None] * 4
        self._ps_next = 0
        self._rt: list = [None] * 16
        self._rt_ab: int | None = None

    # --- signal -> bits -----------------------------------------------------
    def process(self, mpx: np.ndarray) -> None:
        if not len(mpx):
            return
        n, L = len(mpx), len(self._lp)
        if self._period:
            k = self._n % self._period
            osc = np.resize(self._osc[k:k + self._period], n)
        else:
            osc = np.exp(-2j * np.pi * (F_RDS / self.fs * np.arange(self._n, self._n + n) % 1)).astype(np.complex64)
        self._n += n
        x = np.concatenate([self._raw, mpx.astype(np.float32) * osc])
        k = max(0, (len(x) - L) // self.dec + 1)                # only every dec-th output is computed
        d = signal.upfirdn(self._lp, x, 1, self.dec) if k else np.empty(0, np.complex64)
        self._raw = x[k * self.dec:]
        if not k:
            return
        a = (L - 1) // self.dec                                 # outputs that used all taps (L - 1 is a multiple of dec)
        d = d[a:a + k]
        m, self._zmf = signal.lfilter(self._mf, 1, d, zi=self._zmf)
        self._m = np.concatenate([self._m, m])
        if len(self._m) >= 100 * self.T:                        # ~0.1 s at a time
            self._take_bits()

    def _take_bits(self) -> None:
        m, T = self._m, self.T
        i = self._m0 + np.arange(len(m))
        p = np.abs(m) ** 2
        z = np.sum(p * np.exp(-2j * np.pi * i / T)) / (p.sum() + 1e-30)
        self._clock = 0.85 * self._clock + 0.15 * z if self._next is not None else z
        want = -np.angle(self._clock) / (2 * np.pi)             # where in the bit the power peaks (0-1)
        if self._next is None:
            self._next = self._m0 + (want % 1) * T
        err = (want - self._next / T + 0.5) % 1 - 0.5
        self._next += err * T * (1 if self._sync is None else 0.2)
        n = int((self._m0 + len(m) - 2 - self._next) // T)
        if n <= 0:
            return
        at = self._next + T * np.arange(n) - self._m0
        at = at[at >= 0]
        j = at.astype(int)
        s = m[j] + (at - j) * (m[j + 1] - m[j])
        prev = np.concatenate([[self._last], s[:-1]])
        self._last, self._next = s[-1], self._m0 + at[-1] + T
        cut = max(0, int(self._next - self._m0 - T))
        self._m, self._m0 = m[cut:], self._m0 + cut
        self._bits = np.concatenate([self._bits, (np.real(s * np.conj(prev)) < 0).astype(np.int8)])
        self._frame()

    # --- bits -> blocks -> groups ---------------------------------------------
    def _names(self, bits: np.ndarray) -> list:
        """For every start position: which block's check word fits there (or None)."""
        W = np.lib.stride_tricks.sliding_window_view(bits, 26)
        s = (W @ _H % 2) @ (1 << np.arange(9, -1, -1))
        return [_NAME.get(int(v)) for v in s]

    def _frame(self) -> None:
        if self._sync is None:
            self._search()
        while self._sync is not None and len(self._bits) >= 26:
            b, self._bits = self._bits[:26], self._bits[26:]
            name, want = self._names(b)[0], self._sync
            good = name == ORDER[want] or (want == 2 and name == "C'")
            self._ok.append(good)
            self._group[want] = (int("".join(map(str, b[:16])), 2), name) if good else None
            self._sync = (want + 1) % 4
            if want == 3:
                self._read(self._group)
                self._group = [None] * 4
            if len(self._ok) == WINDOW and sum(self._ok) < LOST_BELOW:
                self._sync = None
                self._ok.clear()

    def _search(self) -> None:
        if len(self._bits) < 26 * 12:
            return
        names = self._names(self._bits)
        best: dict = {}
        for i, n in enumerate(names):
            if n:                                               # all blocks of one frame agree on this number
                key = (i - 26 * ORDER.index(n[0])) % 104
                best.setdefault(key, []).append(i)
        key = max(best, key=lambda k: len(best[k]), default=None)
        if key is None or len(best[key]) < SYNC_BLOCKS:
            self._bits = self._bits[-26 * 24:]
            return
        i = best[key][0]
        self._bits, self._sync, self._group = self._bits[i:], ((i - key) % 104) // 26, [None] * 4
        self._ok.clear()

    # --- groups -> name, text ---------------------------------------------------
    def _read(self, g: list) -> None:
        A, B, C, D = g
        if A:
            votes = self._pi_votes
            votes[A[0]] = votes.get(A[0], 0) + 1
            if votes[A[0]] >= PI_SEEN and self.pi != A[0]:
                if self.pi is not None:
                    self._new_station()
                self.pi = A[0]
                self._pi_votes = {}
            elif self.pi == A[0]:
                self._pi_votes = {}
        if not B or self.pi is None or (A and A[0] != self.pi):
            return
        b = B[0]
        kind, version = b >> 12, b >> 11 & 1
        self.groups += 1
        self.tp, self.pty = bool(b >> 10 & 1), b >> 5 & 31
        if kind == 0:
            self.ta = bool(b >> 4 & 1)
            if D:
                self._name(b & 3, _chars(D[0] >> 8, D[0] & 255))
        elif kind == 2:
            self._radiotext(b, version, C, D)
        elif kind == 4 and not version and C and D:
            self._time(b, C[0], D[0])

    def _name(self, seg: int, two: str) -> None:
        """8 letters in 4 pieces. Many stations change the name all the time to show text, so only pieces
        received in one go (0, 1, 2, 3) make a name: never half of one and half of the next."""
        if seg == 0:
            self._ps = [None] * 4
        elif seg != self._ps_next and self._ps[seg] != two:
            self._ps = [None] * 4
        self._ps[seg] = two
        self._ps_next = seg + 1
        if None not in self._ps:
            self.ps = "".join(self._ps).replace("\r", " ")
            self._remember("name", self.ps.strip())

    def _radiotext(self, b: int, version: int, C, D) -> None:
        ab = b >> 4 & 1
        if ab != self._rt_ab:                                   # the station announces a new text
            self._rt, self._rt_ab = [None] * 16, ab
        seg, w = b & 15, 4
        if version:                                             # 2 letters per group
            w, piece = 2, _chars(D[0] >> 8, D[0] & 255) if D else None
        else:
            piece = _chars(C[0] >> 8, C[0] & 255, D[0] >> 8, D[0] & 255) if C and D else None
        if piece is None:
            return
        if self._rt[seg] not in (None, piece):                  # changed without an announcement
            self._rt = [None] * 16
        self._rt[seg] = piece
        whole = "".join(p if p is not None else "\0" * w for p in self._rt)
        end = whole.find("\r")
        head = whole[:end] if end >= 0 else whole
        self.partial = head.rstrip("\0 ").replace("\0", "_")
        if "\0" not in head:
            self.text = head.strip()
            self._remember("text", self.text)

    def _time(self, b: int, c: int, d: int) -> None:
        mjd = (b & 3) << 15 | c >> 1
        hour, minute, off = (c & 1) << 4 | d >> 12, d >> 6 & 63, (d & 31) * (-1 if d >> 5 & 1 else 1)
        if hour < 24 and minute < 60 and 50_000 < mjd < 80_000:
            local = hour * 60 + minute + 30 * off
            self.clock = f"{local // 60 % 24:02d}:{local % 60:02d}"

    def _remember(self, kind: str, text: str) -> None:
        if not text:
            return
        for e in self.log:
            if e["kind"] == kind and e["text"] == text:
                e["n"] += 1
                return
        self.log.append({"kind": kind, "text": text, "n": 1})
        del self.log[:-60]

    # --- for the display ----------------------------------------------------------
    @property
    def quality(self) -> float | None:
        """Share of blocks with a right check word while synchronised."""
        return sum(self._ok) / len(self._ok) if self._sync is not None and self._ok else None

    @property
    def title(self) -> str:
        """The station's name as well as it can be told: a name that never changes; else the start of its
        text (up to a separator or a number); else what the name field shows now."""
        names = self.names()
        if len(names) == 1 and names[0] in self.text:
            return re.split(_CUT, self.text)[0].strip(" -|,:*") or names[0]
        steady = len(names) == 1 and next(e["n"] for e in self.log if e["kind"] == "name") >= 5       # "Mix 104.4" is a name
        if len(names) == 1 and not PHONE.search(names[0]) and (steady or not _PIECE.search(names[0].strip())):
            return names[0]
        words = [n for n in names if sum(c.isalpha() for c in n) >= 2 and not _PIECE.search(n.strip())]
        head = re.split(_CUT, self.text)[0].strip(" -|,:*")[:32] if self.text else ""
        return head if any(c.isalpha() for c in head) else words[-1] if words else ""

    def phones(self) -> list[str]:
        """Lebanese phone numbers in the names and texts, as sent."""
        out: dict = {}
        for e in self.log:
            for m in PHONE.findall(e["text"]):
                out.setdefault(re.sub(r"\D", "", m).removeprefix("961").lstrip("0"), m.strip())
        return list(out.values())

    def names(self) -> list[str]:
        return [e["text"] for e in self.log if e["kind"] == "name"]

    def status(self) -> dict:
        q, names = self.quality, self.names()
        return {"state": "receiving" if self.pi is not None and self._sync is not None else "searching",
                "blocks_ok_pct": None if q is None else round(100 * q), "pi": None if self.pi is None else f"{self.pi:04X}",
                "title": self.title, "phones": self.phones(), "name": self.ps.strip(), "name_scrolls": len(names) > 1, "text": self.text, "partial": self.partial,
                "programme": PTY[self.pty], "traffic": self.tp, "clock": self.clock, "groups": self.groups,
                "log": [dict(e) for e in self.log]}
