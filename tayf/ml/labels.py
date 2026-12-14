"""Modulation classes and signal families.

Three things are kept apart on purpose:
  - MODULATION: how the information is put on the carrier (the classifier's output),
    e.g. GFSK. Learned from I/Q.
  - SIGNAL FAMILY: what kind of system it probably is (Wi-Fi, BLE, a key fob). A
    hypothesis from modulation + frequency + bandwidth + timing, always labelled as such.
  - PROTOCOL DECODING: reading the actual bits (Phase 5). Not done here.

To add a class: one register() call here and one generator in tayf.ml.synth (and real
recordings labelled with the same name). Nothing else has to change.
"""
from __future__ import annotations

from dataclasses import dataclass, field

UNKNOWN = "Unknown"          # a DECISION (low confidence), never a training class


@dataclass(frozen=True)
class ModClass:
    name: str                # label used everywhere (datasets, model, database)
    kind: str                # analog | keyed | fsk | linear | multicarrier | noise
    description: str
    real_sources: tuple[str, ...] = ()     # where we can record it for real
    tested: str = "synthetic"              # "real" once real recordings exist for it


MOD_CLASSES: dict[str, ModClass] = {}


def register(c: ModClass) -> ModClass:
    if c.name in MOD_CLASSES or c.name == UNKNOWN:
        raise ValueError(f"class {c.name!r} exists or is reserved")
    MOD_CLASSES[c.name] = c
    return c


register(ModClass("Noise", "noise", "No signal: receiver and antenna noise only (may hold receiver spurs).",
                  ("any empty channel", "50 ohm load"), "real"))
register(ModClass("AM", "analog", "Amplitude modulation, double sideband with carrier (voice/audio).",
                  ("airband 118-137 MHz",), "real"))
register(ModClass("WBFM", "analog", "Wideband FM (broadcast, ~75 kHz deviation, ~180 kHz wide).",
                  ("FM broadcast 87.5-108 MHz",), "real"))
register(ModClass("NBFM", "analog", "Narrowband FM (voice, 2-5 kHz deviation, ~11 kHz wide).",
                  ("PMR446 walkie-talkies (if analogue)",), "real"))
register(ModClass("OOK", "keyed", "On-off keying: a carrier switched on and off (bits as pulses).",
                  ("car key 314.35 MHz", "433.92 MHz remotes/sensors"), "real"))
register(ModClass("2FSK", "fsk", "Binary frequency-shift keying, continuous phase, rectangular pulses.",
                  ("433/868 MHz sensors",)))
register(ModClass("GFSK", "fsk", "Gaussian-filtered FSK (BT 0.5, h 0.3-0.6), e.g. Bluetooth LE.",
                  ("ESP32-C5 BLE advertising 2402/2426/2480 MHz",), "real"))
register(ModClass("GMSK", "fsk", "Gaussian minimum-shift keying (BT 0.3, h 0.5), e.g. GSM.",
                  ("GSM 900 downlink (if still on air)",)))
register(ModClass("BPSK", "linear", "Binary phase-shift keying, root-raised-cosine pulses."))
register(ModClass("QPSK", "linear", "Quadrature phase-shift keying, root-raised-cosine pulses."))
register(ModClass("16QAM", "linear", "16-point quadrature amplitude modulation, root-raised-cosine pulses."))
register(ModClass("OFDM", "multicarrier", "Orthogonal frequency-division multiplexing (many subcarriers), e.g. "
                  "Wi-Fi a/g/n/ac/ax, LTE, DVB-T.", ("ESP32-C5 Wi-Fi 2.4/5 GHz (20 MHz)", "routers"), "real"))
# Planned, once real sources are set up (generator + register entry each):
#   "DSSS-DBPSK" / "DSSS-DQPSK"  (802.11b at 1/2 Mb/s: Barker-spread PSK, forced on the ESP32-C5)
#   "OQPSK-HS"                   (802.15.4 / Zigbee / Thread: offset QPSK with half-sine pulses)


# MODULATION FAMILIES: classes that differ only in a parameter (order, pulse shape, deviation). When the
# windows split their votes between siblings, or a signal is a relative the model never saw, the family is
# the answer that is still right ("FSK family" for GMSK the model calls GFSK). Not to be confused with
# SIGNAL FAMILIES below (what system it is: BLE, Wi-Fi, ...), which stay hypotheses.
MOD_FAMILIES: dict[str, tuple[str, ...]] = {
    "AM": ("AM",),
    "FM": ("WBFM", "NBFM"),
    "FSK": ("2FSK", "GFSK", "GMSK"),
    "OOK": ("OOK",),
    "PSK/QAM": ("BPSK", "QPSK", "16QAM"),
    "OFDM": ("OFDM",),
    "Noise": ("Noise",),
}


def mod_family(modulation: str) -> str | None:
    """The modulation family of a class (None for Unknown / unregistered names)."""
    for fam, members in MOD_FAMILIES.items():
        if modulation in members:
            return fam
    return None


def family_label(fam: str) -> str:
    return f"{fam} family"


@dataclass(frozen=True)
class SignalFamily:
    name: str
    modulations: tuple[str, ...]           # what it normally uses
    bands_mhz: tuple[tuple[float, float], ...]
    typical_bw_hz: tuple[float, float]
    notes: str = ""


SIGNAL_FAMILIES: list[SignalFamily] = [
    SignalFamily("FM broadcast", ("WBFM",), ((87.5, 108.0),), (100e3, 260e3)),
    SignalFamily("Airband voice", ("AM",), ((118.0, 137.0),), (3e3, 10e3), "8.33/25 kHz channels"),
    SignalFamily("PMR446 walkie-talkie", ("NBFM",), ((446.0, 446.2),), (6e3, 14e3), "analogue PMR446; digital ones use 4FSK"),
    SignalFamily("Remote / key fob / sensor", ("OOK", "2FSK"), ((314.0, 316.0), (433.05, 434.79), (868.0, 868.6)), (5e3, 100e3),
                 "short bursts on button press"),
    SignalFamily("Bluetooth LE", ("GFSK",), ((2400.0, 2483.5),), (0.8e6, 2.5e6), "1 Mb/s, hops between 2 MHz channels"),
    SignalFamily("Wi-Fi (OFDM)", ("OFDM",), ((2400.0, 2483.5), (5150.0, 5850.0)), (15e6, 80e6),
                 "20/40/80 MHz channels; the HackRF sees at most 20 MHz"),
    SignalFamily("GSM", ("GMSK",), ((925.0, 960.0), (1805.0, 1880.0)), (150e3, 300e3), "200 kHz carriers"),
]


def families_for(modulation: str, f_hz: float, bw_hz: float) -> list[SignalFamily]:
    """Signal-family HYPOTHESES consistent with a modulation, frequency and width."""
    out = []
    for fam in SIGNAL_FAMILIES:
        in_band = any(lo * 1e6 <= f_hz <= hi * 1e6 for lo, hi in fam.bands_mhz)
        lo_bw, hi_bw = fam.typical_bw_hz
        if modulation in fam.modulations and in_band and 0.5 * lo_bw <= bw_hz <= 2 * hi_bw:
            out.append(fam)
    return out
