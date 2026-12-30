"""Keep the HackRF's internal frequency (IF) out of the 2.4 GHz Wi-Fi band.

Below 2170 MHz and above 2740 MHz the HackRF first shifts the signal to an IF between about
2170 and 2740 MHz. Its firmware picks IF = 2650 MHz - f/7 below 2170 MHz, which falls INSIDE the
Wi-Fi band when tuned near 1.17-1.74 GHz: strong Wi-Fi leaks straight into that stage and shows
up as a ghost that moves along with the tuning (found 2026-12-30: beacons of channel 4, 2427 MHz,
decoded at "1602 MHz").

hackrf_set_freq_explicit lets us choose the IF. SoapySDR does not offer it, so the driver's own
call to hackrf_set_freq is redirected here (the driver module's import table), which also covers
the calls the driver makes by itself, e.g. when it restarts the stream. Where the firmware's
choice is already clear of Wi-Fi, the original call is made unchanged.
"""
from __future__ import annotations

import ctypes
import os
import sys

MHZ = 1_000_000
WIFI = (2400 * MHZ, 2484 * MHZ)          # 2.4 GHz band: Wi-Fi, Bluetooth
MARGIN = 6 * MHZ                         # besides half the sample rate: Wi-Fi's skirts
TARGET_IF = 2590 * MHZ       # in the gap (2570-2620 MHz) of the 2.6 GHz mobile band; the clock lines at 2580 and 2600 MHz land on the edges of a 20 MHz span
LOW_PASS, HIGH_PASS = 1, 2               # enum rf_path_filter
LO_RANGE = (84_375_000, 5_400_000_000)


def firmware_if(f: float) -> float | None:
    """The IF the firmware picks by itself for frequency f (None: direct, no mixer).
    greatscottgadgets/hackrf, firmware/common/tuning.c."""
    if f < 2170 * MHZ:
        return 2650 * MHZ - f / 7
    if f < 2740 * MHZ:
        return None
    if f < 3600 * MHZ:
        return 2170 * MHZ + (f - 2740 * MHZ) * 57 / 86
    if f < 5100 * MHZ:
        return 2350 * MHZ + (f - 3600 * MHZ) / 5
    return 2500 * MHZ + (f - 5100 * MHZ) / 9


def wifi_leaks(f: float, sample_rate_hz: float) -> bool:
    """Would Wi-Fi fall into the received span at the firmware's own IF?"""
    i, reach = firmware_if(f), sample_rate_hz / 2 + MARGIN
    return i is not None and WIFI[0] - reach < i < WIFI[1] + reach


def plan(f: float, sample_rate_hz: float, target_if: float = TARGET_IF) -> tuple[int, int, int] | None:
    """(IF, mixer frequency, filter) for hackrf_set_freq_explicit, or None: leave it to the firmware.
    The mixer only takes whole MHz, so the IF carries the rest."""
    f = int(round(f))
    if not wifi_leaks(f, sample_rate_hz):
        return None
    if f < 2170 * MHZ:                                     # mixer above the signal: IF = mixer - f
        lo, path = round((target_if + f) / MHZ) * MHZ, LOW_PASS
        i = lo - f
    else:                                                  # mixer below the signal: IF = f - mixer
        lo, path = round((f - target_if) / MHZ) * MHZ, HIGH_PASS
        i = f - lo
    return (i, lo, path) if LO_RANGE[0] <= lo <= LO_RANGE[1] else None


# --- the redirect -----------------------------------------------------------
_CALL = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint64)


class Redirect:
    """Process-wide; installed once. `sample_rate_hz` and `on` are set by the radio."""

    def __init__(self):
        self.on = True
        self.sample_rate_hz = 20e6
        self.target_if = TARGET_IF
        self.last: tuple[int, int, int] | None = None      # what the last tuning used (None: firmware)
        self.error = ""
        self._keep = None

    @property
    def installed(self) -> bool:
        return self._keep is not None

    def install(self) -> bool:
        """After the driver module is loaded. False (and tuning as before) where it is not possible."""
        if self.installed:
            return True
        try:
            if sys.platform != "win32":
                raise OSError("only done on Windows so far")
            lib = ctypes.CDLL("hackrf-0.dll") if not (p := _module_path("hackrf-0.dll")) else ctypes.CDLL(p)
            plain, explicit = lib.hackrf_set_freq, lib.hackrf_set_freq_explicit
            plain.argtypes, plain.restype = [ctypes.c_void_p, ctypes.c_uint64], ctypes.c_int
            explicit.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int]
            explicit.restype = ctypes.c_int

            def set_freq(dev, hz):
                p = plan(hz, self.sample_rate_hz, self.target_if) if self.on else None
                if p is not None and explicit(dev, *p) == 0:
                    self.last = p
                    return 0
                self.last = None
                return plain(dev, hz)

            cb = _CALL(set_freq)
            _patch_import("HackRFSupport.dll", "hackrf-0.dll", b"hackrf_set_freq", ctypes.cast(cb, ctypes.c_void_p).value)
            self._keep = (cb, lib)
        except Exception as e:
            self.error = str(e)
        return self.installed


def _k32():
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetModuleHandleW.restype = ctypes.c_void_p
    k.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
    k.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32]
    k.VirtualProtect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]
    return k


def _module_path(name: str) -> str | None:
    k = _k32()
    h = k.GetModuleHandleW(name)
    if not h:
        return None
    buf = ctypes.create_unicode_buffer(1024)
    k.GetModuleFileNameW(h, buf, 1024)
    return buf.value


def _patch_import(module: str, dll: str, func: bytes, address: int) -> None:
    """Point `module`'s import of dll!func to `address` (its import address table, 64-bit)."""
    k = _k32()
    base = k.GetModuleHandleW(module)
    if not base:
        raise OSError(f"{module} is not loaded")
    u32 = lambda a: ctypes.c_uint32.from_address(a).value
    u64 = lambda a: ctypes.c_uint64.from_address(a).value
    pe = base + u32(base + 0x3C)
    if ctypes.string_at(pe, 4) != b"PE\0\0" or ctypes.c_uint16.from_address(pe + 24).value != 0x20B:
        raise OSError(f"{module}: unexpected file format")
    d = base + u32(pe + 24 + 112 + 8)                      # import directory
    while u32(d + 12):
        if ctypes.string_at(base + u32(d + 12)).lower() == dll.lower().encode():
            names, slots, i = base + (u32(d) or u32(d + 16)), base + u32(d + 16), 0
            while (n := u64(names + 8 * i)):
                if not n >> 63 and ctypes.string_at(base + n + 2) == func:
                    slot, old = slots + 8 * i, ctypes.c_uint32()
                    if not k.VirtualProtect(slot, 8, 0x04, ctypes.byref(old)):
                        raise OSError("the import table cannot be changed")
                    ctypes.c_uint64.from_address(slot).value = address
                    k.VirtualProtect(slot, 8, old.value, ctypes.byref(old))
                    return
                i += 1
        d += 20
    raise OSError(f"{module} does not import {func.decode()}")


redirect = Redirect()
if os.environ.get("TAYF_WIFI_IF") == "0":                  # switch: the firmware's own tuning everywhere
    redirect.on = False
