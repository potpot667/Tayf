"""Minimal BLE advertising-packet decoder (receive only), to PROVE labels of real recordings:
a packet that decodes as BLE is GFSK, and its advertiser address / name says which device sent it.

Steps: channel at 4 MS/s (4 samples per bit) -> FM discriminator -> bits at the best sampling phase
-> find preamble + the advertising access address 0x8E89BED6 (LSB first) -> de-whiten the PDU
(7-bit LFSR x^7 + x^4 + 1 seeded by the channel index, BLE Core spec Vol 6 Part B 3.2)
-> header (type, length) -> advertiser address (AdvA) and AD structures (local name) -> CRC-24 check.
"""
from __future__ import annotations

import numpy as np

ACCESS_ADDRESS = 0x8E89BED6
CHANNEL_MHZ = {37: 2402, 38: 2426, 39: 2480}
SPS = 4                                      # samples per bit after channelizing (1 Mb/s)


def _bits_lsb(value: int, n: int) -> list[int]:
    return [(value >> i) & 1 for i in range(n)]


AA_BITS = np.array(_bits_lsb(ACCESS_ADDRESS, 32), np.int8)
SYNC = AA_BITS                               # the 32-bit access address alone (the preamble adds nothing)


def whitening(channel: int, n: int) -> np.ndarray:
    """The whitening bit sequence for a channel (XOR it with the PDU+CRC bits, in air order)."""
    reg = [1] + [(channel >> (5 - i)) & 1 for i in range(6)]      # positions 0..6: 1, then channel MSB..LSB
    out = np.zeros(n, np.int8)
    for k in range(n):
        x6 = reg[6]
        out[k] = x6
        reg = [x6] + reg[:6]                                          # shift: position i <- i-1, 0 <- feedback
        reg[4] ^= x6                                                  # x^4 tap
    return out


def _crc24(pdu: bytes, init: int = 0x555555) -> int:
    """BLE CRC-24 over the PDU bytes (header + payload), as received; compare with the 3 CRC
    bytes read little-endian. Bit-reversed LFSR form (as in common open-source BLE sniffers):
    state starts at the bit-reversed init, polynomial mask 0x5A6000."""
    state = int(f"{init:024b}"[::-1], 2)
    for byte in pdu:
        cur = byte
        for _ in range(8):
            nb = (state ^ cur) & 1
            cur >>= 1
            state >>= 1
            if nb:
                state |= 1 << 23
                state ^= 0x5A6000
    return state


def _bytes(bits: np.ndarray) -> bytes:
    return bytes(int(sum(int(bits[8 * i + j]) << j for j in range(8))) for i in range(len(bits) // 8))


def demod(x: np.ndarray) -> np.ndarray:
    """FM discriminator of a channel sampled at SPS per bit, smoothed over one bit."""
    d = np.angle(x[1:] * np.conj(x[:-1]))
    return np.convolve(d, np.ones(SPS) / SPS, mode="same")


def find_packets(x: np.ndarray, fs: float, channel: int = 37, max_sync_errors: int = 1) -> list[dict]:
    """Decode BLE advertising packets in a channel snippet x (centred on the channel, fs = SPS MS/s)."""
    assert abs(fs - SPS * 1e6) < 0.01 * SPS * 1e6, "channelize to 4 MS/s first"
    d = demod(x)
    out = []
    for phase in range(SPS):
        bits = (d[phase::SPS] > 0).astype(np.int8)
        if len(bits) < len(SYNC) + 80:
            continue
        # sliding comparison with the 40 sync bits
        win = np.lib.stride_tricks.sliding_window_view(bits, len(SYNC))
        err = np.sum(win != SYNC, axis=1)
        for k in np.flatnonzero(err <= max_sync_errors):
            start = k + len(SYNC)
            if start + 16 > len(bits):
                continue
            pdu_max = bits[start:start + (2 + 37 + 3) * 8]
            w = whitening(channel, len(pdu_max))
            pb = pdu_max ^ w[:len(pdu_max)]
            hdr = _bytes(pb[:16])
            if len(hdr) < 2:
                continue
            pdu_type, length = hdr[0] & 0x0F, hdr[1]
            if length < 6 or length > 37 or len(pb) < (2 + length + 3) * 8:
                continue
            payload = _bytes(pb[16:16 + 8 * length])
            crc_rx = _bytes(pb[16 + 8 * length:16 + 8 * length + 24])
            crc_ok = _crc24(hdr + payload) == int.from_bytes(crc_rx, "little")
            adva = ":".join(f"{b:02X}" for b in payload[5::-1])
            name = None
            ad, i = payload[6:], 0
            while i + 1 < len(ad):
                ln = ad[i]
                if ln == 0 or i + 1 + ln > len(ad):
                    break
                if ad[i + 1] in (0x08, 0x09):
                    name = ad[i + 2:i + 1 + ln].decode("ascii", "replace")
                i += 1 + ln
            out.append({"sample": int(phase + SPS * k), "t_s": (phase + SPS * k) / fs, "phase": phase,
                        "sync_errors": int(err[k]), "pdu_type": pdu_type, "length": length, "adva": adva,
                        "name": name, "crc_ok": bool(crc_ok), "bits": 8 * (2 + length + 3) + 40, "payload": payload.hex()})
    # one entry per packet (the same packet is found at neighbouring phases): keep CRC-good, fewest errors
    out.sort(key=lambda p: (p["sample"], not p["crc_ok"], p["sync_errors"]))
    keep: list[dict] = []
    for p in out:
        if keep and p["sample"] - keep[-1]["sample"] < 32 * SPS:
            if (p["crc_ok"], -p["sync_errors"]) > (keep[-1]["crc_ok"], -keep[-1]["sync_errors"]):
                keep[-1] = p
            continue
        keep.append(p)
    return keep
