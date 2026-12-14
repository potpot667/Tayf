"""Step 4: independent checks (tayf.dsp.verify) on signals with known truth, and their place in the
decision (a pass outranks the model, a fail changes nothing)."""
import numpy as np
from scipy.signal import resample_poly

import tayf  # noqa: F401
from tayf import synth
from tayf.dsp import ble, verify as v
from tayf.ml import classify as cl
from tayf.ml import inspector_eval as ie

FS = 20e6
N = int(0.5 * FS)


def _noise(rng, p=1.0, n=N):
    return (np.sqrt(p / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))).astype(np.complex64)


def _with_noise(s, snr_db, rng):
    on = np.abs(s) > 0
    s = s / np.sqrt(np.mean(np.abs(s[on]) ** 2))
    return (s[:N] + _noise(rng, 10 ** (-snr_db / 10))).astype(np.complex64)


def _ofdm():
    x = synth.ofdm_packets(FS, 0.5, seed=4)
    return (x[0] if isinstance(x, tuple) else x)[:N]


def _dsss(rng):
    sym = rng.choice([1, -1], int(0.5e6))
    chips = (np.cumprod(sym)[:, None] * v.BARKER[None, :]).ravel()          # DBPSK, Barker-11 at 11 Mchip/s
    x = resample_poly(chips.astype(complex), 20, 11)[:N]
    gate = np.zeros(N, bool)
    for s0 in range(0, N, int(2e-3 * FS)):
        gate[s0:s0 + int(1e-3 * FS)] = True                                  # packets, 50 % airtime
    return x * gate


def test_noise_passes_no_check():
    rng = np.random.default_rng(0)
    for _ in range(3):
        x = _noise(rng)
        assert v.ofdm_cyclic_prefix(x, FS, 0, 17e6)["result"] == "fail"
        assert v.dsss_barker(x, FS, 0, 17e6)["result"] == "fail"


def test_ofdm_prefix_found_at_wifi_symbol_length():
    rng = np.random.default_rng(1)
    r = v.ofdm_cyclic_prefix(_with_noise(_ofdm(), 0.0, rng), FS, 0, 17e6)
    assert r["result"] == "pass" and r["value"]["system"].startswith("Wi-Fi 802.11a")
    assert abs(r["value"]["lag_us"] - 3.2) < 0.1
    assert v.dsss_barker(_with_noise(_ofdm(), 10.0, rng), FS, 0, 17e6)["result"] == "fail"


def test_barker_found_in_dsss_not_in_wideband_qpsk():
    rng = np.random.default_rng(2)
    x = _with_noise(_dsss(rng), 0.0, rng)
    assert v.dsss_barker(x, FS, 0, 20e6)["result"] == "pass"
    assert v.ofdm_cyclic_prefix(x, FS, 0, 20e6)["result"] == "fail"
    q = np.repeat(rng.choice([1, -1], N // 2) + 1j * rng.choice([1, -1], N // 2), 2)
    q = np.fft.ifft(np.fft.fft(q) * (np.abs(np.fft.fftfreq(N, 1 / FS)) < 8e6))
    y = _with_noise(q, 20.0, rng)
    assert v.dsss_barker(y, FS, 0, 16e6)["result"] == "fail"
    assert v.ofdm_cyclic_prefix(y, FS, 0, 16e6)["result"] == "fail"


def test_checks_not_applicable_where_they_cannot_work():
    rng = np.random.default_rng(3)
    x = _noise(rng, n=int(0.2 * 2e6))
    assert v.ofdm_cyclic_prefix(x, 2e6, 0, 200e3)["result"] == "not_applicable"     # FM-wide
    assert v.dsss_barker(x, 2e6, 0, 1.5e6)["result"] == "not_applicable"            # 2 MS/s: chips unseen
    assert v.ble_identity(x, 2e6, 98e6, 98e6)["result"] == "not_applicable"


def _ble_packet_iq(rng, channel=37, sps=4):
    """One BLE advertising packet (ADV_NONCONN_IND with a name), GFSK BT 0.5, h 0.5, at sps per bit."""
    adva = bytes(rng.integers(0, 256, 6).tolist())
    name = b"TAYF"
    payload = adva + bytes([len(name) + 1, 0x09]) + name
    hdr = bytes([0x02, len(payload)])
    crc = ble._crc24(hdr + payload)
    pdu_bits = np.array([(b >> i) & 1 for b in hdr + payload + crc.to_bytes(3, "little") for i in range(8)], np.int8)
    pdu_bits ^= ble.whitening(channel, len(pdu_bits))
    bits = np.r_[[0, 1] * 4, ble.AA_BITS, pdu_bits].astype(float)        # preamble 0x55 (AA LSB is 0)
    nrz = np.repeat(2 * bits - 1, sps)
    t = np.arange(-2 * sps, 2 * sps + 1) / sps
    bt = 0.5
    g = np.exp(-2 * (np.pi * bt * t) ** 2 / np.log(2))
    f = np.convolve(nrz, g / g.sum(), mode="same")
    phase = np.cumsum(np.pi * 0.5 * f / sps)
    return np.exp(1j * phase).astype(np.complex64), adva, crc


def test_ble_decode_proves_gfsk_and_names_the_device():
    rng = np.random.default_rng(4)
    pkt, adva, _ = _ble_packet_iq(rng)
    fs = 4e6
    x = _noise(rng, 0.01, int(0.05 * fs))
    x[20000:20000 + len(pkt)] += pkt
    fc = 2402e6 - 1e6                                                     # tuned 1 MHz below the channel
    x = (x * np.exp(2j * np.pi * 1e6 * np.arange(len(x)) / fs)).astype(np.complex64)
    r = v.ble_identity(x, fs, fc, 2402e6)
    assert r["result"] == "pass" and r["value"]["packets_crc_ok"] == 1
    assert r["value"]["devices"][0]["adva"] == ":".join(f"{b:02X}" for b in adva[::-1])
    assert r["value"]["devices"][0]["name"] == "TAYF"


def test_a_pass_outranks_the_estimate_and_a_fail_changes_nothing():
    rng = np.random.default_rng(5)
    x = _with_noise(_ofdm(), 6.0, rng)
    est = cl._result("Noise-like wideband", "rule", "rule", "rule")
    r = cl._apply_checks(est, x, FS, 2412e6, 2412e6, 17e6)
    assert r["status"] == "verified" and r["decision"] == "OFDM" and r["verified"] == ["OFDM"]
    assert "the rule said Noise-like wideband" in r["basis"]
    assert any("Wi-Fi 802.11a" in f for f in r["families"])
    est = cl._result("OOK", "vote", "ml", "identified")
    r = cl._apply_checks(est, _noise(rng), FS, 2412e6, 2412e6, 17e6)
    assert r["status"] == "identified" and r["decision"] == "OOK" and r["checks"]


def test_verified_outcomes():
    assert ie.outcome("OFDM", "verified", "OFDM") == "correct"
    assert ie.outcome("DSSS", "verified", "DSSS (802.11b)") == "correct"
    assert ie.outcome("DSSS", "verified", "OFDM + DSSS") == "correct"
    assert ie.outcome("Noise", "verified", "OFDM") == "wrong"
    assert ie.outcome("GFSK", "verified", "OFDM") == "wrong"


def test_minority_dsss_beside_ofdm_is_present_not_a_pass():
    rng = np.random.default_rng(6)
    d = _dsss(rng)
    sparse = np.zeros(N, bool)
    for s0 in range(0, N, int(10e-3 * FS)):
        sparse[s0:s0 + int(1e-3 * FS)] = True                          # beacons: 1 ms every 10 ms
    o = _ofdm()
    o = o / np.sqrt(np.mean(np.abs(o[np.abs(o) > 0]) ** 2))
    x = (o + d * sparse * (np.abs(o) == 0) + _noise(rng, 0.05)).astype(np.complex64)
    b = v.dsss_barker(x, FS, 0, 20e6)
    assert b["result"] == "present" and b["value"]["share"] < v.BARKER_MIN_SHARE
    r = cl._apply_checks(cl._result("Noise-like wideband", "rule", "rule", "rule"), x, FS, 2412e6, 2412e6, 17e6)
    assert r["decision"] == "OFDM" and any("also on the channel" in f for f in r["families"])
