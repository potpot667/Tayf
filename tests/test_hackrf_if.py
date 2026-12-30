"""The HackRF's internal frequency stays out of the 2.4 GHz Wi-Fi band (tayf.sources.hackrf_if)."""
import pytest

from tayf.sources import hackrf_if as h

MHZ = h.MHZ


@pytest.mark.parametrize("fs", [2e6, 10e6, 20e6])
def test_no_frequency_leaves_wifi_in_the_span(fs):
    for m in list(range(1, 2170, 3)) + list(range(2740, 6001, 3)):
        f = m * MHZ + 123_457
        p = h.plan(f, fs)
        i = p[0] if p else h.firmware_if(f)
        assert i + fs / 2 < h.WIFI[0] or i - fs / 2 > h.WIFI[1], f"{m} MHz: IF {i / MHZ:.1f} MHz"


def test_plan_gives_back_exactly_the_wanted_frequency():
    for f in (1_100_000_001, 1_575_420_000, 1_610_932_731, 1_800_000_000, 3_150_000_007, 4_000_000_000):
        i, lo, path = h.plan(f, 20e6)
        assert (lo - i if path == h.LOW_PASS else lo + i) == f
        assert lo % MHZ == 0 and 2170 * MHZ <= i <= 2740 * MHZ and h.LO_RANGE[0] <= lo <= h.LO_RANGE[1]


def test_bands_that_were_fine_are_left_to_the_firmware():
    for f in (98e6, 125e6, 145.5e6, 315e6, 433.92e6, 813.5e6, 935e6, 2442e6, 5220e6):
        assert h.plan(f, 20e6) is None, f
