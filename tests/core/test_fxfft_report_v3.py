"""tools/fxfft_report.py measures the statistic the detector decides on: twice the largest target power over the
reference at zero-based rank 63 of the 128 even bins (fine decision v3), fixed point against binary64."""
import importlib.util
from pathlib import Path

import numpy as np

from pilot_proxy.fine_decision import fine_stat_v3
from pilot_proxy.fxfft import fine_power_fx

ROOT = Path(__file__).resolve().parents[2]


def _tool():
    spec = importlib.util.spec_from_file_location("fxfft_report", ROOT / "tools" / "fxfft_report.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_v3_delta_is_the_peak_over_the_rank_63_even_reference():
    rng = np.random.default_rng(7)
    streams = 4
    terms = np.round(rng.normal(0, 100, size=(3, streams * 128, 2))).astype(np.int64)
    terms[0, :, 0] += np.tile(np.round(400 * np.cos(2 * np.pi * 21.3 * np.arange(128) / 256)).astype(np.int64),
                              streams)
    r = _tool().v3_delta(terms, streams)
    stat = fine_stat_v3(fine_power_fx(terms, num_streams=streams))
    assert (r["n_peak_fx"], r["d_rho_fx"], r["peak_bin_fx"]) == (stat.n_peak, stat.d_rho, stat.peak_bin)
    # binary64 on the same projections, with an independent sum over streams
    power = np.zeros((3, 256))
    for t in range(3):
        for s in range(streams):
            rows = terms[t, s * 128:(s + 1) * 128]
            power[t] += np.abs(np.fft.fft(rows[:, 0] + 1j * rows[:, 1], 256)) ** 2
    n_float = 2 * power[0].max()
    d_float = sorted((power[1] + power[2])[0::2])[63]
    assert np.isclose(r["n_peak_float"], n_float, rtol=1e-12) and np.isclose(r["d_rho_float"], d_float, rtol=1e-12)
    assert np.isclose(r["ratio_rel"], (stat.n_peak / stat.d_rho) / (n_float / d_float) - 1, rtol=1e-9, atol=1e-15)
    # the per-bin ratio at the peak has another denominator: it is not the v3 ratio
    per_bin = 2 * power[0][r["peak_bin_float"]] / (power[1] + power[2])[r["peak_bin_float"]]
    assert not np.isclose(per_bin, r["ratio_float"], rtol=1e-3)
