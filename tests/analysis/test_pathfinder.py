"""Synthetic, offline checks of Pathfinder v3 diagnostics."""
import numpy as np
import pytest

from pilotproxy.analysis.pathfinder import compare_stat_window, mask_rates
from pilotproxy.fine_decision import MISSING_ROW as M
from pilotproxy.word_sweep import HOUR_NS


def test_stat_comparison_accounts_for_every_block():
    fine = np.ones((7, 3, 256), dtype=np.uint64)
    fine[0, 0, 3] = 5                       # an odd target bin can be the maximum
    fine[0, 1:, 1::2] = 100                 # odd reference bins are ignored
    fine[1, 1:, :] = 0
    fine[[2, 4]] = M
    rows = [[10, 2], [2, 0], [M, M], [M, M], [2, 2], [0, M], [2, 3]]
    assert compare_stat_window(rows, fine) == {
        "blocks": 7, "missing_both": 1, "missing_stat_only": 1,
        "missing_fine_only": 1, "untested_with_fine": 1, "compared": 3,
        "differing": 1, "compared_without_decision": 1,
    }


def test_stat_reference_never_wraps_uint64():
    fine = np.ones((1, 3, 256), dtype=np.uint64)
    fine[0, 0, 0] = 1 << 63
    assert compare_stat_window([[0, 2]], fine)["differing"] == 1


def test_stat_refuses_misaligned_or_converted_powers():
    fine = np.ones((2, 3, 256), dtype=np.uint64)
    with pytest.raises(ValueError):
        compare_stat_window([[2, 2]], fine)
    for invalid in (fine.astype(float), np.ma.array(fine)):
        with pytest.raises(ValueError):
            compare_stat_window([[2, 2], [2, 2]], invalid)


def rates(rows, times):
    return mask_rates(rows, times, 65536, latitude_deg=0, longitude_deg_east=0)


def test_mask_rates_preserve_dates_and_detector_conventions():
    rows = [[2, 2], [0, M], [3, 2], [0, 0], [M, M], [2, 2]]
    report = rates(rows, [0, 1, 12 * HOUR_NS, 24 * HOUR_NS, -1, -1])
    assert report["missing"] == report["without_time"] == 1
    assert report["overall"] == {"blocks": 4, "masked": 2, "fraction": 0.5}
    assert report["night"]["fraction"] == 1 / 3
    assert report["day"]["fraction"] == 1
    assert {h: r["fraction"] for h, r in report["by_utc_hour"].items()} == {0: 0, 12: 1, 24: 1}


def test_mask_rates_empty_and_invalid_inputs():
    report = rates([[M, M]], [0])
    assert report["by_utc_hour"] == {}
    for key in ("overall", "night", "day"):
        assert report[key] == {"blocks": 0, "masked": 0, "fraction": None}
    for times in ([1, 2], [1.25], np.ma.array([1])):
        with pytest.raises(ValueError):
            rates([[2, 2]], times)
    with pytest.raises(ValueError):
        mask_rates([[2, 2]], [0], 65536, latitude_deg=91, longitude_deg_east=0)
