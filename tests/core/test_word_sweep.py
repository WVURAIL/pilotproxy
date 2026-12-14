"""Keep words and kept fractions of recorded fine decision v3 pairs, and the word sweep tool."""
import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from pilot_proxy.fine_decision import MISSING_ROW, MULTIPLIER_ONE, fine_keep_v3, fine_keep_word_v3, masks_from_stat
from pilot_proxy.word_sweep import (MISSING, NEVER, NOT_TESTED, HOUR_NS, keep_words, kept_counts,
                                    kept_fraction, nights, utc_hours, word_grid)

ROOT = Path(__file__).resolve().parents[2]


def test_keep_word_is_the_smallest_word_that_keeps_the_frame():
    rng = np.random.default_rng(3)
    d = rng.integers(1, 2**40, size=3000, dtype=np.uint64)
    # n on either side of whole words n 2^16 = u d, where floats cannot tell, and far from them
    u = rng.integers(60000, 140000, size=d.size)
    boundary = [int(a) * int(b) // MULTIPLIER_ONE for a, b in zip(d, u)]
    n = np.array([b + int(o) for b, o in zip(boundary, rng.integers(-2, 3, size=d.size))], dtype=np.uint64)
    words = keep_words(np.stack([n, d], axis=1))
    for a, b, w in zip(n, d, words):
        assert w == fine_keep_word_v3(int(a), int(b))
        assert fine_keep_v3(int(a), int(b), int(w)) == 1
        assert w == 1 or fine_keep_v3(int(a), int(b), int(w) - 1) == 0


def test_rows_that_are_not_a_test():
    rows = np.array([[0, MISSING_ROW], [MISSING_ROW, MISSING_ROW], [7, 0], [0, 5], [2**63, 1]], dtype=np.uint64)
    # not tested (kept at every word), missing, no decision (kept at none), n = 0 (word 1), too large for any word
    assert keep_words(rows).tolist() == [NOT_TESTED, MISSING, NEVER, 1, NEVER]


def test_kept_fraction_equals_the_masks_of_the_recorded_rows():
    rng = np.random.default_rng(8)
    d = rng.integers(1, 2**36, size=5000, dtype=np.uint64)
    n = (d.astype(np.float64) * rng.uniform(0.8, 2.2, size=d.size)).astype(np.uint64)
    rows = np.stack([n, d], axis=1)
    rows[::50] = [0, MISSING_ROW]
    rows[1::50] = [MISSING_ROW, MISSING_ROW]
    rows[2::50, 1] = 0
    words = keep_words(rows)
    grid = word_grid(65536, 131072, 4096, [72743])
    kept, present = kept_counts(words, grid)
    assert present == d.size - d.size // 50
    for word, k in zip(grid, kept):
        mask = masks_from_stat(rows, int(word))
        assert k == np.count_nonzero(mask == 0)
    assert np.allclose(kept_fraction(words, grid), kept / present)
    assert np.isnan(kept_fraction(np.array([MISSING]), [65536])).all()


def test_hours_and_nights():
    # 2026-12-01 06:00 UTC is 22:02 local mean solar time at DRAO on the evening of 30 November
    t = int(np.datetime64("2026-12-01T06:00:00", "ns").astype(np.int64))
    times = np.array([t, t + 13 * HOUR_NS, t + 14 * HOUR_NS, -1])
    assert utc_hours(times).tolist() == [6, 19, 20, -1]
    # solar noon at DRAO is near 19:58 UTC, so the night of 1 December starts between 19:00 and 20:00 UTC
    assert nights(times).tolist() == ["2026-11-30", "2026-11-30", "2026-12-01", ""]


def test_word_grid():
    assert word_grid(10, 20, 5, [12, 15]).tolist() == [10, 12, 15, 20]
    with pytest.raises(ValueError):
        word_grid(0, 20, 5)


def _write_window(path, seq, rows, freqs):
    with h5py.File(path, "w") as handle:
        data = handle.create_dataset("dtv_stat", data=rows)
        data.attrs.update(fpga_seq_num=seq, fpga_seq_time_nsec=1_800_000_000 * 10**9 + seq * 5120,
                          coarse_freq=np.array(freqs))


def test_sweep_tool_on_a_pathfinder_run(tmp_path):
    pytest.importorskip("hdf5plugin")
    pytest.importorskip("matplotlib")
    dtv = tmp_path / "dtv"
    dtv.mkdir()
    blocks = 8
    rows = np.zeros((blocks, 2, 2), np.uint64)
    rows[:, :, 1] = 1000
    rows[:, 0, 0] = [1000, 1100, 1200, 1300, 1400, 1500, 1600, 2100]   # keep words ceil(2^16 n / d)
    rows[0, 1] = [0, MISSING_ROW]                                      # the control untested in one block
    rows[1, 1] = [MISSING_ROW, MISSING_ROW]                            # and missing in another
    _write_window(dtv / "dtv_stat.0.h5", 0, rows, [2531, 3115])
    # the same window again, as a combined file beside the recv files holds it, is counted once
    (dtv / "combined").mkdir()
    _write_window(dtv / "combined" / "dtv_stat.1.h5", 0, rows, [2531, 3115])
    out = tmp_path / "sweep"
    subprocess.run([sys.executable, str(ROOT / "tools" / "sweep_dtv_words.py"), "--dtv-dir", str(dtv),
                    "--channels", "2531", "3115", "--words", "78644", "--word-min", "65536", "--word-max", "131072",
                    "--word-step", "65536", "--output-dir", str(out)], check=True, capture_output=True)
    sweep = json.loads((out / "sweep.json").read_text())
    assert sweep["grid_extra_words"] == [78644] and sweep["keep_word_quantile_method"] == "numpy higher"
    report = {r["channel"]: r for r in sweep["channels"]}
    # 78644 = ceil(1.2 * 2^16): the first three frames of 2531
    assert report[2531]["frames"] == blocks and report[2531]["kept_fraction"] == {"78644": 3 / 8}
    assert report[3115]["frames"] == blocks - 1 and report[3115]["missing_blocks"] == 1
    assert report[3115]["not_tested"] == 1
    lines = (out / "sweep.csv").read_text().splitlines()
    assert "2531,18,all,131072,2.000000,8,7,0.875000" in lines            # 2100 / 1000 > 2: one frame flagged
    assert (out / "sweep.png").exists()

    # a pilot missing from the run is reported, and the sweep fails
    missing = tmp_path / "missing"
    result = subprocess.run([sys.executable, str(ROOT / "tools" / "sweep_dtv_words.py"), "--dtv-dir", str(dtv),
                             "--channels", "2531", "2869", "--output-dir", str(missing)],
                            capture_output=True, text=True)
    assert result.returncode == 1 and "no frames for freq_ids [2869]" in result.stderr
    report = {r["channel"]: r for r in json.loads((missing / "sweep.json").read_text())["channels"]}
    assert report[2869]["frames"] == 0 and report[2531]["frames"] == blocks


def test_sweep_tool_on_chime_raw_files(tmp_path):
    from chime_raw import write_raw

    rows = np.zeros((4, 16, 2), np.uint64)
    rows[:] = [0, MISSING_ROW]
    rows[:, 3] = [[1000, 1000], [1500, 1000], [3000, 1000], [0, 0]]
    freqs = list(range(612, 628))
    write_raw(tmp_path / "cn01_dtv_stat_n0_0000000.raw", "stat", [i * 16384 for i in range(4)], freqs, rows,
              times=[(1_800_000_000 + i, 0) for i in range(4)])
    out = tmp_path / "sweep"
    subprocess.run([sys.executable, str(ROOT / "tools" / "sweep_dtv_words.py"), "--chime-dir", str(tmp_path),
                    "--channels", "615", "--words", "98304", "--output-dir", str(out)], check=True,
                   capture_output=True)
    report = json.loads((out / "sweep.json").read_text())["channels"][0]
    # words 65536 and 98304 keep the first two; the frame with d_rho = 0 is kept by none
    assert report["frames"] == 4 and report["no_decision"] == 1 and report["kept_fraction"] == {"98304": 0.5}
    assert report["frames_without_time"] == 0


def test_a_single_row_decides_as_it_does_in_a_batch():
    row = [3, 1]  # keep word exactly 3 * 2**16, on the integer path
    for word in (3 * MULTIPLIER_ONE - 1, 3 * MULTIPLIER_ONE):
        assert int(masks_from_stat(row, word)) == int(masks_from_stat([row], word)[0])
    assert int(keep_words(row)) == int(keep_words([row])[0]) == 3 * MULTIPLIER_ONE


@pytest.mark.parametrize("stat", [
    [[1.5, 1]],                                     # a fraction cast to 1
    [[-1, -1]],                                     # -1 cast to MISSING_ROW
    np.array([[-1, 5]], dtype=np.int64),
    np.ma.array([[9, 1]], mask=[[True, True]]),     # a masked sample read as a decided row
])
def test_recorded_rows_that_a_cast_would_change_are_refused(stat):
    with pytest.raises(ValueError, match="stat rows"):
        masks_from_stat(stat, MULTIPLIER_ONE)
    with pytest.raises(ValueError, match="stat rows"):
        keep_words(stat)


def test_rows_that_hold_the_sentinels_as_python_integers_still_decide():
    rows = [[0, MISSING_ROW], [MISSING_ROW, MISSING_ROW], [5, 1]]
    assert masks_from_stat(rows, MULTIPLIER_ONE).tolist() == [0, -1, 1]
    assert keep_words(rows).tolist() == [NOT_TESTED, MISSING, 5 * MULTIPLIER_ONE]


def test_the_grid_cannot_reach_the_never_sentinel():
    words = np.array([5, NEVER])  # NEVER: no decision, or no word keeps the frame
    assert kept_counts(words, [NEVER - 1])[0].tolist() == [1]
    for grid in ([NEVER], [0, 5]):
        with pytest.raises(ValueError, match="grid words"):
            kept_counts(words, grid)
