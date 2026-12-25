"""Offline checks of Pathfinder fine decision v3 recordings, one channel at a time."""
from __future__ import annotations

import numpy as np

from pilotproxy.fine_decision import (
    FINE_BINS,
    MISSING_ROW,
    fine_stat_v3,
    masks_from_stat,
    stat_rows,
)
from pilotproxy.sun import is_night
from pilotproxy.word_sweep import HOUR_NS


def compare_stat_window(stat, fine_powers) -> dict[str, int]:
    """Compare one aligned pair of dtv_stat and dtv_fine_powers windows.

    Match the acquisition, receiver channel and fpga_seq_num before calling.
    Missing blocks and untested rows are counted separately. Use the exact
    Python reference on every comparable block, including zero denominators.
    A window with zero comparisons supplies no evidence of agreement.
    """
    rows = stat_rows(stat)
    powers = np.asarray(fine_powers)
    if rows.ndim != 2 or powers.shape != (len(rows), 3, FINE_BINS):
        raise ValueError("expected aligned stat [N, 2] and fine powers [N, 3, 256]")
    if np.ma.isMaskedArray(fine_powers) or powers.dtype != np.uint64:
        raise ValueError("fine powers must be unmasked uint64")

    missing_stat = np.all(rows == MISSING_ROW, axis=1)
    missing_fine = np.all(powers == MISSING_ROW, axis=(1, 2))
    untested = (rows[:, 0] == 0) & (rows[:, 1] == MISSING_ROW)
    comparable = ~(missing_stat | missing_fine | untested)
    differing = 0
    for i in np.flatnonzero(comparable):
        ref = fine_stat_v3(powers[i])
        differing += (ref.n_peak, ref.d_rho) != (int(rows[i, 0]), int(rows[i, 1]))
    return {
        "blocks": len(rows),
        "missing_both": int((missing_stat & missing_fine).sum()),
        "missing_stat_only": int((missing_stat & ~missing_fine).sum()),
        "missing_fine_only": int((missing_fine & ~missing_stat).sum()),
        "untested_with_fine": int((untested & ~missing_fine).sum()),
        "compared": int(comparable.sum()),
        "differing": differing,
        "compared_without_decision": int((comparable & (rows[:, 1] == 0)).sum()),
    }


def mask_rates(stat, times_ns, word_q16: int, *, latitude_deg: float, longitude_deg_east: float) -> dict:
    """Summarize DtvRfiMask rejections per UTC date and hour and by solar day/night.

    Pass one channel from run_files.pathfinder_pairs and the applied bundle word.
    Fractions include untested rows as kept and no-decision rows as masked.
    Missing rows and frames without Unix time are excluded and counted.
    Each hourly key counts hours since the Unix epoch, preserving separate dates.
    An empty group has a null fraction.
    """
    masks = masks_from_stat(stat, word_q16)
    times = np.asarray(times_ns)
    if masks.ndim != 1 or times.shape != masks.shape or times.dtype.kind not in "iu" or np.ma.isMaskedArray(times_ns):
        raise ValueError("expected one integer Unix time in ns per stat row")
    if not (-90 <= latitude_deg <= 90 and -180 <= longitude_deg_east <= 180):
        raise ValueError("site latitude or longitude outside geographic bounds")

    present = masks >= 0
    use = present & (times >= 0)
    times, rejected = times[use], masks[use]
    night = is_night(times / 1e9, latitude_deg, longitude_deg_east)
    hours, group, totals = np.unique(times // HOUR_NS, return_inverse=True, return_counts=True)
    masked = np.bincount(group, weights=rejected, minlength=len(hours))

    def rate(count, total):
        count, total = int(count), int(total)
        return {"blocks": total, "masked": count, "fraction": count / total if total else None}

    return {
        "word_q16": int(word_q16),
        "missing": int((~present).sum()),
        "without_time": int((present & ~use).sum()),
        "overall": rate(rejected.sum(), len(rejected)),
        "night": rate(rejected[night].sum(), night.sum()),
        "day": rate(rejected[~night].sum(), (~night).sum()),
        "by_utc_hour": {int(h): rate(k, n) for h, k, n in zip(hours, masked, totals)},
    }
