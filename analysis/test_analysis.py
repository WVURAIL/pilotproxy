"""The run-analysis tools on synthetic records."""
import csv

import numpy as np
import pytest

from relay import messages as msg

from . import gate_check, mask_onoff, replay_reference, shadow
from . import records as rec
from . import synthetic as syn

PF, CH = msg.PATHFINDER, msg.CHIME_UPGRADE
N_PF, N_CH = msg.FRAME_LENGTH[PF], msg.FRAME_LENGTH[CH]
T = msg.FRAME_SECONDS
SEQ0 = 1000 * N_PF


# ---------------------------------------------------------------- records

def test_flags_follow_the_keep_test_exactly():
    word = syn.WORD
    d = 1 << 40
    at = word * d // 65536  # n_peak 2^16 <= word d exactly at the boundary
    stat = np.array([[at, d], [at + 1, d], [5, 0], [0, 2**64 - 1], [2**63, 1]], np.uint64)
    assert rec.flags(stat, word).tolist() == [False, True, True, True, True]
    assert [msg.decide(tuple(map(int, p)), word) != msg.KEEP for p in stat] == rec.flags(stat, word).tolist()


def test_frames_count_even_odd_pairs_from_the_origin():
    seq = SEQ0 + N_PF * np.arange(12)
    flag = np.zeros(12, bool)
    flag[[1, 4, 5, 9]] = True  # pairs (0,1), (4,5), (8,9) skipped
    f = rec.Frames(seq, flag, SEQ0, N_PF)
    assert f.pairs(SEQ0, 12 * N_PF) == (6, 3, 0)
    assert f.pairs(SEQ0 + 4 * N_PF, 4 * N_PF) == (2, 1, 0)
    g = rec.Frames(seq, flag, SEQ0 - N_PF, N_PF)  # the other parity: (1,2), (3,4), (5,6), (9,10) skipped
    assert g.pairs(SEQ0 - N_PF, 12 * N_PF) == (6, 4, 1)  # (-1, 0) has no frame -1


def test_load_n2_reads_both_layouts(tmp_path):
    for inst, freqs in ((PF, [2869, 2870]), (CH, [614, 613])):
        path = tmp_path / f"n2_{inst}.h5"
        dtv = np.array([[0, 2 * 8192], [0, 0]])
        syn.write_n2(path, inst, freqs, [0, 100_000], [100_000, 100_000], dtv, [[0, 1], [0, 1]],
                     power=[[2.0, 3.0], [1.0, 1.0]], pl=[[0, 5], [0, 0]])
        n2 = rec.load_n2([str(path)], inst, power=True)
        assert sorted(n2) == sorted(freqs)
        assert n2[freqs[0]]["dtv"].tolist() == [0, 2 * 8192]
        assert n2[freqs[0]]["power"].tolist() == [2.0, 3.0]


# ---------------------------------------------------------------- P1b

PF_BUNDLE = syn.bundle({18: 2531, 29: 2869}, control=3115)


def p1b_run(tmp_path, bins=8, frames_per_bin=10, corrupt=None, other_dtv=False, stall=0):
    """Pilots 2531 and 2869 on one pipeline with 2532; N2 bins alternate mask off and on."""
    n = bins * frames_per_bin
    seq = SEQ0 + N_PF * np.arange(n)
    stat = np.stack([syn.pairs(n, 1), syn.pairs(n, 2), syn.pairs(n, 3)], axis=1)
    syn.write_pairs(tmp_path / "stat.npz", seq, [2531, 2869, 3115], stat)
    freqs = [2531, 2532, 2869, 3115]
    start = SEQ0 + N_PF * frames_per_bin * np.arange(bins)
    enabled = np.tile(np.arange(bins) % 2, (len(freqs), 1))
    dtv = np.zeros((len(freqs), bins), np.int64)
    for j, k in enumerate((2531, 2869)):
        skip = syn.pair_skips(~rec.flags(stat[:, j], syn.WORD))
        dtv[freqs.index(k)] = skip.reshape(bins, -1).sum(axis=1) * N_PF * (np.arange(bins) % 2)
    if corrupt:
        dtv[freqs.index(2869), corrupt] += 2 * N_PF
    if other_dtv:
        dtv[freqs.index(2532), 1] = 2 * N_PF
    syn.write_n2(tmp_path / "n2.h5", PF, freqs, start, [frames_per_bin * N_PF] * bins, dtv, enabled)
    syn.write_bundle(tmp_path / "b.json", PF_BUNDLE)
    with open(tmp_path / "m.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_ns", "metric", "freq_id", "reason", "value"])
        w.writerow([1, "kotekan_N2accumulate_skipped_frames", 2532, "dtv", 0])
        w.writerow([1, "kotekan_N2accumulate_skipped_frames", 2869, "dtv", 3])
        w.writerow([1, "kotekan_N2accumulate_dtv_gate_correlation_buffer_full_total", "", "", stall])
    return gate_check.main(["--bundle", str(tmp_path / "b.json"), "--stat", str(tmp_path / "stat.npz"),
                            "--n2", str(tmp_path / "n2.h5"), "--metrics", str(tmp_path / "m.csv"),
                            "--out", str(tmp_path / "r.json")])


def test_gate_check_passes_when_skips_equal_flagged_pairs(tmp_path):
    assert p1b_run(tmp_path) == 0


@pytest.mark.parametrize("fault", [dict(corrupt=3), dict(corrupt=2), dict(other_dtv=True), dict(stall=1)])
def test_gate_check_fails(tmp_path, fault):
    """An extra skipped pair in a mask-on bin, any skip in a mask-off bin, a skip on another bin, a stall."""
    assert p1b_run(tmp_path, **fault) == 1


# ---------------------------------------------------------------- P3

def replay(tmp_path, case="clean", n=1200, frames_per_bin=20, mask_control=False):
    tmp_path.mkdir(parents=True, exist_ok=True)
    seq = SEQ0 + N_PF * np.arange(n)
    stat = np.stack([syn.pairs(n, 4), syn.pairs(n, 5), syn.pairs(n, 6)], axis=1)
    syn.write_pairs(tmp_path / "stat.npz", seq, [2531, 2869, 3115], stat)
    layout = {"pilots": [2531, 2869, 3115], "sister": [2532, 2870, 2900, 1000, 3116]}
    s = replay_reference.run(PF, PF_BUNDLE, [str(tmp_path / "stat.npz")], layout, case, frames_per_bin,
                             tmp_path / "ref", mask_control)
    return s, stat, np.load(tmp_path / "ref" / "sister.npz"), np.load(tmp_path / "ref" / "pilots.npz")


def test_replay_clean_sisters_follow_their_pilots(tmp_path):
    s, stat, sister, pilots = replay(tmp_path)
    keep18, keep29 = ~rec.flags(stat[:, 0], syn.WORD), ~rec.flags(stat[:, 1], syn.WORD)
    assert sister["gate"][:, 0].tolist() == keep18.tolist() == pilots["gate"][:, 0].tolist()
    assert sister["gate"][:, 1].tolist() == keep29.tolist() == pilots["gate"][:, 1].tolist()
    assert sister["gate"][:, 3].all()  # 1000 lies in no channel
    assert pilots["gate"][:, 2].all()  # the control is not decided without mask_control
    assert sister["gate"][:, 4].all() and (sister["codes"][:, 4] == msg.NOT_RELAYED).all()
    assert set(s["pipelines"]["sister"]["codes"]) <= {"kept", "dtv", "not-relayed"}
    skips = syn.pair_skips(keep29.astype(np.uint8)).reshape(-1, 20).sum(axis=1) // 2
    assert sister["dtv_pairs"][:, 1].tolist() == skips.tolist()


def test_replay_masked_control_gates_its_sisters(tmp_path):
    s, stat, sister, pilots = replay(tmp_path, mask_control=True)
    keep37 = ~rec.flags(stat[:, 2], syn.WORD)
    assert sister["gate"][:, 4].tolist() == keep37.tolist() == pilots["gate"][:, 2].tolist()
    assert sister["gate"][:, :4].tolist() == replay(tmp_path / "off")[2]["gate"][:, :4].tolist()
    skips = syn.pair_skips(keep37.astype(np.uint8)).reshape(-1, 20).sum(axis=1) // 2
    assert sister["dtv_pairs"][:, 4].tolist() == skips.tolist()


def test_replay_drop2_masks_the_frames_both_lost_packets_carried(tmp_path):
    s, stat, sister, pilots = replay(tmp_path, "drop2")
    keep29 = ~rec.flags(stat[:, 1], syn.WORD)
    lost = np.zeros(keep29.size, bool)
    lost[[i for i in range(50, keep29.size, 50)]] = True  # packets i and i + 1 lost: frame i has no decision
    assert sister["gate"][:, 1].tolist() == (keep29 & ~lost).tolist()
    assert pilots["gate"][:, 1].tolist() == keep29.tolist()  # the pilot bin keeps its local decision
    codes = s["pipelines"]["sister"]["codes"]
    assert codes.get("gap", 0) + codes.get("timeout", 0) == 2 * lost.sum()


def test_replay_reorder_changes_nothing_and_n2_check(tmp_path):
    clean = replay(tmp_path / "a")[2]["gate"]
    _, _, sister, _ = replay(tmp_path / "b", "reorder")
    assert sister["gate"].tolist() == clean.tolist()
    freqs = sister["coarse_freq"].tolist()
    dtv = 2 * N_PF * sister["dtv_pairs"].T
    path = tmp_path / "replay.h5"
    starts = sister["bin_start"]
    syn.write_n2(path, PF, freqs, starts, [20 * N_PF] * starts.size, dtv, np.ones(dtv.shape))
    assert replay_reference.check_n2(PF, tmp_path / "b" / "ref", [str(path)])["failed"] == []
    dtv[1, 3] += 2 * N_PF
    syn.write_n2(path, PF, freqs, starts, [20 * N_PF] * starts.size, dtv, np.ones(dtv.shape))
    assert len(replay_reference.check_n2(PF, tmp_path / "b" / "ref", [str(path)])["failed"]) == 1


# ---------------------------------------------------------------- P2 / C3

def shadow_records(tmp_path, case="clean", lag=0.005, wrong=False, mask_control=False, wrong_column=1):
    _, stat, sister, _ = replay(tmp_path, case, mask_control=mask_control)
    codes = sister["codes"].copy()
    if wrong:
        i = int(np.flatnonzero(rec.flags(stat[:, min(wrong_column, 2)], syn.WORD))[0])
        codes[i, wrong_column] = msg.KEPT
    n = codes.shape[0]
    channels = [18, 29, 37] if mask_control else [18, 29]
    t_write = T * np.arange(n)
    t_arr = np.stack([t_write + lag] * len(channels), axis=1)
    rec.save_receiver(tmp_path / "sister.npz", "sister", sister["coarse_freq"], sister["seq"], codes, channels,
                      t_write, t_arr)
    return shadow.run(PF, PF_BUNDLE, [str(tmp_path / "stat.npz")], [str(tmp_path / "sister.npz")],
                      mask_control=mask_control)


def test_shadow_passes_a_clean_run(tmp_path):
    r = shadow_records(tmp_path)
    assert all(r["checks"].values()), r["checks"]
    assert r["channels"]["29"]["frames"] == 1200 and r["channels"]["29"]["wrong_bit"] == 0


def test_shadow_checks_the_masked_control_like_a_relayed_channel(tmp_path):
    r = shadow_records(tmp_path, mask_control=True)
    assert all(r["checks"].values()), r["checks"]
    assert r["channels"]["37"]["frames"] == 1200 and r["channels"]["37"]["wrong_bit"] == 0
    assert "37" not in shadow_records(tmp_path / "off")["channels"]
    r = shadow_records(tmp_path / "wrong", mask_control=True, wrong=True, wrong_column=4)
    assert r["channels"]["37"]["wrong_bit"] == 1 and not r["checks"]["every received bit equals the pilot's decision"]


@pytest.mark.parametrize("kw, failed", [
    (dict(wrong=True), "every received bit equals the pilot's decision"),
    (dict(case="drop2"), "rule-masked frames at most 1e-05 per channel"),
    (dict(lag=0.05), "lag p99.9 under one frame"),
])
def test_shadow_fails(tmp_path, kw, failed):
    r = shadow_records(tmp_path, **kw)
    assert [k for k, ok in r["checks"].items() if not ok] == [failed]


# ---------------------------------------------------------------- C4

CH_BUNDLE = syn.bundle({29: 614}, control=491)


def c4_run(tmp_path, removed=True, bins=12, per_bin=40):
    n = bins * per_bin
    seq = SEQ0 // N_PF * N_CH + N_CH * np.arange(n)
    stat = syn.pairs(n, 7, keep_share=0.6)
    syn.write_pairs(tmp_path / "stat.npz", seq, [614], stat[:, None])
    channel = [k for k in range(590, 625) if 29 in msg.bin_channels(CH, k)]
    keep = ~rec.flags(stat, syn.WORD)
    skip = syn.pair_skips(keep.astype(np.uint8))
    on = np.arange(bins) % 2 == 1
    x = rec.ratio(stat) - 1
    rng = np.random.default_rng(8)
    power, dtv = [], []
    for k in channel:
        p = np.empty(bins)
        for b in range(bins):
            use = slice(b * per_bin, (b + 1) * per_bin)
            frames = ~skip[use] if on[b] and removed else np.ones(per_bin, bool)
            p[b] = 10.0 * (1 + rng.normal(0, 1e-4)) + (40.0 * x[use][frames].mean() if k == 614 else 0)
        power.append(p)
        dtv.append(skip.reshape(bins, -1).sum(axis=1) * N_CH * on)
    control = [k for k in range(470, 500) if 37 in msg.bin_channels(CH, k) and k not in channel]
    power += [np.full(bins, 10.0)] * len(control)
    dtv += [np.zeros(bins, np.int64)] * len(control)
    freqs = channel + control
    start = seq[0] + N_CH * per_bin * np.arange(bins)
    syn.write_n2(tmp_path / "n2.h5", CH, freqs, start, [per_bin * N_CH] * bins, dtv,
                 np.tile(on, (len(freqs), 1)), power=power)
    return mask_onoff.run(CH, CH_BUNDLE, [str(tmp_path / "stat.npz")], [str(tmp_path / "n2.h5")], out_dir=tmp_path)


def test_c4_passes_when_the_channel_is_gated_and_the_line_removed(tmp_path):
    r = c4_run(tmp_path)
    ch = r["channels"]["29"]
    assert ch["row4_pass"] and ch["row5"]["agrees"] and ch["row5"]["far_below"], ch["row5"]
    assert ch["row4"]["614"]["on"]["excised"] == ch["row4"]["614"]["on"]["flagged"] > 0
    assert r["checks"]["row 4 and row 5 pass on every channel"]


def test_c4_bin_flags_gate_the_control_s_bins_only_with_mask_control():
    seq = SEQ0 + N_PF * np.arange(4)
    flags29, flags37 = np.array([0, 1, 0, 0], bool), np.array([0, 0, 1, 0], bool)
    control_sister = 491 - 1
    off = {29: (seq, flags29)}
    on = {29: (seq, flags29), 37: (seq, flags37)}
    assert mask_onoff.bin_flags(control_sister, CH, off, []) is None
    assert mask_onoff.bin_flags(control_sister, CH, on, [])[1].tolist() == flags37.tolist()
    assert mask_onoff.bin_flags(614, CH, on, [])[1].tolist() == flags29.tolist()
    words = rec.bundle_words(CH_BUNDLE, mask_control=True)
    assert words == {614: (29, syn.WORD), 491: (37, syn.WORD)} and 491 not in rec.bundle_words(CH_BUNDLE)


def test_c4_fails_when_the_line_stays(tmp_path):
    r = c4_run(tmp_path, removed=False)
    assert r["channels"]["29"]["row4_pass"] and not r["channels"]["29"]["row5"]["agrees"]
    assert not r["checks"]["row 4 and row 5 pass on every channel"]
