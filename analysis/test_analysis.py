"""The run-analysis tools on synthetic records."""
import csv
import json

import numpy as np
import pytest

from relay import messages as msg
from relay.receiver import Receiver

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


def chime_counts(seed=9, F=3, T=6):
    """Random counts on CHIME's 240-frame bins, fractions both sides of 1/2; frame 2 of freq 1 not added."""
    rng = np.random.default_rng(seed)
    length = 240 * N_CH
    valid = rng.integers(0, length + 1, (F, T))
    valid[0, :2] = [length, 0]
    rfi = rng.integers(0, length - valid + 1)
    added = np.ones((F, T), bool)
    added[1, 2] = False
    start = SEQ0 // N_PF * N_CH + length * np.arange(T)
    return [614, 613, 491], start, length, valid, rfi, 1 + rng.random((F, T)), added


@pytest.mark.parametrize("fmt", ["archive", "archive-stacked", "raw"])
def test_load_n2_reads_chime_s_archive_and_raw_files(tmp_path, fmt):
    freqs, start, length, valid, rfi, power, added = chime_counts()
    if fmt == "raw":
        syn.write_chime_raw(tmp_path / "vis", freqs, start, length, valid, rfi, power, added)
        paths = [str(tmp_path / "vis.*")]
    else:
        syn.write_chime_archive(tmp_path / "a.h5", freqs, start[:4], length, valid[:, :4], rfi[:, :4], power[:, :4],
                                added[:, :4], stack=fmt.endswith("stacked"))
        syn.write_chime_archive(tmp_path / "b.h5", freqs, start[4:], length, valid[:, 4:], rfi[:, 4:], power[:, 4:],
                                added[:, 4:], stack=fmt.endswith("stacked"))
        paths = [str(tmp_path / "*.h5")]
    assert {rec.n2_format(p) for p in rec.expand(paths)} == {fmt.split("-")[0]}
    n2 = rec.load_n2(paths, CH, power=True)
    for f, k in enumerate(freqs):
        a, keep = n2[k], added[f]
        assert a["start"].tolist() == start[keep].tolist() and (a["length"] == length).all()
        assert a["valid"].tolist() == valid[f][keep].tolist()  # exact through the float32 fractions
        assert a["rfi_only"].tolist() == rfi[f][keep].tolist()
        assert a["pl_dtv"].tolist() == (length - valid[f] - rfi[f])[keep].tolist()
        assert np.isnan(a["dtv"]).all() and np.isnan(a["pl"]).all() and np.isnan(a["enabled"]).all()
        assert np.allclose(a["power"], power[f][keep])
    frame0, seq_ns = rec.n2_timebase(paths)
    assert seq_ns == syn.SEQ_NS and abs(frame0 - syn.FRAME0_NS) < (1 if fmt == "raw" else 500)


def test_archive_sample_length_is_the_step_of_fpga_count():
    assert rec.archive_sample_ticks([0, 3 * N_CH, 9 * N_CH], N_CH) == 3 * N_CH  # a sample missing
    with pytest.raises(ValueError):
        rec.archive_sample_ticks([0, 3 * N_CH, 7 * N_CH], N_CH)  # bins of different lengths
    with pytest.raises(ValueError):
        rec.archive_sample_ticks([0], N_CH)


def test_load_pairs_reads_kotekan_s_dtv_stat_hdf5_files(tmp_path):
    """recv's one-frame files through pilotproxy's reader: the frames of a window follow its fpga_seq_num by N_f,
    an unused column (coarse_freq -1) is dropped, and a window that two files hold is read once."""
    pytest.importorskip("pilot_proxy.run_files")
    import h5py

    stat = np.stack([syn.pairs(6, 1), syn.pairs(6, 2), syn.pairs(6, 3)], axis=1)
    for name, first, rows in (("dtv_stat.00000001.h5", 0, stat[:4]), ("dtv_stat.00000002.h5", 4, stat[4:]),
                              ("dtv_stat.00000003.h5", 4, stat[4:])):
        with h5py.File(tmp_path / name, "w") as h:
            d = h.create_dataset("dtv_stat", data=rows)
            d.attrs["fpga_seq_num"] = SEQ0 + first * N_PF
            d.attrs["fpga_seq_time_nsec"] = syn.seq_time(SEQ0 + first * N_PF)
            d.attrs["coarse_freq"] = np.array([2531, -1, 2869], np.int32)
    pairs = rec.load_pairs([str(tmp_path / "dtv_stat.*.h5")], N_PF)
    assert sorted(pairs) == [2531, 2869]
    for col, k in ((0, 2531), (2, 2869)):
        seq, rows = pairs[k]
        assert seq.tolist() == (SEQ0 + N_PF * np.arange(6)).tolist() and seq.dtype == np.int64
        assert rows.tolist() == stat[:, col].tolist() and rows.dtype == np.uint64
    syn.write_pairs(tmp_path / "stat.npz", SEQ0 + N_PF * np.arange(6), [2531, -1, 2869], stat)
    same = rec.load_pairs([str(tmp_path / "stat.npz")], N_PF)  # the .npz form of the same frames
    assert all((same[k][0] == pairs[k][0]).all() and (same[k][1] == pairs[k][1]).all() for k in pairs)


# ---------------------------------------------------------------- P1b

PF_BUNDLE = syn.bundle({18: 2531, 29: 2869}, control=3115)


def p1b_run(tmp_path, bins=8, frames_per_bin=10, corrupt=None, other_dtv=False, stall=0, dead=None, pl=0,
            keep_share=0.8, others=(2532, 3115), schedule=None):
    """Pilots 2531 and 2869 on one pipeline with 2532; N2 bins alternate mask off and on. dead: the gate of 2869
    skips nothing in these bins; pl: the ticks 2869 loses in each of them. keep_share 1: the pilots flag no frame.
    others: the bins in the N2 file beside the pilots'. schedule: a function of the bin starts giving the rows of
    a --schedule file, checked in place of the metrics."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    n = bins * frames_per_bin
    seq = SEQ0 + N_PF * np.arange(n)
    stat = np.stack([syn.pairs(n, 1, keep_share), syn.pairs(n, 2, keep_share), syn.pairs(n, 3, keep_share)], axis=1)
    syn.write_pairs(tmp_path / "stat.npz", seq, [2531, 2869, 3115], stat)
    freqs = sorted({2531, 2869, *others})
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
    lost = np.zeros((len(freqs), bins), np.int64)
    if dead is not None:
        dtv[freqs.index(2869), dead] = 0
        lost[freqs.index(2869), dead] = pl
    syn.write_n2(tmp_path / "n2.h5", PF, freqs, start, [frames_per_bin * N_PF] * bins, dtv, enabled, pl=lost)
    syn.write_bundle(tmp_path / "b.json", PF_BUNDLE)
    with open(tmp_path / "m.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_ns", "metric", "freq_id", "reason", "value"])
        w.writerow([1, "kotekan_N2accumulate_skipped_frames", 2532, "dtv", 0])
        w.writerow([1, "kotekan_N2accumulate_skipped_frames", 2869, "dtv", 3])
        w.writerow([1, "kotekan_N2accumulate_dtv_gate_correlation_buffer_full_total", "", "", stall])
    args = ["--bundle", str(tmp_path / "b.json"), "--stat", str(tmp_path / "stat.npz"), "--n2",
            str(tmp_path / "n2.h5"), "--out", str(tmp_path / "r.json")]
    if schedule is None:
        return gate_check.main(args + ["--metrics", str(tmp_path / "m.csv")])
    syn.write_schedule(tmp_path / "s.csv", schedule(start))
    return gate_check.main(args + ["--schedule", str(tmp_path / "s.csv")])


def p1b_report(tmp_path):
    with open(tmp_path / "r.json") as f:
        return json.load(f)


def test_gate_check_passes_when_skips_equal_flagged_pairs(tmp_path):
    assert p1b_run(tmp_path) == 0


@pytest.mark.parametrize("fault", [dict(corrupt=3), dict(corrupt=2), dict(other_dtv=True), dict(stall=1),
                                   dict(dead=[3], pl=2 * N_PF - 1)])
def test_gate_check_fails(tmp_path, fault):
    """An extra skipped pair in a mask-on bin, any skip in a mask-off bin, a skip on another bin, a stall, a mask-on
    bin with no skip that lost less than a pair's ticks."""
    assert p1b_run(tmp_path, **fault) == 1


def test_gate_check_leaves_out_a_mask_on_bin_that_lost_a_pair_s_ticks(tmp_path):
    """The gate of 2869 skips nothing. Packet loss of the flagged pairs' ticks hides that under the lower bound,
    expected - pl: such a bin is unchecked, not passed, and with every mask-on bin unchecked the check fails."""
    on = [1, 3, 5, 7]
    assert not rec.unchecked(dict(dtv=[0.0], pl=[2 * N_PF - 1], excision=[False]), 0, "on", 4 * N_PF, {}, 2 * N_PF)
    assert p1b_run(tmp_path, dead=on[:1], pl=10 * N_PF) == 0  # a whole bin lost: one bin left out, the others pass
    assert p1b_run(tmp_path, dead=on[:1], pl=2 * N_PF) == 0  # one pair's ticks lost is enough to leave it out
    r = gate_check.run(PF, PF_BUNDLE, [str(tmp_path / "stat.npz")], [str(tmp_path / "n2.h5")])["pilots"]["2869"]
    assert r["unchecked"] == r["lossy"] == 1 and r["on"]["bins"] == 3 and r["on"]["failed"] == 0
    assert p1b_run(tmp_path, dead=on, pl=10 * N_PF) == 1
    r = gate_check.run(PF, PF_BUNDLE, [str(tmp_path / "stat.npz")], [str(tmp_path / "n2.h5")])
    assert r["pilots"]["2869"]["lossy"] == 4 and r["pilots"]["2869"]["on"]["bins"] == 0
    assert not r["checks"]["every pilot: mask-on skips equal flagged pairs, mask-off none"]
    # more DTV ticks than the flagged pairs' is a failure whatever the loss
    assert not rec.unchecked(dict(dtv=[6.0 * N_PF], pl=[10 * N_PF], excision=[False]), 0, "on", 4 * N_PF, {}, 2 * N_PF)


def test_gate_check_does_not_run_a_metrics_check_without_samples(tmp_path, capsys):
    """No stall counter, and the skip series without a freq_id: neither check passes, both are reported not run,
    and the exit status is 2 though every other check passes."""
    assert p1b_run(tmp_path) == 0
    with open(tmp_path / "m.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_ns", "metric", "freq_id", "reason", "value"])
        w.writerow([1, "kotekan_N2accumulate_skipped_frames", "", "dtv", 7])
    r = gate_check.run(PF, PF_BUNDLE, [str(tmp_path / "stat.npz")], [str(tmp_path / "n2.h5")], str(tmp_path / "m.csv"))
    names = {"other bins never DTV-skipped (metrics)", "dtv_gate_correlation_buffer_full_total stays 0"}
    assert names == set(r["not_run"]) and not names & set(r["checks"]) and all(r["checks"].values())
    assert r["metric_samples"] == dict(other_bins=0, stall_counter=0)
    capsys.readouterr()
    assert rec.print_checks(r) == 2
    out = capsys.readouterr().out
    assert "NOT RUN  dtv_gate_correlation_buffer_full_total stays 0: the metrics have no sample" in out
    assert rec.print_checks(dict(r, checks=dict(r["checks"], extra=False))) == 1  # a failure comes first
    m = gate_check.check_metrics([dict(time_ns=1, metric="kotekan_N2accumulate_skipped_frames", freq_id=2532,
                                       reason="dtv", value=7.0)], {2531})
    assert m["checks"] == {"other bins never DTV-skipped (metrics)": False}


def test_gate_check_does_not_pass_a_gate_no_flagged_frame_tested(tmp_path, capsys):
    """The pilots flag no frame, so a gate that skips nothing gives the N2 counts of a working one: the pilot check
    is not run and the exit status is 2. One pilot with no flagged pair in a mask-on bin is enough."""
    assert p1b_run(tmp_path, keep_share=1.0) == 2
    r = p1b_report(tmp_path)
    name = "every pilot: mask-on skips equal flagged pairs, mask-off none"
    assert name not in r["checks"] and all(r["checks"].values())
    assert r["not_run"] == {name: "no flagged pair in a mask-on bin of pilot 2531 (channel 18), 2869 (channel 29)"}
    assert f"NOT RUN  {name}" in capsys.readouterr().out
    assert [p["flagged_frames"] for p in r["pilots"].values()] == [0, 0]
    assert p1b_run(tmp_path / "flagged") == 0  # the same run with flagged frames is checked
    assert p1b_run(tmp_path / "dead", dead=[1, 3, 5, 7]) == 1  # and a dead gate fails there


def test_gate_check_does_not_pass_the_other_bins_without_one(tmp_path, capsys):
    """N2 files holding the pilot bins only: the check of every other bin has no bin."""
    assert p1b_run(tmp_path, others=()) == 2
    r = p1b_report(tmp_path)
    name = "every other bin: no DTV skip (N2 counts)"
    assert r["other_bins"]["bins"] == 0 and name not in r["checks"] and all(r["checks"].values())
    assert r["not_run"] == {name: "the N2 files hold no bin other than the pilots'"}
    assert f"NOT RUN  {name}" in capsys.readouterr().out


def test_gate_check_does_not_pass_a_schedule_that_covers_none_of_the_run(tmp_path, capsys):
    """The schedule of another day: its first switch is after the run, so every N2 sample is unscheduled. Neither
    schedule check compared anything; both are not run, with the unscheduled count."""
    later = lambda start: [(syn.seq_time(start[-1] + 10**9), True), (syn.seq_time(start[-1] + 2 * 10**9), False)]
    assert p1b_run(tmp_path, schedule=later) == 2
    r = p1b_report(tmp_path)
    names = {"frac_dtv_mask_enabled agrees with the schedule", "no DTV skips where the schedule has the mask off"}
    assert set(r["not_run"]) == names and not names & set(r["checks"]) and all(r["checks"].values())
    assert r["schedule"]["schedule_states"] == dict(on=0, off=0, mixed=0, unscheduled=32)
    assert all("32 of 32 N2 samples are unscheduled" in why for why in r["not_run"].values())
    assert "schedule: N2 samples on 0, off 0, mixed 0, unscheduled 32" in capsys.readouterr().out
    # the run's own schedule: both checks are made
    own = lambda start: [(syn.seq_time(s), b % 2) for b, s in enumerate(start)]
    assert p1b_run(tmp_path / "own", schedule=own) == 0
    assert names <= set(p1b_report(tmp_path / "own")["checks"])
    # a schedule with the mask on throughout has no mask-off sample to check
    on = lambda start: [(syn.seq_time(start[0]), True)]
    assert p1b_run(tmp_path / "on", schedule=on) == 1  # it disagrees with the file's off bins
    assert set(p1b_report(tmp_path / "on")["not_run"]) == {"no DTV skips where the schedule has the mask off"}


# ---------------------------------------------------------------- P3

def replay(tmp_path, case="clean", n=1200, frames_per_bin=20, mask_control=False, sister_freq_ids=None, depth=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    seq = SEQ0 + N_PF * np.arange(n)
    stat = np.stack([syn.pairs(n, 4), syn.pairs(n, 5), syn.pairs(n, 6)], axis=1)
    syn.write_pairs(tmp_path / "stat.npz", seq, [2531, 2869, 3115], stat)
    layout = {"pilots": [2531, 2869, 3115], "sister": [2532, 2870, 2900, 1000, 3116]}
    s = replay_reference.run(PF, PF_BUNDLE, [str(tmp_path / "stat.npz")], layout, case, frames_per_bin,
                             tmp_path / "ref", mask_control, sister_freq_ids=sister_freq_ids, depth=depth)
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


def test_replay_sister_freq_ids_gate_only_the_listed_bin(tmp_path):
    full = replay(tmp_path / "a", "drop2")
    s, _, sister, pilots = replay(tmp_path / "b", "drop2", sister_freq_ids=[2870])
    assert sister["gate"][:, 1].tolist() == full[2]["gate"][:, 1].tolist()
    others = [0, 2, 3, 4]
    assert sister["gate"][:, others].all()  # the sister's local gate is all 1, as without the relay
    assert (sister["codes"][:, others] == msg.NOT_RELAYED).all()
    assert pilots["gate"].tolist() == full[3]["gate"].tolist()  # pilot bins keep their local decision


def test_replay_masked_control_gates_its_sisters(tmp_path):
    s, stat, sister, pilots = replay(tmp_path, mask_control=True)
    keep37 = ~rec.flags(stat[:, 2], syn.WORD)
    assert sister["gate"][:, 4].tolist() == keep37.tolist() == pilots["gate"][:, 2].tolist()
    assert sister["gate"][:, :4].tolist() == replay(tmp_path / "off")[2]["gate"][:, :4].tolist()
    skips = syn.pair_skips(keep37.astype(np.uint8)).reshape(-1, 20).sum(axis=1) // 2
    assert sister["dtv_pairs"][:, 4].tolist() == skips.tolist()


def test_replay_drop2_masks_the_frames_of_both_lost_packets(tmp_path):
    s, stat, sister, pilots = replay(tmp_path, "drop2", depth=4)
    keep29 = ~rec.flags(stat[:, 1], syn.WORD)
    lost = np.zeros(keep29.size, bool)
    for i in range(50, keep29.size, 50):  # packets i and i + 1 lost; packet i + 2 comes after frame i + 1 leaves
        lost[i:i + 2] = True
    assert sister["gate"][:, 1].tolist() == (keep29 & ~lost).tolist()
    assert pilots["gate"][:, 1].tolist() == keep29.tolist()  # the pilot bin keeps its local decision
    codes = s["pipelines"]["sister"]["codes"]
    assert codes.get("end-of-queue", 0) == 2 * lost.sum()  # channels 18 and 29


def test_replay_reorder_masks_each_delayed_frame_and_n2_check(tmp_path):
    clean = replay(tmp_path / "a")[2]["gate"]
    _, _, sister, _ = replay(tmp_path / "b", "reorder", depth=4)
    delayed = np.arange(clean.shape[0]) % 5 == 0  # its packet comes after the next write, behind the next packet
    expected = clean.copy()
    expected[delayed, :2] = 0  # 2532 and 2870, sisters of 18 and 29
    assert sister["gate"].tolist() == expected.tolist()
    freqs = sister["coarse_freq"].tolist()
    dtv = 2 * N_PF * sister["dtv_pairs"].T
    path = tmp_path / "replay.h5"
    starts = sister["bin_start"]
    syn.write_n2(path, PF, freqs, starts, [20 * N_PF] * starts.size, dtv, np.ones(dtv.shape))
    assert replay_reference.check_n2(PF, tmp_path / "b" / "ref", [str(path)])["failed"] == []
    dtv[1, 3] += 2 * N_PF
    syn.write_n2(path, PF, freqs, starts, [20 * N_PF] * starts.size, dtv, np.ones(dtv.shape))
    assert len(replay_reference.check_n2(PF, tmp_path / "b" / "ref", [str(path)])["failed"]) == 1


def n2_of(path, ref, freqs=None, bins=None, dead=()):
    """The N2 file of a replay that follows the reference pipeline `ref`, for some of its freqs and bins; dead:
    freqs whose gate skips nothing."""
    freqs = ref["coarse_freq"].tolist() if freqs is None else freqs
    cols = [ref["coarse_freq"].tolist().index(k) for k in freqs]
    starts = ref["bin_start"][:bins]
    dtv = 2 * N_PF * ref["dtv_pairs"].T[cols][:, :starts.size]
    dtv[[freqs.index(k) for k in dead]] = 0
    syn.write_n2(path, PF, freqs, starts, [20 * N_PF] * starts.size, dtv, np.ones(dtv.shape))
    return str(path)


def test_replay_n2_check_needs_every_pipeline_and_a_gated_bin(tmp_path, capsys):
    """--n2 with the files of every pipeline passes. It is not run, exit 1, on a file holding only a bin no gate
    acts on, and when the sister pipeline's file is missing; reference bins with no N2 sample are counted."""
    _, _, sister, pilots = replay(tmp_path, n=400)
    ref = tmp_path / "ref"
    check = lambda *paths: replay_reference.main([str(ref), "--n2", *paths])
    both = [n2_of(tmp_path / "sister.h5", sister), n2_of(tmp_path / "pilots.h5", pilots)]
    assert check(*both) == 0
    c = replay_reference.check_n2(PF, ref, both)
    assert c["compared"] == c["reference_bins"] == 8 * 20 and c["missing"] == 0 and c["not_run"] == []
    assert c["pipelines"]["sister"] == dict(bins=100, compared=100, missing=0, gated_bins=40, gated_compared=40)
    # freq 1000 lies in no channel: the reference never gates it
    only1000 = n2_of(tmp_path / "only1000.h5", sister, [1000])
    c = replay_reference.check_n2(PF, ref, [only1000])
    assert c["compared"] == 20 and c["failed"] == [] and c["missing"] == 140
    assert c["not_run"] == ["pipeline pilots: none of its 60 reference bins compared",
                            "pipeline sister: none of its 40 gated reference bins compared",
                            "no bin compared is one the reference gates"]
    capsys.readouterr()
    assert check(only1000) == 1
    assert "NOT RUN  pipeline sister: none of its 40 gated reference bins compared" in capsys.readouterr().out
    # the sister pipeline's file is missing; with its ungated bin 1000 in the pilots' file it is still not checked
    assert check(both[1]) == 1
    c = replay_reference.check_n2(PF, ref, [both[1], only1000])
    assert c["failed"] == [] and c["not_run"] == ["pipeline sister: none of its 40 gated reference bins compared"]
    assert check(both[1], only1000) == 1
    # a replay cut short: the bins it lacks are counted, and the ones it has are compared
    short = [n2_of(tmp_path / "s.h5", sister, bins=15), n2_of(tmp_path / "p.h5", pilots, bins=15)]
    c = replay_reference.check_n2(PF, ref, short)
    assert c["missing"] == 8 * 5 and c["pipelines"]["sister"]["missing"] == 25 and c["not_run"] == []
    assert check(*short) == 0
    # a dead gate on the sister bins still fails
    dead = n2_of(tmp_path / "dead.h5", sister, dead=[2532, 2870])
    assert check(dead, both[1]) == 1 and replay_reference.check_n2(PF, ref, [dead, both[1]])["not_run"] == []


def test_replay_pilot_node_takes_its_own_decision_not_the_gate_byte(tmp_path):
    """A pipeline holding a pilot bin and another bin of the same channel: its receiver is fed the decision the
    packet carries, so an untested frame is no-decision on its bins as on any other node's, not dtv."""
    n = 1200
    seq = SEQ0 + N_PF * np.arange(n)
    stat = np.stack([syn.pairs(n, 4), syn.pairs(n, 5), syn.pairs(n, 6)], axis=1)
    syn.write_pairs(tmp_path / "stat.npz", seq, [2531, 2869, 3115], stat)
    layout = {"pilots": [2531, 2533, 2869, 2871], "sister": [2532, 2870]}
    s = replay_reference.run(PF, PF_BUNDLE, [str(tmp_path / "stat.npz")], layout, "no-decision", 20, tmp_path / "ref")
    p, q = np.load(tmp_path / "ref" / "pilots.npz"), np.load(tmp_path / "ref" / "sister.npz")
    undecided = msg.UNDECIDED | msg.REJECT_BIT
    for own, other in ((1, 0), (3, 1)):  # 2533 against 2532, 2871 against 2870
        assert p["codes"][:, own].tolist() == q["codes"][:, other].tolist()
        assert p["gate"][:, own].tolist() == q["gate"][:, other].tolist()
        assert p["codes"][:, own - 1].tolist() == p["codes"][:, own].tolist()  # the pilot bin itself
        assert 0 < (p["codes"][:, own] == undecided).sum() < n
    untested = (q["codes"][:, 1] == undecided)
    assert not q["gate"][untested, 1].any() and not p["gate"][untested, 2].any()
    assert s["pipelines"]["pilots"]["codes"]["no-decision"] == 2 * s["pipelines"]["sister"]["codes"]["no-decision"]
    assert set(s["pipelines"]["pilots"]["codes"]) == {"kept", "dtv", "no-decision"}


def test_replay_net_outage_masks_the_sisters_and_not_the_pilot_node(tmp_path):
    """No packet of frames 20 s to 22 s reaches a receiver: the sisters mask them, but for the last one, which the
    next packet repeats; the pilot node's own bins keep their local decision through its local feed."""
    s, stat, sister, pilots = replay(tmp_path, "net-outage")
    keep29 = ~rec.flags(stat[:, 1], syn.WORD)
    lost = np.zeros(keep29.size, bool)
    lost[round(20 / T):round(22 / T) - 1] = True
    assert lost.sum() == 47
    assert sister["gate"][:, 1].tolist() == (keep29 & ~lost).tolist()
    assert pilots["gate"][:, 1].tolist() == keep29.tolist()
    assert set(s["pipelines"]["pilots"]["codes"]) == {"kept", "dtv", "not-relayed"}
    codes = s["pipelines"]["sister"]["codes"]
    assert codes.get("timeout", 0) + codes.get("link-down", 0) == 2 * lost.sum()  # channels 18 and 29


def test_replay_depth_defaults_to_the_instrument_s_correlation_buffer(tmp_path):
    """The Pathfinder's 24 frames: a frame waits out the 2-frame timeout, so of two lost packets the next packet's
    repeat saves the second frame, and a packet 1.5 frames late is in time. --depth 4 gives CHIME's queue."""
    s, stat, sister, _ = replay(tmp_path / "pf", "drop2")
    assert s["depth"] == msg.QUEUE_DEPTH[PF] == 24 and msg.QUEUE_DEPTH[CH] == 4
    keep29 = ~rec.flags(stat[:, 1], syn.WORD)
    first = np.zeros(keep29.size, bool)
    first[50::50] = True
    assert sister["gate"][:, 1].tolist() == (keep29 & ~first).tolist()
    codes = s["pipelines"]["sister"]["codes"]
    assert codes.get("timeout", 0) == 2 * first.sum() and "end-of-queue" not in codes
    clean = replay(tmp_path / "clean")[2]["gate"]
    assert replay(tmp_path / "late", "reorder")[2]["gate"].tolist() == clean.tolist()
    syn.write_bundle(tmp_path / "b.json", PF_BUNDLE)
    (tmp_path / "layout.json").write_text('{"sister": [2532, 2870, 2900, 1000, 3116]}')
    args = ["--bundle", str(tmp_path / "b.json"), "--stat", str(tmp_path / "pf" / "stat.npz"), "--layout",
            str(tmp_path / "layout.json"), "--case", "drop2", "--bin-frames", "20"]
    assert replay_reference.main([str(tmp_path / "d4"), "--depth", "4"] + args) == 0
    assert replay_reference.main([str(tmp_path / "d24")] + args) == 0
    d4, d24 = (np.load(tmp_path / d / "sister.npz")["gate"] for d in ("d4", "d24"))
    assert d24.tolist() == sister["gate"].tolist() and (d4[:, 1] == 0).sum() - (d24[:, 1] == 0).sum() > 0


# ---------------------------------------------------------------- P2 / C3

def shadow_records(tmp_path, case="clean", lag=0.005, wrong=False, mask_control=False, wrong_column=1,
                   sister_freq_ids=None, checked_freq_ids=None, no_arrival=False):
    _, stat, sister, _ = replay(tmp_path, case, mask_control=mask_control, sister_freq_ids=sister_freq_ids)
    codes = sister["codes"].copy()
    if wrong:
        i = int(np.flatnonzero(rec.flags(stat[:, min(wrong_column, 2)], syn.WORD))[0])
        codes[i, wrong_column] = msg.KEPT
    n = codes.shape[0]
    channels = [18, 29, 37] if mask_control else [29] if sister_freq_ids else [18, 29]
    t_write = T * np.arange(n)
    t_arr = np.stack([t_write + lag] * len(channels), axis=1)
    if no_arrival:  # no bit of the first channel ever arrived
        t_arr[:, 0] = np.nan
    rec.save_receiver(tmp_path / "sister.npz", "sister", sister["coarse_freq"], sister["seq"], codes, channels,
                      t_write, t_arr)
    return shadow.run(PF, PF_BUNDLE, [str(tmp_path / "stat.npz")], [str(tmp_path / "sister.npz")],
                      mask_control=mask_control, sister_freq_ids=checked_freq_ids)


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


def test_shadow_fails_a_frame_kept_without_its_bit(tmp_path):
    r = shadow_records(tmp_path, no_arrival=True)
    x = r["channels"]["18"]
    assert x["kept_without_bit"] == x["codes"]["kept"] > 0 and x["wrong_bit"] == 0
    assert r["channels"]["29"]["kept_without_bit"] == 0
    assert not r["checks"]["no frame kept without its bit"]
    assert shadow_records(tmp_path / "clean")["checks"]["no frame kept without its bit"]


def test_shadow_checks_only_the_listed_bins(tmp_path):
    r = shadow_records(tmp_path, sister_freq_ids=[2870], checked_freq_ids=[2870])
    assert all(r["checks"].values()), r["checks"]
    assert list(r["channels"]) == ["29"] and r["channels"]["29"]["frames"] == 1200


@pytest.mark.parametrize("kw, failed", [
    (dict(wrong=True), "every received bit equals the pilot's decision"),
    (dict(case="drop2"), "rule-masked frames at most 1e-05 per channel"),
    (dict(lag=0.05), "lag p99.9 under one frame"),
])
def test_shadow_fails(tmp_path, kw, failed):
    r = shadow_records(tmp_path, **kw)
    assert [k for k, ok in r["checks"].items() if not ok] == [failed]


B29 = syn.bundle({29: 2869}, control=3115)


def sister_run(tmp_path, n, sent, files=1):
    """A sister of channel 29 (bin 2870, with 1000) through relay/receiver.py at the Pathfinder's depth: the
    pilot's packet of frame i arrives 5 ms after the write when sent(i). The record is written as `files` files of
    equal length, as DtvRelayReceiver writes one per record_frames frames. Returns shadow.run's report."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    seq = SEQ0 + N_PF * np.arange(n)
    stat = syn.pairs(n, 5)
    syn.write_pairs(tmp_path / "stat.npz", seq, [2869], stat[:, None])
    dec = [msg.decide(tuple(int(x) for x in row), syn.WORD) for row in stat]
    rows = []
    rx = Receiver(PF, 1, [2870, 1000], msg.bundle_roles(B29), 7, params=msg.Params(c=msg.QUEUE_DEPTH[PF]))
    rx.on_release = lambda s, st, tw, tr, ta: rows.append((s, rx.decision_frame(st), tw, ta.get(29, np.nan)))
    for i, s in enumerate(seq.tolist()):
        rx.poll(i * T)
        rx.write(s, i * T)
        if sent(i):
            prev = dec[i - 1] if i and sent(i - 1) else msg.NONE
            rx.packet(msg.encode(msg.Packet(PF, 29, 1, s, 7, dec[i], prev)), i * T + 0.005)
    rx.poll((n + 3) * T)
    assert len(rows) == n
    for j in range(files):
        part = rows[j * n // files:(j + 1) * n // files]
        rec.save_receiver(tmp_path / f"rx_{part[0][0]}.npz", "dtv_relay_receiver", [2870, 1000], [r[0] for r in part],
                          [r[1] for r in part], [29], [r[2] for r in part], np.array([r[3] for r in part])[:, None])
    return shadow.run(PF, B29, [str(tmp_path / "stat.npz")], [str(tmp_path / "rx_*.npz")])


RULE_CHECK = "rule-masked frames at most 1e-05 per channel"


@pytest.mark.parametrize("files", [1, 4])
def test_shadow_leaves_out_the_frames_before_the_first_and_after_the_last_arrival(tmp_path, files):
    """Pipelines do not start or stop on one frame. A sister that runs 3 frames before the pilot node's first
    packet and 5 after its last masks them by a rule; they are outside the run the pilot node took part in, and
    are reported, not counted. Nothing else goes wrong, so every check passes."""
    n = 1200
    r = sister_run(tmp_path, n, lambda i: 3 <= i < n - 5, files)
    assert all(r["checks"].values()), r["checks"]
    x = r["channels"]["29"]
    assert x["rule_window"] == dict(frames=n - 8, frames_before=3, frames_after=5, rule_masked_outside=8,
                                    pipelines_without_arrival=[])
    assert x["rule_masked"] == 0 and x["rule_fraction"] == 0 and x["frames"] == n


def test_shadow_leaves_out_whole_record_files_before_the_first_arrival(tmp_path):
    """The pilot node starts after the sister's first record file is full: the file has no arrival, and the files
    of one pipeline are one record."""
    r = sister_run(tmp_path, 1200, lambda i: i >= 450, files=4)
    x = r["channels"]["29"]
    assert x["rule_window"]["frames_before"] == 450 and x["rule_window"]["frames"] == 750
    assert all(r["checks"].values()), r["checks"]


@pytest.mark.parametrize("files", [1, 4])
def test_shadow_counts_the_rule_frames_between_the_first_and_the_last_arrival(tmp_path, files):
    """The pilot node silent for 40 frames inside the run, across the end of a record file: they are counted."""
    r = sister_run(tmp_path, 1200, lambda i: not 280 <= i < 320, files)
    x = r["channels"]["29"]
    assert x["rule_masked"] == 40 and x["rule_window"]["frames"] == 1200
    assert x["rule_window"]["rule_masked_outside"] == 0
    assert [k for k, ok in r["checks"].items() if not ok] == [RULE_CHECK]


def test_shadow_fails_a_record_with_no_arrival(tmp_path):
    """A pipeline no packet of the channel reached has no first or last arrival: every frame counts, and the
    rule check fails whatever its codes are."""
    r = sister_run(tmp_path, 400, lambda i: False)
    x = r["channels"]["29"]
    assert x["rule_window"]["pipelines_without_arrival"] == ["dtv_relay_receiver 2870"]
    assert x["rule_window"]["frames"] == x["rule_masked"] == 400 and not r["checks"][RULE_CHECK]
    r = shadow_records(tmp_path / "kept", no_arrival=True)  # frames kept with no arrival recorded
    assert r["channels"]["18"]["rule_window"]["pipelines_without_arrival"] == ["sister 2532"]
    assert r["channels"]["18"]["rule_masked"] == 0 and not r["checks"][RULE_CHECK]


def test_shadow_fails_and_names_a_relayed_channel_with_no_sister_record(tmp_path, capsys):
    """The bundle relays 18 and 29, and the records hold a sister of 18 only (a node's record is missing)."""
    _, stat, sister, _ = replay(tmp_path, n=400)
    t_write = T * np.arange(400)
    rec.save_receiver(tmp_path / "rx.npz", "sister18", [2532], sister["seq"], sister["codes"][:, :1], [18], t_write,
                      (t_write + 0.005)[:, None])
    args = [str(tmp_path / "stat.npz")], [str(tmp_path / "rx.npz")]
    r = shadow.run(PF, PF_BUNDLE, *args)
    assert list(r["channels"]) == ["18"] and r["relayed_channels"] == [18, 29] and r["no_sister_record"] == [29]
    assert [k for k, ok in r["checks"].items() if not ok] == ["every relayed channel has a sister record"]
    syn.write_bundle(tmp_path / "b.json", PF_BUNDLE)
    cli = ["--bundle", str(tmp_path / "b.json"), "--stat", args[0][0], "--records", args[1][0]]
    assert shadow.main(cli) == 1
    out = capsys.readouterr().out
    assert "ch29: no sister record" in out and "FAIL  every relayed channel has a sister record" in out
    # the run relayed to 2532 only (relay_sister_freq_ids): channel 29 is not expected
    r = shadow.run(PF, PF_BUNDLE, *args, sister_freq_ids=[2532])
    assert r["relayed_channels"] == [18] and all(r["checks"].values()), r["checks"]
    assert shadow.main(cli + ["--sister-freq-ids", "2532"]) == 0
    # a listed bin of 29 with no record of it
    assert shadow.run(PF, PF_BUNDLE, *args, sister_freq_ids=[2532, 2870])["no_sister_record"] == [29]
    assert shadow.checked_channels(PF, msg.bundle_roles(PF_BUNDLE, mask_control=True)) == [18, 29, 37]


@pytest.mark.parametrize("stat", ["other-window", "no-pilot-columns"])
def test_shadow_fails_when_the_stat_files_lack_the_pilot_rows(tmp_path, stat):
    """A sister that keeps every frame, against stat files of another time window or without the pilots' columns."""
    _, pairs, sister, _ = replay(tmp_path)
    n = sister["seq"].size
    codes = sister["codes"].copy()
    codes[:, :2] = msg.KEPT
    t_write = T * np.arange(n)
    rec.save_receiver(tmp_path / "sister.npz", "sister", sister["coarse_freq"], sister["seq"], codes, [18, 29],
                      t_write, np.stack([t_write + 0.005] * 2, axis=1))
    if stat == "other-window":
        syn.write_pairs(tmp_path / "other.npz", sister["seq"] + 10**6 * N_PF, [2531, 2869, 3115], pairs)
    else:
        syn.write_pairs(tmp_path / "other.npz", sister["seq"], [3115], pairs[:, 2:])
    r = shadow.run(PF, PF_BUNDLE, [str(tmp_path / "other.npz")], [str(tmp_path / "sister.npz")])
    assert all(x["compared"] == 0 and x["no_pilot_row"] == n for x in r["channels"].values())
    assert [k for k, ok in r["checks"].items() if not ok] == ["every received bit equals the pilot's decision",
                                                             "every decided frame has a pilot row"]


# ---------------------------------------------------------------- C4

CH_BUNDLE = syn.bundle({29: 614}, control=491)


def c4_run(tmp_path, removed=True, bins=12, per_bin=40, file_state=True, schedule=None, extra_dtv=None, fmt="n2",
           gated=True, tool=mask_onoff):
    """Channel 29 and the control on CHIME; N2 bins alternate mask off and on. schedule: a function of the bin
    starts giving the schedule rows, written to a CSV; file_state False leaves frac_dtv_mask_enabled out. fmt: n2
    (hdf5N2Write), archive or raw (CHIME's VisTranspose and VisWriter files, which keep no DTV counts). gated False
    writes no DTV skips."""
    tmp_path.mkdir(parents=True, exist_ok=True)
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
        dtv.append(skip.reshape(bins, -1).sum(axis=1) * N_CH * on * gated)
    control = [k for k in range(470, 500) if 37 in msg.bin_channels(CH, k) and k not in channel]
    power += [np.full(bins, 10.0)] * len(control)
    dtv += [np.zeros(bins, np.int64)] * len(control)
    freqs = channel + control
    start = seq[0] + N_CH * per_bin * np.arange(bins)
    if extra_dtv is not None:
        dtv[freqs.index(614)][extra_dtv] += 2 * N_CH
    n2 = str(tmp_path / "n2.h5")
    if fmt == "n2":
        syn.write_n2(n2, CH, freqs, start, [per_bin * N_CH] * bins, dtv,
                     np.tile(on, (len(freqs), 1)) if file_state else None, power=power)
    else:
        valid = per_bin * N_CH - np.array(dtv)
        if fmt == "archive":
            syn.write_chime_archive(n2, freqs, start, per_bin * N_CH, valid, np.zeros_like(valid), power)
        else:
            n2 = str(tmp_path / "n2.*")  # the .meta and the .data
            syn.write_chime_raw(tmp_path / "n2", freqs, start, per_bin * N_CH, valid, np.zeros_like(valid), power)
    path = None
    if schedule is not None:
        path = tmp_path / "schedule.csv"
        syn.write_schedule(path, schedule(start))
    if tool is gate_check:
        return gate_check.run(CH, CH_BUNDLE, [str(tmp_path / "stat.npz")], [n2], schedule_path=path)
    return mask_onoff.run(CH, CH_BUNDLE, [str(tmp_path / "stat.npz")], [n2], out_dir=tmp_path, schedule_path=path)


def c4_schedule(start, on=None):
    """A switch at each bin start, the mask on in the odd bins."""
    on = np.arange(len(start)) % 2 == 1 if on is None else on
    return [(syn.seq_time(s), o) for s, o in zip(start, on)]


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


# ---------------------------------------------------------------- the mask schedule

def test_schedule_follows_kotekan_s_switch_rule(tmp_path):
    n_f, t = N_CH, syn.seq_time
    s0 = 100 * N_CH
    # on from mid-frame 3 of sample 1 (frames 0-9 of 10 per sample), off inside the last frame of sample 2
    rows = [(t(s0), False), (t(s0 + 13 * n_f + 5), True), (t(s0 + 29 * n_f + 7), False)]
    syn.write_schedule(tmp_path / "s.csv", rows)
    sched = rec.Schedule(rec.load_schedule(tmp_path / "s.csv"), syn.FRAME0_NS, syn.SEQ_NS)
    start = s0 - 10 * n_f + 10 * n_f * np.arange(5)
    assert sched.samples(start, [10 * n_f] * 5, n_f).tolist() == ["unscheduled", "off", "mixed", "on", "off"]
    # a time a frame starts at switches from that frame, a time just after it from the next
    assert sched.samples([s0 + 13 * n_f], [n_f], n_f).tolist() == ["off"]
    assert sched.samples([s0 + 14 * n_f], [n_f], n_f).tolist() == ["on"]


def test_schedule_resolves_past_times_and_replaces_pending_switches(tmp_path):
    posted = 1_765_000_123_400_000_000
    assert rec.switch_time_ns(posted - 1, posted) == 1_765_000_125_000_000_000  # next whole 5 s at least 1 s on
    assert rec.switch_time_ns(posted + 1, posted) == posted + 1
    rows = [(posted + 20 * 10**9, True, posted), (posted + 40 * 10**9, False, posted + 10 * 10**9),
            (0, True, posted + 60 * 10**9)]
    syn.write_schedule(tmp_path / "s.csv", rows)
    # the second POST came before the first switch applied, so it replaced it
    assert rec.load_schedule(tmp_path / "s.csv") == [(posted + 40 * 10**9, False), (1_765_000_185_000_000_000, True)]


def test_c4_labels_bins_from_the_schedule_without_frac_dtv_mask_enabled(tmp_path):
    r = c4_run(tmp_path, file_state=False, schedule=c4_schedule)
    ch = r["channels"]["29"]
    assert ch["row4_pass"] and ch["row5"]["agrees"] and ch["row5"]["far_below"], ch["row5"]
    assert all(r["checks"].values()), r["checks"]
    assert "frac_dtv_mask_enabled agrees with the schedule" not in r["checks"]
    assert r["schedule"]["schedule_states"]["mixed"] == 0


def test_c4_drops_a_bin_the_schedule_switches_inside(tmp_path):
    def late(start):
        rows = c4_schedule(start)
        rows[6] = (rows[6][0] - 10 * N_CH * syn.SEQ_NS, False)  # off from inside bin 5, which is on
        return rows
    r = c4_run(tmp_path, file_state=False, schedule=late)
    x = r["channels"]["29"]["row4"]["614"]
    assert x["switched"] == 1 and x["on"]["bins"] == 5 and all(r["checks"].values()), r["checks"]


def test_c4_reports_the_schedule_against_frac_dtv_mask_enabled(tmp_path):
    r = c4_run(tmp_path, schedule=c4_schedule)
    assert all(r["checks"].values()) and r["schedule"]["disagreements"] == 0
    flipped = lambda start: c4_schedule(start, on=np.arange(len(start)) % 2 == 0)
    r = c4_run(tmp_path, schedule=flipped)
    assert r["channels"]["29"]["row4_pass"]  # the file decides
    assert not r["checks"]["frac_dtv_mask_enabled agrees with the schedule"]
    assert not r["checks"]["no DTV skips where the schedule has the mask off"]
    assert r["schedule"]["disagreements"] > 0


def test_c4_does_not_pass_a_schedule_that_covers_none_of_the_run(tmp_path):
    later = lambda start: [(syn.seq_time(start[-1] + 10**9), True), (syn.seq_time(start[-1] + 2 * 10**9), False)]
    r = c4_run(tmp_path, schedule=later)
    names = {"frac_dtv_mask_enabled agrees with the schedule", "no DTV skips where the schedule has the mask off"}
    assert set(r["not_run"]) == names and not names & set(r["checks"]) and all(r["checks"].values())
    assert r["schedule"]["schedule_states"]["unscheduled"] == sum(r["schedule"]["schedule_states"].values()) > 0
    assert rec.print_checks(r) == 2
    r = c4_run(tmp_path / "own", schedule=c4_schedule)
    assert r["not_run"] == {} and names <= set(r["checks"]) and rec.print_checks(r) == 0


def test_c4_fails_on_dtv_skips_in_a_bin_the_schedule_has_off(tmp_path):
    r = c4_run(tmp_path, file_state=False, schedule=c4_schedule, extra_dtv=4)
    assert r["schedule"]["schedule_off_samples_with_dtv_skips"] == {"614": 1}
    assert not r["checks"]["no DTV skips where the schedule has the mask off"]


def test_gate_check_takes_the_schedule(tmp_path):
    sched = tmp_path / "s.csv"
    start = SEQ0 + N_PF * 10 * np.arange(8)
    syn.write_schedule(sched, [(syn.seq_time(s), b % 2) for b, s in enumerate(start)])
    args = ["--bundle", str(tmp_path / "b.json"), "--stat", str(tmp_path / "stat.npz"), "--n2", str(tmp_path / "n2.h5"),
            "--schedule", str(sched)]
    assert p1b_run(tmp_path) == 0 and gate_check.main(args) == 0
    syn.write_schedule(sched, [(syn.seq_time(start[0]), False)])  # the mask never on
    assert gate_check.main(args) == 1


def metric_run(active, metric="kotekan_N2accumulate_frac_flagged_fpga_ticks_dtv", reason=None,
               seconds=range(0, 301, 10)):
    """A schedule with the mask on over [100 s, 200 s) and off from 0 s to 300 s; the DTV gauge every 10 s is
    active(t), a number (1 for True)."""
    t0 = syn.FRAME0_NS + 10**12
    sched = rec.Schedule([(t0, False), (t0 + 100 * 10**9, True), (t0 + 200 * 10**9, False)], syn.FRAME0_NS, syn.SEQ_NS)
    n2 = {614: dict(schedule=np.array(["off"], object), dtv=np.zeros(1, np.int64), length=np.array([N_CH]))}
    rows = [dict(time_ns=t0 + s * 10**9, metric=metric, freq_id=614,
                 reason=reason, value=float(active(s))) for s in seconds]
    return rec.schedule_checks(n2, sched, rows, lag_ns=10 * 10**9)


def test_metrics_follow_the_schedule():
    report, checks = metric_run(lambda s: 110 <= s <= 200)  # the gauge lags the switch by one sample
    assert all(checks.values()) and report["metrics"]["on_blocks_covered"] == 1, report
    assert not metric_run(lambda s: 110 <= s <= 200 or s == 250)[1]["metrics: no DTV skips while the schedule has "
                                                                     "the mask off"]
    assert not metric_run(lambda s: False)[1]["metrics: DTV skips in every mask-on period of the schedule"]


def test_metrics_checks_without_samples_are_not_run_not_passed():
    on, off = "metrics: DTV skips in every mask-on period of the schedule", ("metrics: no DTV skips while the "
                                                                             "schedule has the mask off")
    report, checks = metric_run(lambda s: 1, metric="kotekan_something_else")  # no series of either gauge
    assert on not in checks and off not in checks and set(report["not_run"]) == {on, off}
    assert report["metrics"]["samples"] == 0
    assert rec.print_checks(dict(report, checks=checks)) == 2  # the N2 check passes, and the status is not 0
    report, checks = metric_run(lambda s: 0, seconds=range(0, 91, 10))  # ends before the mask-on period
    assert checks == {"no DTV skips where the schedule has the mask off": True, off: True}
    assert set(report["not_run"]) == {on} and report["metrics"]["on_blocks_covered"] == 0
    assert rec.print_checks(dict(report, checks=checks)) == 2
    report, checks = metric_run(lambda s: 0, seconds=())  # a metrics file with no rows
    assert on not in checks and off not in checks and set(report["not_run"]) == {on, off}
    report, checks = metric_run(lambda s: 110 <= s <= 200)
    assert "not_run" not in report and rec.print_checks(dict(report, checks=checks)) == 0


@pytest.mark.parametrize("on, off", [(37, 12), (0.3, 0.2)])  # pairs per frame (develop), fraction (chord)
def test_skipped_frames_is_a_gauge_per_frame(on, off):
    skipped = dict(metric="kotekan_N2accumulate_skipped_frames", reason="dtv")
    report, checks = metric_run(lambda s: on if 110 <= s <= 200 else 0, **skipped)
    assert all(checks.values()), report
    # skips go on after the mask is off, at a steady value below the mask-on one: no increase, still a failure
    checks = metric_run(lambda s: on if 110 <= s <= 200 else off if s > 200 else 0, **skipped)[1]
    assert not checks["metrics: no DTV skips while the schedule has the mask off"]
    # a steady value through a mask-on period is activity in every sample
    assert metric_run(lambda s: on if 0 <= s <= 300 else 0, **skipped)[1][
        "metrics: DTV skips in every mask-on period of the schedule"]


# ---------------------------------------------------------------- C4 and P1b on CHIME's archive and raw files

@pytest.mark.parametrize("fmt", ["archive", "raw"])
def test_c4_on_chime_files_runs_row_5_and_skips_row_4(tmp_path, fmt):
    r = c4_run(tmp_path, file_state=False, schedule=c4_schedule, fmt=fmt)
    ch = r["channels"]["29"]
    assert ch["row4_pass"] is None and ch["row5"]["agrees"] and ch["row5"]["far_below"], ch["row5"]
    assert r["checks"] == {"row 5 passes on every channel": True}
    assert set(r["skipped"]) == {"row 4", "no DTV skips where the schedule has the mask off"}
    x = ch["row4"]["614"]
    assert x["on"]["bins"] == 0 and x["unchecked"] == 12 and x["lost_below_flagged"] == 0
    assert mask_onoff.main(["--bundle", str(write_ch_bundle(tmp_path)), "--stat", str(tmp_path / "stat.npz"), "--n2",
                            str(tmp_path / ("n2.h5" if fmt == "archive" else "n2.meta")),
                            "--schedule", str(tmp_path / "schedule.csv")]) == 0
    r = c4_run(tmp_path / "stays", removed=False, file_state=False, schedule=c4_schedule, fmt=fmt)
    assert r["checks"] == {"row 5 passes on every channel": False}


def write_ch_bundle(tmp_path):
    syn.write_bundle(tmp_path / "b.json", CH_BUNDLE)
    return tmp_path / "b.json"


def test_c4_on_chime_files_counts_mask_on_bins_short_of_the_flagged_pairs(tmp_path):
    r = c4_run(tmp_path, file_state=False, schedule=c4_schedule, fmt="archive", gated=False)
    assert r["channels"]["29"]["row4"]["614"]["lost_below_flagged"] == 6  # every mask-on bin


def test_gate_check_on_chime_files_reports_its_checks_skipped(tmp_path):
    r = c4_run(tmp_path, file_state=False, schedule=c4_schedule, fmt="archive", tool=gate_check)
    p = r["pilots"]["614"]
    assert r["checks"] == {} and len(r["skipped"]) == 3
    assert p["unchecked"] == 12 and p["lost_below_flagged"] == 0 and p["on"]["bins"] == 0
