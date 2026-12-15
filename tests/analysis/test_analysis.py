"""The run-analysis tools on synthetic records."""
import csv
import json

import numpy as np
import pytest

from pilot_proxy.relay import messages as msg
from pilot_proxy.relay.receiver import Receiver

from pilot_proxy.analysis import gate_check, mask_onoff, replay_reference, shadow
from pilot_proxy.analysis import records as rec
from pilot_proxy.analysis import synthetic as syn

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


def test_flags_are_exact_for_one_row_and_refuse_lossy_input():
    """A row whose float products tie but whose integer products flag: flagged as one row [2] and as a matrix of one
    row. A NumPy word is exact too. Fractions, negative values, masked rows and other shapes are refused."""
    word, row = syn.WORD, (1050429069808009, 917878926919169)
    assert float(row[0]) * 65536.0 <= float(word) * float(row[1]) and row[0] * 65536 > word * row[1]
    assert bool(rec.flags(np.array(row, np.uint64), word)) and rec.flags(np.array([row], np.uint64), word).tolist() == [True]
    assert bool(rec.flags(np.array([2**48 + 98, 98], np.uint64), np.uint64(72743)))
    assert not rec.flags(np.array([6, 2], np.uint64), 3 << 16)  # equality keeps
    for bad in (np.array([[1.5, 2.0]]), np.array([[-1, 2]]), np.ma.masked_array([[1, 2]], mask=[[0, 1]]),
                np.zeros((2, 3), np.uint64)):
        with pytest.raises(ValueError):
            rec.flags(bad, word)


def test_load_pairs_checks_shapes_and_refuses_conflicting_rows(tmp_path):
    """Eight times and ten rows are refused before indexing. A frame two files hold is kept once when the rows
    agree; rows that disagree stop the load in either file order and name both files. A seq off the frame grid is
    refused."""
    seq = SEQ0 + N_PF * np.arange(10)
    stat = syn.pairs(10, 1)[:, None]
    syn.write_pairs(tmp_path / "short.npz", seq[:8], [2869], stat)
    with pytest.raises(ValueError, match="not \\[T\\], \\[F\\] and \\[T, F, 2\\]"):
        rec.load_pairs([str(tmp_path / "short.npz")], N_PF)
    syn.write_pairs(tmp_path / "x.npz", seq, [2869], stat)
    syn.write_pairs(tmp_path / "same.npz", seq[5:], [2869], stat[5:])
    other = stat.copy()
    other[7, 0, 0] += 1
    syn.write_pairs(tmp_path / "y.npz", seq[5:], [2869], other[5:])
    k = rec.load_pairs([str(tmp_path / "x.npz"), str(tmp_path / "same.npz")], N_PF)[2869]
    assert k[0].tolist() == seq.tolist() and k[1].tolist() == stat[:, 0].tolist()
    for order in (["x.npz", "y.npz"], ["y.npz", "x.npz"]):
        with pytest.raises(ValueError, match="x.npz.*y.npz|y.npz.*x.npz"):
            rec.load_pairs([str(tmp_path / f) for f in order], N_PF)
    syn.write_pairs(tmp_path / "off.npz", seq + 1, [2869], stat)
    with pytest.raises(ValueError, match="multiple of N_f"):
        rec.load_pairs([str(tmp_path / "off.npz")], N_PF)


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
    """recv's one-frame files through pilot_proxy.run_files: the frames of a window follow its fpga_seq_num by N_f,
    an unused column (coarse_freq -1) is dropped, and a window that two files hold is read once."""
    import h5py

    stat = np.stack([syn.pairs(6, 1), syn.pairs(6, 2), syn.pairs(6, 3)], axis=1)
    for name, first, rows in (("dtv_stat.00000001.h5", 0, stat[:4]), ("dtv_stat.00000002.h5", 4, stat[4:]),
                              ("dtv_stat.00000003.h5", 4, stat[4:])):
        with h5py.File(tmp_path / name, "w") as h:
            d = h.create_dataset("dtv_stat", data=rows)
            d.attrs["fpga_seq_num"] = SEQ0 + first * N_PF
            d.attrs["fpga_seq_time_nsec"] = syn.seq_time(SEQ0 + first * N_PF, PF)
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
    # a window of another acquisition: its time of FPGA seq 0 is a day later
    with h5py.File(tmp_path / "dtv_stat.00000002.h5", "r+") as h:
        h["dtv_stat"].attrs["fpga_seq_time_nsec"] += 86_400 * 10**9
    with pytest.raises(ValueError, match="different acquisitions"):
        rec.load_pairs([str(tmp_path / "dtv_stat.*.h5")], N_PF)


# ---------------------------------------------------------------- P1b

PF_BUNDLE = syn.bundle({18: 2531, 29: 2869}, control=3115)


def p1b_run(tmp_path, bins=8, frames_per_bin=10, corrupt=None, other_dtv=False, stall=0, dead=None, pl=0,
            keep_share=0.8, others=(2532, 3115), schedule=None, excision=None, rfi=0, all_on=False, drop=None,
            lead=0, blank=None):
    """Pilots 2531 and 2869 on one pipeline with 2532; N2 bins alternate mask off and on. dead: the gate of 2869
    skips nothing in these bins; pl and rfi: the lost and rfi_only ticks of 2869 in each of them. keep_share 1: the
    pilots flag no frame. others: the bins in the N2 file beside the pilots'. schedule: a function of the bin starts
    giving the rows of a --schedule file, checked in place of the metrics. excision: rfi_frame_excision_enabled,
    written [F, T] as hdf5N2Write writes it. all_on: the mask on in every bin. drop: frames left out of the pairs.
    lead: all-ones rows of 2531 and 2869 written before the first bin. blank: frames whose 2869 row is written all
    ones (the gate decided them on the rows the file would have held)."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    n = bins * frames_per_bin
    seq = SEQ0 + N_PF * np.arange(n)
    stat = np.stack([syn.pairs(n, 1, keep_share), syn.pairs(n, 2, keep_share), syn.pairs(n, 3, keep_share)], axis=1)
    keep = np.ones(n, bool) if drop is None else ~np.isin(np.arange(n), drop)
    written = stat.copy()
    if blank is not None:
        written[blank, 1] = 2**64 - 1
    before = np.stack([np.full((lead, 2), 2**64 - 1, np.uint64)] * 2 + [syn.pairs(lead, 4)], axis=1)
    syn.write_pairs(tmp_path / "stat.npz", np.r_[SEQ0 - N_PF * np.arange(lead, 0, -1), seq[keep]],
                    [2531, 2869, 3115], np.concatenate([before, written[keep]]))
    freqs = sorted({2531, 2869, *others})
    start = SEQ0 + N_PF * frames_per_bin * np.arange(bins)
    on = np.ones(bins, int) if all_on else np.arange(bins) % 2
    enabled = np.tile(on, (len(freqs), 1))
    dtv = np.zeros((len(freqs), bins), np.int64)
    for j, k in enumerate((2531, 2869)):
        skip = syn.pair_skips(~rec.flags(stat[:, j], syn.WORD))
        dtv[freqs.index(k)] = skip.reshape(bins, -1).sum(axis=1) * N_PF * on
    if corrupt:
        dtv[freqs.index(2869), corrupt] += 2 * N_PF
    if other_dtv:
        dtv[freqs.index(2532), 1] = 2 * N_PF
    lost, excised = np.zeros((len(freqs), bins), np.int64), np.zeros((len(freqs), bins), np.int64)
    if dead is not None:
        dtv[freqs.index(2869), dead] = 0
        lost[freqs.index(2869), dead] = pl
        excised[freqs.index(2869), dead] = rfi
    syn.write_n2(tmp_path / "n2.h5", PF, freqs, start, [frames_per_bin * N_PF] * bins, dtv, enabled, pl=lost,
                 rfi=excised, excision=None if excision is None else np.full((len(freqs), bins), excision))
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


def n2_sample(dtv, pl=0, rfi=0, excision=False, length=100 * N_PF, valid=None):
    """One N2 sample as records.load_n2 gives it."""
    valid = length - dtv - pl - rfi if valid is None else valid
    return dict(length=np.array([length]), valid=np.array([valid]), pl=np.array([pl]), rfi_only=np.array([rfi]),
                dtv=np.array([float(dtv)]), excision=np.array([excision]))


def test_sample_verdict_holds_every_sample_to_the_necessary_bounds():
    """E = 4 N_f (two flagged pairs). Off: D = 0. On: max(0, E - L) <= D <= E, and max(0, E - L - R) <= D <= E
    under second-stage excision; within the bound, loss (and excised RFI) of a pair's ticks or more is ambiguous."""
    E, pair = 4 * N_PF, 2 * N_PF
    v = lambda st="on", **kw: rec.sample_verdict(n2_sample(**kw), 0, st, 0 if st == "off" else E, pair)
    assert v(dtv=E) == v(dtv=E - 5, pl=5) == v("off", dtv=0) == "pass"
    assert v("off", dtv=1) == v(dtv=E + 1) == v(dtv=6 * N_PF, pl=10 * N_PF) == "fail"
    assert v(dtv=0, pl=pair) == "fail"  # 32768 expected, 16384 lost: at least 16384 DTV ticks
    assert v(dtv=0, pl=pair - 1) == "fail" and v(dtv=0, pl=E) == "ambiguous" and v(dtv=pair, pl=pair) == "ambiguous"
    assert v(dtv=0, excision=True) == "fail"  # a dead gate under excision, with no loss and no RFI
    assert v(dtv=0, rfi=E, excision=True) == "ambiguous" and v(dtv=0, rfi=E) == "fail"
    assert v(dtv=pair, rfi=pair - 1, excision=True) == "fail" and v(dtv=E - 1, pl=1, excision=True) == "pass"
    assert v(dtv=E, valid=-1) == v(dtv=E, valid=2**63 + 1) == "fail"  # an unsigned count out of range
    assert v(dtv=-1, rfi=1) == "fail"


def test_gate_check_holds_a_lossy_mask_on_bin_to_the_bound(tmp_path):
    """The gate of 2869 skips nothing. A mask-on bin that lost the flagged pairs' ticks satisfies the bound and is
    ambiguous: left out, not passed. Loss short of them is a contradiction and fails. With every mask-on bin
    ambiguous nothing confirms the gate: the check is not run."""
    on = [1, 3, 5, 7]
    assert p1b_run(tmp_path, dead=on[:1], pl=10 * N_PF) == 0  # a whole bin lost: one bin left out, the others pass
    r = gate_check.run(PF, PF_BUNDLE, [str(tmp_path / "stat.npz")], [str(tmp_path / "n2.h5")])["pilots"]["2869"]
    assert r["ambiguous"] == 1 and r["on"]["bins"] == 3 and r["on"]["failed"] == 0
    assert p1b_run(tmp_path / "one-pair", dead=on[:1], pl=2 * N_PF - 1) == 1  # less than a pair: fails
    assert p1b_run(tmp_path / "all", dead=on, pl=10 * N_PF) == 2
    r = p1b_report(tmp_path / "all")
    assert r["pilots"]["2869"]["ambiguous"] == 4 and r["pilots"]["2869"]["on"]["bins"] == 0
    name = "every pilot: mask-on skips equal flagged pairs, mask-off none"
    assert name not in r["checks"] and "2869 (channel 29): no mask-on sample" in r["not_run"][name]


def test_gate_check_reads_the_second_stage_switch_per_freq(tmp_path):
    """hdf5N2Write writes rfi_frame_excision_enabled [F, T]. Under it a working gate passes; a dead gate with no
    loss and no RFI fails; a dead gate whose bins hold the flagged pairs' ticks as RFI is ambiguous, not passed."""
    on = [1, 3, 5, 7]
    assert p1b_run(tmp_path / "working", excision=True) == 0
    assert p1b_report(tmp_path / "working")["pilots"]["2869"]["excision_samples"] == 8
    assert p1b_run(tmp_path / "off", excision=False) == 0
    assert p1b_run(tmp_path / "dead", excision=True, dead=on) == 1
    assert p1b_run(tmp_path / "dead-rfi", excision=True, dead=on, rfi=10 * N_PF) == 2
    why = p1b_report(tmp_path / "dead-rfi")["not_run"]["every pilot: mask-on skips equal flagged pairs, mask-off none"]
    assert "RFI-excised under second-stage excision" in why
    assert p1b_run(tmp_path / "dead-rfi-no-excision", excision=False, dead=on, rfi=10 * N_PF) == 1


def test_gate_check_checks_a_mask_off_bin_the_pairs_do_not_cover(tmp_path):
    """A DTV skip in mask-off bin 2, whose frames the pair files lack, still fails; so does an off bin with pairs."""
    assert p1b_run(tmp_path / "a", corrupt=2, drop=range(20, 30)) == 1
    r = p1b_report(tmp_path / "a")["pilots"]["2869"]
    assert r["off"]["failed"] == 1 and r["failures"][0]["state"] == "off"
    assert p1b_run(tmp_path / "b", drop=range(20, 30)) == 0  # without the skip the same files pass


def test_gate_check_counts_rows_without_a_statistic_apart(tmp_path):
    """All-ones rows before the first bin are missing frames: frames and flagged_frames count the rows with a
    statistic, and every other field is that of the same run without them."""
    assert p1b_run(tmp_path / "none") == 0
    assert p1b_run(tmp_path / "lead", lead=7) == 0
    none, lead = p1b_report(tmp_path / "none"), p1b_report(tmp_path / "lead")
    for k in ("2531", "2869"):
        assert none["pilots"][k]["missing_frames"] == 0 and none["pilots"][k]["frames"] == 80
        assert lead["pilots"][k]["missing_frames"] == 7 and lead["pilots"][k]["frames"] == 80
        assert 0 < lead["pilots"][k]["flagged_frames"] == none["pilots"][k]["flagged_frames"] < 80
    assert lead["pilots"]["2531"]["flagged_seq"] == none["pilots"]["2531"]["flagged_seq"]
    assert all(int(s) >= SEQ0 for s in lead["pilots"]["2869"]["flagged_seq"])
    assert none == lead | dict(pilots=none["pilots"]) and lead["pair_origin"] == SEQ0
    for k in ("2531", "2869"):
        assert {a: b for a, b in lead["pilots"][k].items() if a != "missing_frames"} == \
            {a: b for a, b in none["pilots"][k].items() if a != "missing_frames"}


def test_gate_check_takes_a_row_without_a_statistic_as_unknown(tmp_path):
    """The gate skipped a flagged frame of mask-on bin 1 whose row the file holds as all ones. That row is no
    decision: the bin is uncovered (left out and counted), not failed as a kept frame that was skipped. A mask-off
    bin with such a row is still checked."""
    flagged = rec.flags(syn.pairs(80, 2), syn.WORD)
    i = int(np.flatnonzero(flagged[10:20])[0]) + 10
    assert p1b_run(tmp_path / "on", blank=[i]) == 0
    r = p1b_report(tmp_path / "on")["pilots"]["2869"]
    assert r["missing_frames"] == 1 and r["frames"] == 79 and r["uncovered"] == 1 and r["on"]["bins"] == 3
    assert r["flagged_frames"] == int(flagged.sum()) - 1
    assert p1b_run(tmp_path / "off", blank=[20, 21, 22], corrupt=2) == 1  # a skip in mask-off bin 2 still fails
    assert p1b_report(tmp_path / "off")["pilots"]["2869"]["off"]["failed"] == 1


def test_gate_check_needs_a_mask_off_bin(tmp_path):
    """The mask on throughout: the off half of the switch test is not made, so the pilot check is not run."""
    assert p1b_run(tmp_path, all_on=True) == 2
    r = p1b_report(tmp_path)
    assert r["not_run"]["every pilot: mask-on skips equal flagged pairs, mask-off none"].count("no mask-off sample") == 2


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
    assert r["not_run"] == {name: "; ".join(f"{k}: no mask-on sample with a flagged pair that the counts can attribute"
                                            for k in ("2531 (channel 18)", "2869 (channel 29)"))}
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
    later = lambda start: [(syn.seq_time(start[-1] + 10**9, PF), True), (syn.seq_time(start[-1] + 2 * 10**9, PF), False)]
    assert p1b_run(tmp_path, schedule=later) == 2
    r = p1b_report(tmp_path)
    names = {"frac_dtv_mask_enabled agrees with the schedule", "no DTV skips where the schedule has the mask off"}
    assert set(r["not_run"]) == names and not names & set(r["checks"]) and all(r["checks"].values())
    assert r["schedule"]["schedule_states"] == dict(on=0, off=0, mixed=0, unresolved=0, unscheduled=32)
    assert all("32 of 32 N2 samples are unscheduled" in why for why in r["not_run"].values())
    assert "schedule: N2 samples on 0, off 0, mixed 0, unresolved 0, unscheduled 32" in capsys.readouterr().out
    # the run's own schedule: both checks are made
    own = lambda start: [(syn.seq_time(s, PF), b % 2) for b, s in enumerate(start)]
    assert p1b_run(tmp_path / "own", schedule=own) == 0
    assert names <= set(p1b_report(tmp_path / "own")["checks"])
    # a schedule with the mask on throughout has no mask-off sample to check
    on = lambda start: [(syn.seq_time(start[0], PF), True)]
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
    """--n2 with the files of every pipeline passes. It is not run, exit 2, on a file holding only a bin no gate
    acts on, when the sister pipeline's file is missing, and when the replay is cut short; reference bins with no
    N2 sample are counted."""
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
    assert c["not_run"] == ["140 of 160 reference bins not compared (140 with no N2 sample, 0 lossy)",
                            "pipeline pilots: none of its 60 reference bins compared",
                            "pipeline sister: none of its 40 gated reference bins compared",
                            "no bin compared is one the reference gates"]
    capsys.readouterr()
    assert check(only1000) == 2
    assert "NOT RUN  pipeline sister: none of its 40 gated reference bins compared" in capsys.readouterr().out
    # the sister pipeline's file is missing; with its ungated bin 1000 in the pilots' file it is still not checked
    assert check(both[1]) == 2
    c = replay_reference.check_n2(PF, ref, [both[1], only1000])
    assert c["failed"] == [] and c["not_run"] == ["80 of 160 reference bins not compared (80 with no N2 sample, 0 lossy)",
                                                  "pipeline sister: none of its 40 gated reference bins compared"]
    assert check(both[1], only1000) == 2
    # a replay cut short: the bins it lacks are counted, the ones it has are compared, and the check is incomplete
    short = [n2_of(tmp_path / "s.h5", sister, bins=15), n2_of(tmp_path / "p.h5", pilots, bins=15)]
    c = replay_reference.check_n2(PF, ref, short)
    assert c["missing"] == 8 * 5 and c["pipelines"]["sister"]["missing"] == 25 and c["failed"] == []
    assert c["not_run"] == ["40 of 160 reference bins not compared (40 with no N2 sample, 0 lossy)"]
    assert check(*short) == 2
    # a dead gate on the sister bins still fails
    dead = n2_of(tmp_path / "dead.h5", sister, dead=[2532, 2870])
    assert check(dead, both[1]) == 1 and replay_reference.check_n2(PF, ref, [dead, both[1]])["not_run"] == []


@pytest.mark.parametrize("fault", ["half-length", "mask-off", "off-grid", "stale-npz"])
def test_replay_n2_check_holds_samples_to_the_manifest(tmp_path, fault):
    """N2 samples of half the bin length, with the mask off, or starting between reference bins fail, though
    their DTV ticks match; an .npz an earlier run left in OUT_DIR is not read as a pipeline."""
    _, _, sister, pilots = replay(tmp_path, n=400)
    ref = tmp_path / "ref"
    freqs = sister["coarse_freq"].tolist()
    starts = sister["bin_start"]
    dtv = 2 * N_PF * sister["dtv_pairs"].T
    length, enabled = np.full(starts.size, 20 * N_PF), np.ones(dtv.shape)
    if fault == "half-length":
        length[3] //= 2
    elif fault == "mask-off":
        enabled[1, 3] = 0
    elif fault == "off-grid":
        starts = starts.copy()
        starts[3] += N_PF
    elif fault == "stale-npz":
        np.savez(ref / "old.npz", **dict(sister))
    syn.write_n2(tmp_path / "sister.h5", PF, freqs, starts, length, dtv, enabled)
    paths = [str(tmp_path / "sister.h5"), n2_of(tmp_path / "pilots.h5", pilots)]
    c = replay_reference.check_n2(PF, ref, paths)
    if fault == "stale-npz":
        assert c["failed"] == [] and c["not_run"] == [] and set(c["pipelines"]) == {"sister", "pilots"}
    else:
        assert c["failed"] and replay_reference.main([str(ref), "--n2", *paths]) == 1


def test_replay_reference_refuses_an_incomplete_command(tmp_path, capsys):
    with pytest.raises(SystemExit):
        replay_reference.main(["--n2", str(tmp_path / "x.h5")])
    with pytest.raises(SystemExit):
        replay_reference.main([str(tmp_path / "out"), "--stat", str(tmp_path / "stat.npz")])
    with pytest.raises(ValueError, match="positive even"):
        replay(tmp_path, frames_per_bin=0)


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


@pytest.mark.parametrize("word, decision", [(syn.WORD, msg.KEEP), (64000, msg.FLAG)])
def test_replay_decides_a_row_without_a_statistic_as_kotekan_s_sender_does(tmp_path, word, decision):
    """A row of all ones is decided like any row by Kotekan (DtvRelayMessages decide, and DtvRfiMask, which takes
    only (0, all ones) as untested): kept at a word above 2^16, flagged below. The reference decides it the same
    way, so the gate compares row by row, but leaves it out of the totals and counts it."""
    assert msg.decide((2**64 - 1, 2**64 - 1), word) == decision
    n = 200
    seq = SEQ0 + N_PF * np.arange(n)
    stat = np.stack([syn.pairs(n, 4), syn.pairs(n, 5), syn.pairs(n, 6)], axis=1)
    stat[:7, 0] = stat[50, 1] = np.uint64(2**64 - 1)
    syn.write_pairs(tmp_path / "stat.npz", seq, [2531, 2869, 3115], stat)
    bundle = syn.bundle({18: 2531, 29: 2869, 36: 3115}, word=word)
    s = replay_reference.run(PF, bundle, [str(tmp_path / "stat.npz")], {"pilots": [2531, 2869, 3115]}, "clean", 20,
                             tmp_path / "ref")
    assert s["rows_without_statistic"] == {"2531": 7, "2869": 1, "3115": 0}
    ref = np.load(tmp_path / "ref" / "pilots.npz")
    gate = ref["gate"]
    assert gate[:7, 0].tolist() == [decision == msg.KEEP] * 7 and gate[50, 1] == (decision == msg.KEEP)
    # the totals are those of the frames with a statistic: as if the rows without one were kept, minus those
    p = s["pipelines"]["pilots"]
    assert p["frames_without_statistic"] == {"2531": 7, "2869": 1}
    left = np.zeros(gate.shape, bool)
    left[:7, 0] = left[50, 1] = True
    flagged = (gate == 0) & ~left
    assert p["rejected_frames"] == {str(k): int(flagged[:, j].sum()) for j, k in enumerate([2531, 2869, 3115])
                                    if flagged[:, j].any()}
    skips = replay_reference.dtv_pairs((gate | left).astype(np.uint8), 20)
    assert p["dtv_pairs"] == {str(k): int(skips[:, j].sum()) for j, k in enumerate([2531, 2869, 3115])
                              if skips[:, j].any()}
    assert sum(p["codes"].values()) == gate.size - 8
    if decision == msg.FLAG:
        # flagged as decided, yet neither a rejected frame nor a DTV-skipped pair in the totals
        assert p["rejected_frames"]["2531"] == int((gate[:, 0] == 0).sum()) - 7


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
    (dict(case="drop2"), "rule-masked frames at most 1e-05 per channel, at most 2 in a row"),
    (dict(lag=0.05), "lag p99.9 under one frame"),
])
def test_shadow_fails(tmp_path, kw, failed):
    r = shadow_records(tmp_path, **kw)
    assert [k for k, ok in r["checks"].items() if not ok] == [failed]


B29 = syn.bundle({29: 2869}, control=3115)


def sister_run(tmp_path, n, sent, files=1, lost_file=None, **kw):
    """A sister of channel 29 (bin 2870, with 1000) through pilot_proxy.relay.receiver at the Pathfinder's depth: the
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
        if j == lost_file:
            continue
        rec.save_receiver(tmp_path / f"rx_{part[0][0]}.npz", "dtv_relay_receiver", [2870, 1000], [r[0] for r in part],
                          [r[1] for r in part], [29], [r[2] for r in part], np.array([r[3] for r in part])[:, None])
    return shadow.run(PF, B29, [str(tmp_path / "stat.npz")], [str(tmp_path / "rx_*.npz")], **kw)


RULE_CHECK = "rule-masked frames at most 1e-05 per channel, at most 2 in a row"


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


def test_shadow_leaves_out_the_frames_after_the_pilots_last_row(tmp_path):
    """The detector sends its rows in frames of many blocks, and the last, partial frame is not sent when its
    pipeline stops: the run's last decided frames have no pilot row. Up to stat_tail_frames of them are left out
    and reported. More than that, or a row missing before the pilot's last one, fails as before."""
    n, k = 1200, 40
    sister_run(tmp_path, n, lambda i: True)
    seq, stat = SEQ0 + N_PF * np.arange(n), syn.pairs(n, 5)
    go = lambda **kw: shadow.run(PF, B29, [str(tmp_path / "stat.npz")], [str(tmp_path / "rx_*.npz")], **kw)
    check = "every decided frame has a pilot row"
    syn.write_pairs(tmp_path / "stat.npz", seq[:-k], [2869], stat[:-k, None])
    r = go()
    assert r["channels"]["29"]["no_pilot_row"] == k and r["channels"]["29"]["after_last_pilot_row"] == 0
    assert [name for name, ok in r["checks"].items() if not ok] == [check]
    r = go(stat_tail_frames=k)
    x = r["channels"]["29"]
    assert all(r["checks"].values()), r["checks"]
    assert x["no_pilot_row"] == 0 and x["after_last_pilot_row"] == k and x["wrong_bit"] == 0
    assert x["compared"] == go()["channels"]["29"]["compared"] and r["stat_tail_frames"] == k
    r = go(stat_tail_frames=k - 1)
    assert r["channels"]["29"]["no_pilot_row"] == k and not r["checks"][check]
    inside = np.r_[0:500, 501:n - k]  # a row missing inside the run is not the tail
    syn.write_pairs(tmp_path / "stat.npz", seq[inside], [2869], stat[inside][:, None])
    r = go(stat_tail_frames=k)
    x = r["channels"]["29"]
    assert x["no_pilot_row"] == 1 and x["after_last_pilot_row"] == k and not r["checks"][check]


def test_shadow_takes_an_all_ones_pilot_row_as_no_row(tmp_path):
    """A pilot row of all ones holds no statistic. A decided frame with such a row is not compared (flags() would
    read it as a keep at every word above 2^16): inside the run it fails as a frame without a pilot row, and at the
    end it is left out with the tail."""
    n, k = 1200, 40
    sister_run(tmp_path, n, lambda i: True)
    seq, stat = SEQ0 + N_PF * np.arange(n), syn.pairs(n, 5)
    assert shadow.truth_lookup({2869: (seq[:2], np.array([[2**64 - 1] * 2, stat[1]], np.uint64))}, 2869,
                               syn.WORD)(seq[:3]).tolist() == [-1, 1 - int(rec.flags(stat[1], syn.WORD)), -1]
    go = lambda **kw: shadow.run(PF, B29, [str(tmp_path / "stat.npz")], [str(tmp_path / "rx_*.npz")], **kw)
    check = "every decided frame has a pilot row"
    clean = go()["channels"]["29"]
    blank = stat.copy()
    blank[500] = 2**64 - 1
    blank[n - k:] = 2**64 - 1
    syn.write_pairs(tmp_path / "stat.npz", seq, [2869], blank[:, None])
    r = go(stat_tail_frames=k)
    x = r["channels"]["29"]
    assert x["no_pilot_row"] == 1 and x["after_last_pilot_row"] == k and not r["checks"][check]
    assert x["compared"] == clean["compared"] - k - 1 and x["wrong_bit"] == 0
    blank[500] = stat[500]
    syn.write_pairs(tmp_path / "stat.npz", seq, [2869], blank[:, None])
    r = go(stat_tail_frames=k)
    assert all(r["checks"].values()), r["checks"]
    assert r["channels"]["29"]["no_pilot_row"] == 0 and r["channels"]["29"]["after_last_pilot_row"] == k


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


def test_shadow_checks_one_part_of_a_run(tmp_path):
    """The pilot node restarts inside the run (40 frames silent): the whole run fails the rule bound, and the part
    after the restart, chosen with seq_range, passes on its own."""
    silent = lambda i: not 280 <= i < 320
    part = (SEQ0 + 330 * N_PF, SEQ0 + 1199 * N_PF)
    r = sister_run(tmp_path, 1200, silent, files=4, seq_range=part)
    assert all(r["checks"].values()) and not r["not_run"], r["checks"]
    assert r["channels"]["29"]["frames"] == 870 and r["seq_range"] == list(part)
    assert not sister_run(tmp_path / "all", 1200, silent, files=4)["checks"][RULE_CHECK]


def test_shadow_counts_a_burst_across_files(tmp_path):
    """Three decisions lost in a row across the end of a record file: the burst bound fails, whatever the share.
    Two in a row pass."""
    r = sister_run(tmp_path / "3", 1200, lambda i: not 299 <= i < 302, files=4, max_rule=1.0)
    assert r["channels"]["29"]["rule_burst"] == 3 and [k for k, ok in r["checks"].items() if not ok] == [
        "rule-masked frames at most 1 per channel, at most 2 in a row"]
    r = sister_run(tmp_path / "2", 1200, lambda i: not 299 <= i < 301, files=4, max_rule=1.0)
    assert r["channels"]["29"]["rule_burst"] == 2 and all(r["checks"].values()), r["checks"]


def test_shadow_reports_a_missing_record_file_incomplete(tmp_path, capsys):
    """The second of four record files is missing: its 300 frames are neither compared nor counted, and the
    comparison is incomplete, not passed."""
    r = sister_run(tmp_path, 1200, lambda i: True, files=4, lost_file=1)
    assert all(r["checks"].values()), r["checks"]
    assert list(r["not_run"]) == ["every frame of each pipeline is recorded"]
    assert r["unrecorded"] == {"dtv_relay_receiver 2870": dict(missing=300, gaps=[(SEQ0 + 300 * N_PF, 300)])}
    assert rec.print_checks(r) == 2 and "NOT RUN" in capsys.readouterr().out
    assert not sister_run(tmp_path / "all", 1200, lambda i: True, files=4)["not_run"]


def test_shadow_reports_a_listed_bin_with_no_record_incomplete(tmp_path):
    """The run relays to 2870 and 2871; the records hold 2870 only."""
    r = shadow_records(tmp_path, sister_freq_ids=[2870], checked_freq_ids=[2870, 2871])
    assert all(r["checks"].values()), r["checks"]
    assert r["not_run"] == {"every listed sister bin has a record": "no record holds freq [2871]"}
    assert not shadow_records(tmp_path / "one", sister_freq_ids=[2870], checked_freq_ids=[2870])["not_run"]


def test_shadow_reports_a_bit_used_after_its_deadline(tmp_path):
    """One bit arrives 88.08 ms after its write, past the two-frame deadline; the receiver still held the frame and
    used it. The lag percentile does not show it; the count beside it does, and no check fails on it."""
    _, stat, sister, _ = replay(tmp_path)
    n = sister["seq"].size
    t_write = T * np.arange(n)
    lag = np.full(n, 0.005)
    lag[600] = 0.08808
    rec.save_receiver(tmp_path / "sister.npz", "sister", sister["coarse_freq"], sister["seq"], sister["codes"],
                      [18, 29], t_write, np.stack([t_write + lag] * 2, axis=1))
    r = shadow.run(PF, PF_BUNDLE, [str(tmp_path / "stat.npz")], [str(tmp_path / "sister.npz")])
    assert r["lag_ms"]["p999"] < 6 and r["after_deadline"] == dict(n=2, max_ms=88.08)
    assert r["channels"]["29"]["after_deadline"] == dict(n=1, max_ms=88.08)
    assert all(r["checks"].values()), r["checks"]
    # a record that gives each frame's release and deadline: the deadline is read, not assumed
    rec.save_receiver(tmp_path / "sister.npz", "sister", sister["coarse_freq"], sister["seq"], sister["codes"],
                      [18, 29], t_write, np.stack([t_write + lag] * 2, axis=1), t_write + 0.09, t_write + 3 * T)
    r = shadow.run(PF, PF_BUNDLE, [str(tmp_path / "stat.npz")], [str(tmp_path / "sister.npz")])
    assert r["after_deadline"] == dict(n=0, max_ms=None) and all(r["checks"].values())


def test_shadow_reads_the_decision_time_and_the_run_of_a_record(tmp_path):
    """A record with t_decision, epoch and run (Kotekan's record fields). The lag is t_decision - t_write, overdue
    decisions are t_decision > t_deadline, and a keep needs a usable decision, not just an arrival: frame 10 had a
    packet arrive (t_arrival) but no usable decision, and is kept, which fails. Without t_decision the same record
    passes, as before."""
    _, stat, sister, _ = replay(tmp_path)
    n = sister["seq"].size
    t_write = T * np.arange(n)
    t_arr = np.stack([t_write + 0.002] * 2, axis=1)
    t_dec = t_arr + 0.003
    t_dec[600, 1] = t_write[600] + 0.09  # decided 90 ms after its write, past the 2-frame deadline
    args = (sister["coarse_freq"], sister["seq"], sister["codes"], [18, 29], t_write, t_arr, t_write + 0.1,
            t_write + 2 * T)
    rec.save_receiver(tmp_path / "sister.npz", "sister", *args, t_decision=t_dec, epoch=5, run=7)
    go = lambda: shadow.run(PF, PF_BUNDLE, [str(tmp_path / "stat.npz")], [str(tmp_path / "sister.npz")])
    r = go()
    assert all(r["checks"].values()), r["checks"]
    assert r["lag_from"] == "t_decision" and r["lag_ms"]["p50"] == 5.0
    assert r["after_deadline"] == dict(n=1, max_ms=90.0) and r["channels"]["29"]["after_deadline"]["n"] == 1
    kept = int(np.flatnonzero((sister["codes"][:, 1] & 0x0F) == msg.KEPT)[0])
    t_dec[kept, 1] = np.nan
    rec.save_receiver(tmp_path / "sister.npz", "sister", *args, t_decision=t_dec, epoch=5, run=7)
    r = go()
    assert r["channels"]["29"]["kept_without_bit"] == 1 and not r["checks"]["no frame kept without its bit"]
    rec.save_receiver(tmp_path / "sister.npz", "sister", *args)
    r = go()
    assert "lag_from" not in r and all(r["checks"].values()) and r["lag_ms"]["p50"] == 2.0


def test_shadow_fails_a_reject_with_the_wrong_reason(tmp_path):
    """A frame the pilot flags, recorded as no-decision: the bit is right, the reason is not."""
    _, stat, sister, _ = replay(tmp_path)
    n = sister["seq"].size
    codes = sister["codes"].copy()
    i = int(np.flatnonzero(rec.flags(stat[:, 1], syn.WORD) & (stat[:, 1, 1] != 0))[0])
    codes[i, 1] = msg.UNDECIDED | msg.REJECT_BIT
    t_write = T * np.arange(n)
    rec.save_receiver(tmp_path / "sister.npz", "sister", sister["coarse_freq"], sister["seq"], codes, [18, 29],
                      t_write, np.stack([t_write + 0.005] * 2, axis=1))
    r = shadow.run(PF, PF_BUNDLE, [str(tmp_path / "stat.npz")], [str(tmp_path / "sister.npz")])
    assert r["channels"]["29"]["wrong_reason"] == 1 and r["channels"]["29"]["wrong_bit"] == 0
    assert [k for k, ok in r["checks"].items() if not ok] == ["every received bit equals the pilot's decision"]


@pytest.mark.parametrize("byte", [0, msg.NOT_RELAYED, msg.KEPT | msg.REJECT_BIT, msg.DTV])
def test_shadow_fails_a_byte_that_is_no_release_code(tmp_path, byte):
    """A zero byte, a checked bin not relayed, a keep with the reject bit, a reject without it: the record is not
    what a receiver writes. The reasons stay shares of the frames counted."""
    _, stat, sister, _ = replay(tmp_path)
    n = sister["seq"].size
    codes = sister["codes"].copy()
    codes[7, 1] = byte
    t_write = T * np.arange(n)
    rec.save_receiver(tmp_path / "sister.npz", "sister", sister["coarse_freq"], sister["seq"], codes, [18, 29],
                      t_write, np.stack([t_write + 0.005] * 2, axis=1))
    r = shadow.run(PF, PF_BUNDLE, [str(tmp_path / "stat.npz")], [str(tmp_path / "sister.npz")])
    assert r["illegal_codes"] == {"sister 2532": dict(bytes=1, first=[byte])}
    assert not r["checks"]["every code byte is a release code"]
    assert all(abs(sum(x["reasons"].values()) - 1) < 1e-12 for x in r["channels"].values())


def test_shadow_reports_the_frames_released_off_at_a_switch(tmp_path):
    """The mask switched off at frame 600: the receiver releases the frames still waiting as OFF, with no decision.
    The first two OFF frames are reported as not compared at the switch boundary; nothing fails."""
    _, stat, sister, _ = replay(tmp_path)
    n = sister["seq"].size
    codes = sister["codes"].copy()
    codes[600:, :2] = msg.OFF
    t_write = T * np.arange(n)
    t_arr = np.stack([t_write + 0.005] * 2, axis=1)
    t_arr[600:602] = np.nan
    rec.save_receiver(tmp_path / "sister.npz", "sister", sister["coarse_freq"], sister["seq"], codes, [18, 29],
                      t_write, t_arr)
    r = shadow.run(PF, PF_BUNDLE, [str(tmp_path / "stat.npz")], [str(tmp_path / "sister.npz")])
    assert all(x["not_compared_switch_boundary"] == 2 and x["compared"] == 600 for x in r["channels"].values())
    assert all(r["checks"].values()), r["checks"]


@pytest.mark.parametrize("second", ["same", "differs", "other-run", "same-run", "old-and-new"])
def test_shadow_refuses_rows_two_files_give_differently(tmp_path, second):
    """Two files of one pipeline share frames 300 to 399. Equal rows are one frame; different rows are refused,
    naming both files and a restart as the likely cause. Files of two runs are two pipelines, and so are a file with
    run fields and one without; the report names them."""
    _, stat, sister, _ = replay(tmp_path)
    n = sister["seq"].size
    t_write = T * np.arange(n)
    t_arr = np.stack([t_write + 0.005] * 2, axis=1)
    codes = sister["codes"].copy()
    args = sister["coarse_freq"], sister["seq"], codes, [18, 29], t_write, t_arr
    part = lambda a, lo, hi: a[lo:hi] if np.ndim(a) and len(a) == n else a
    rec.save_receiver(tmp_path / "rx_a.npz", "rx", *[part(a, 0, 400) for a in args])
    if second == "differs":
        codes = codes.copy()
        codes[350, 1] = msg.KEPT if codes[350, 1] != msg.KEPT else msg.DTV | msg.REJECT_BIT
    rec.save_receiver(tmp_path / "rx_b.npz", "rx", *[part(a, 300, n) for a in
                                                     (args[0], args[1], codes, *args[3:])])
    if second in ("other-run", "same-run", "old-and-new"):
        for name, run in (("rx_a", 1), ("rx_b", 2 if second == "other-run" else 1))[second == "old-and-new":]:
            z = dict(np.load(tmp_path / f"{name}.npz"))
            np.savez(tmp_path / f"{name}.npz", **z, run=np.array(run))
    go = lambda: shadow.run(PF, PF_BUNDLE, [str(tmp_path / "stat.npz")], [str(tmp_path / "rx_*.npz")])
    if second == "differs":
        with pytest.raises(ValueError, match="rx_a.npz and .*rx_b.npz: a restart that reused sequence numbers"):
            go()
    elif second in ("other-run", "old-and-new"):  # frames are keyed by (run, epoch, seq): two pipelines
        r = go()
        assert all(r["checks"].values()) and not r["not_run"] and r["pipelines"] == 2
        assert r["channels"]["29"]["frames"] == n + 100
        name = f"rx {sister['coarse_freq'][0]}"
        first = f"{name} run 1 epoch None" if second == "other-run" else f"{name} (no run)"
        assert r["separated_pipelines"] == {name: sorted([first, f"{name} run {1 + (second == 'other-run')} epoch None"])}
    else:
        r = go()
        assert all(r["checks"].values()) and not r["not_run"] and r["channels"]["29"]["frames"] == n
        assert "separated_pipelines" not in r


B2829 = syn.bundle({28: 2838, 29: 2869}, control=3115)


@pytest.mark.parametrize("edge", ["both", "own-only", "no-remote-bit"])
def test_shadow_compares_an_edge_bin_with_every_channel_it_lies_in(tmp_path, edge):
    """A pipeline holds the pilot of 28 (2838), the 28/29 edge bin 2867 and 2870 of 29. The edge bin must keep
    exactly when 28 (decided here) and 29 (relayed) both keep, and its keep must carry 29's arrival."""
    n = 400
    seq = SEQ0 + N_PF * np.arange(n)
    stat = np.stack([syn.pairs(n, 3), syn.pairs(n, 4)], axis=1)
    syn.write_pairs(tmp_path / "stat.npz", seq, [2838, 2869], stat)
    k28, k29 = (~rec.flags(stat[:, j], syn.WORD) for j in (0, 1))
    code = lambda keep: np.where(keep, msg.KEPT, msg.DTV | msg.REJECT_BIT)
    edge_keep = k28 if edge == "own-only" else k28 & k29
    codes = np.stack([np.full(n, msg.MASKED | msg.REJECT_BIT), code(edge_keep), code(k29)], axis=1)
    t_write = T * np.arange(n)
    t29 = t_write + 0.005
    if edge == "no-remote-bit":
        t29 = np.where(k28 & k29 & (np.arange(n) % 2 == 0), np.nan, t29)
        codes[:, 2] = np.where(np.isnan(t29), msg.TIMEOUT | msg.REJECT_BIT, codes[:, 2])
        codes[:, 1] = np.where(np.isnan(t29), msg.KEPT, codes[:, 1])
    rec.save_receiver(tmp_path / "rx.npz", "rx", [2838, 2867, 2870], seq, codes, [28, 29], t_write,
                      np.stack([np.full(n, np.nan), t29], axis=1))
    r = shadow.run(PF, B2829, [str(tmp_path / "stat.npz")], [str(tmp_path / "rx.npz")], max_rule=1.0,
                   max_burst=n, sister_freq_ids=[2867, 2870])
    failed = [k for k, ok in r["checks"].items() if not ok]
    if edge == "both":
        assert not failed and not r["edge_bin_mismatches"], failed
    elif edge == "own-only":
        assert r["edge_bin_mismatches"] == {"28-29": int((k28 & ~k29).sum())}
        assert failed == ["every received bit equals the pilot's decision"]
    else:
        assert r["edge_bin_kept_without_bit"] == {"28-29": int(np.isnan(t29).sum())}
        assert failed == ["no frame kept without its bit"]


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
           gated=True, tool=mask_onoff, keep_share=0.6, drop=(), opposite=False, neighbour=False, blank=()):
    """Channel 29 and the control on CHIME; N2 bins alternate mask off and on. schedule: a function of the bin
    starts giving the schedule rows, written to a CSV; file_state False leaves frac_dtv_mask_enabled out. fmt: n2
    (hdf5N2Write), archive or raw (CHIME's VisTranspose and VisWriter files, which keep no DTV counts). gated False
    writes no DTV skips. drop: channel 29 bins left out of the N2 file; opposite: its sister bins in the opposite
    mask state to the pilot bin, their DTV skips following their own state; neighbour: channel 28 (pilot 629) is
    relayed as well, so the pilot bin 614, on the 28/29 edge, keeps only frames both pilots keep. blank: frames of
    channel 29 whose row the file holds as all ones (no statistic); the gate and the power follow the true rows."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    n = bins * per_bin
    seq = SEQ0 // N_PF * N_CH + N_CH * np.arange(n)
    stat = syn.pairs(n, 7, keep_share=keep_share)
    channel = [k for k in range(590, 625) if 29 in msg.bin_channels(CH, k)]
    keep = ~rec.flags(stat, syn.WORD)
    skip = syn.pair_skips(keep.astype(np.uint8))
    skip614 = skip
    if neighbour:
        x29 = rec.ratio(stat) - 1  # 28 flags the frames 29 keeps with the largest excess: the gates differ in x
        flag28 = keep & (x29 >= np.quantile(x29[keep], 0.6))
        stat28 = np.where(flag28[:, None], np.array([2**40, 1], np.uint64), np.array([0, 1], np.uint64))
        syn.write_pairs(tmp_path / "stat.npz", seq, [614, 629], np.stack([stat, stat28], axis=1))
        skip614 = syn.pair_skips((keep & ~rec.flags(stat28, syn.WORD)).astype(np.uint8))
    else:
        written = stat.copy()
        written[list(blank)] = np.uint64(2**64 - 1)
        syn.write_pairs(tmp_path / "stat.npz", seq, [614], written[:, None])
    channel = [k for k in channel if k not in drop]
    on = np.arange(bins) % 2 == 1
    x = rec.ratio(stat) - 1
    rng = np.random.default_rng(8)
    power, dtv = [], []
    state = {k: ~on if opposite and k != 614 else on for k in channel}
    for k in channel:
        sk = skip614 if k == 614 else skip
        p = np.empty(bins)
        for b in range(bins):
            use = slice(b * per_bin, (b + 1) * per_bin)
            frames = ~sk[use] if on[b] and removed else np.ones(per_bin, bool)
            p[b] = 10.0 * (1 + rng.normal(0, 1e-4)) + (40.0 * x[use][frames].mean() if k == 614 else 0)
        power.append(p)
        dtv.append(sk.reshape(bins, -1).sum(axis=1) * N_CH * state[k] * gated)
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
                     np.array([state.get(k, on) for k in freqs]) if file_state else None, power=power)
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
    bundle = syn.bundle({28: 629, 29: 614}, control=491) if neighbour else CH_BUNDLE
    if tool is gate_check:
        return gate_check.run(CH, bundle, [str(tmp_path / "stat.npz")], [n2], schedule_path=path)
    return mask_onoff.run(CH, bundle, [str(tmp_path / "stat.npz")], [n2], out_dir=tmp_path, schedule_path=path)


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


def test_c4_needs_a_vetoed_pair_in_every_bin(tmp_path):
    """Pairs that never flag a frame: the mask has nothing to remove, so neither row is accepted. NOT RUN."""
    r = c4_run(tmp_path, keep_share=1.0)
    assert r["checks"] == {} and "no mask-on sample in which the pairs flag a frame" in r["not_run"]["ch29"]
    assert rec.print_checks(r) == 2


def test_c4_needs_every_bin_of_the_channel(tmp_path):
    """Two of the channel's 16 bins: the pilot and one sister. NOT RUN, naming the bins with no sample."""
    channel = [k for k in range(590, 625) if 29 in msg.bin_channels(CH, k)]
    r = c4_run(tmp_path, drop=[k for k in channel if k not in (613, 614)])
    assert r["checks"] == {} and r["not_run"]["ch29"].startswith(f"bins {channel[:-2]} have no N2 sample")


def test_c4_compares_the_pilot_with_sisters_in_the_same_state(tmp_path):
    """Every sister bin in the opposite state to the pilot bin: no N2 bin to compare, so the line test does not
    pass."""
    r = c4_run(tmp_path, opposite=True)
    x = r["channels"]["29"]["row5"]
    assert x["unmatched"] == 12 and x["bins_on"] == x["bins_off"] == 0
    assert r["checks"] == {"row 4 and row 5 pass on every channel": False}


def test_c4_predicts_the_pilot_bin_from_its_own_gate(tmp_path):
    """The pilot bin 614 lies on the 28/29 edge, and both channels are relayed: it keeps only frames both pilots
    keep, and the prediction is made over those frames."""
    r = c4_run(tmp_path, neighbour=True)
    x = r["channels"]["29"]
    assert x["row4"]["614"]["on"]["failed"] == 0 and x["row5"]["agrees"] and x["row5"]["far_below"], x["row5"]


def test_c4_takes_a_pilot_row_without_a_statistic_as_unknown(tmp_path):
    """The gate skipped a flagged frame of mask-on bin 1 whose row the file holds as all ones. That row is no
    decision: the bin is uncovered (left out and counted), not failed as a kept frame that was skipped, and the row
    is counted in missing_frames. A row of all ones in a mask-off bin changes nothing but the count."""
    flagged = rec.flags(syn.pairs(12 * 40, 7, keep_share=0.6), syn.WORD)
    i = int(np.flatnonzero(flagged[40:80])[0]) + 40
    whole = c4_run(tmp_path / "whole")["channels"]["29"]
    r = c4_run(tmp_path / "on", blank=[i])
    ch = r["channels"]["29"]
    assert ch["missing_frames"] == 1 and whole["missing_frames"] == 0
    assert ch["row4"]["614"]["uncovered"] == 1 and ch["row4"]["614"]["on"]["failed"] == 0
    assert ch["row4"]["614"]["on"]["bins"] == whole["row4"]["614"]["on"]["bins"] - 1
    assert ch["row4_pass"] and r["checks"]["row 4 and row 5 pass on every channel"]
    off = c4_run(tmp_path / "off", blank=[2])["channels"]["29"]  # frame 2 lies in mask-off bin 0
    assert off["missing_frames"] == 1 and off["row4"] == whole["row4"]


def test_c4_with_no_pilot_row_with_a_statistic_is_not_run_and_says_why(tmp_path):
    """Every row of channel 29's pilot is all ones: nothing to compare. NOT RUN with that reason, and no pass or
    fail value for row 4."""
    r = c4_run(tmp_path, blank=range(12 * 40))
    ch = r["channels"]["29"]
    assert ch["missing_frames"] == 480 and ch["row4_pass"] is None
    assert r["not_run"]["ch29"] == "the pilot 614 has no dtv_stat row with a statistic pair (480 rows without one)"
    assert r["checks"] == {} and rec.print_checks(r) == 2


def test_c4_refuses_a_records_pattern_that_names_no_file(tmp_path):
    c4_run(tmp_path)
    with pytest.raises(ValueError, match="names no file"):
        mask_onoff.run(CH, CH_BUNDLE, [str(tmp_path / "stat.npz")], [str(tmp_path / "n2.h5")],
                       record_paths=[str(tmp_path / "rx_*.npz")])


def test_c4_does_not_pass_a_bundle_that_relays_no_channel(tmp_path):
    c4_run(tmp_path)
    r = mask_onoff.run(CH, syn.bundle({}, control=491), [str(tmp_path / "stat.npz")], [str(tmp_path / "n2.h5")])
    assert r["checks"] == {} and r["not_run"] == {"row 4 and row 5": "the bundle relays no channel"}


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
    # the first frame whose start time is at or after the switch's time, also within the first FPGA tick
    for dt, first_on in ((0, 13), (1, 14), (-1, 13)):
        sched = rec.Schedule([(t(s0), False), (t(s0 + 13 * n_f) + dt, True)], syn.FRAME0_NS, syn.SEQ_NS)
        assert sched.samples(s0 + n_f * np.array([12, 13, 14]), [n_f] * 3, n_f).tolist() == \
            ["off"] + ["on" if k >= first_on else "off" for k in (13, 14)], dt


def test_a_reposted_switch_leaves_its_interval_unresolved(tmp_path):
    """The off switch posted twice (the first read-back failed): between its two valid times one stage may be off
    and the other still on. The bins there are unresolved, neither failed nor passed, whatever the file says."""
    start = SEQ0 + N_PF * 10 * np.arange(8)
    t = lambda b: syn.seq_time(start[b], PF)
    sched = tmp_path / "s.csv"
    rows = [(t(b), b % 2) for b in range(8)]
    syn.write_schedule(sched, rows)
    assert p1b_run(tmp_path) == 0
    args = ["--bundle", str(tmp_path / "b.json"), "--stat", str(tmp_path / "stat.npz"), "--n2", str(tmp_path / "n2.h5"),
            "--schedule", str(sched)]
    assert gate_check.main(args) == 0
    half = (t(1) - t(0)) // 2
    reposted = rows[:4] + [(t(4) - half, False), (t(4) + half, False)] + rows[5:]
    syn.write_schedule(sched, reposted)  # bin 3 is on; off posted inside it, posted again inside bin 4
    reposts = []
    assert [e for _, e in rec.load_schedule(sched, reposts)] == [False, True] * 4
    assert reposts == [(t(4) - half, t(4) + half)]
    r = gate_check.run(PF, PF_BUNDLE, [str(tmp_path / "stat.npz")], [str(tmp_path / "n2.h5")],
                       schedule_path=str(sched))
    assert all(x["unresolved"] == 2 for x in r["pilots"].values()), r["pilots"]
    assert r["schedule"]["schedule_states"]["unresolved"] == 2 * len(r["pilots"]) + 2 * r["other_bins"]["bins"]
    assert all(r["checks"].values()), r["checks"]


def test_schedule_resolves_past_times_and_keeps_every_pending_switch(tmp_path):
    posted = 1_765_000_123_400_000_000
    assert rec.switch_time_ns(posted - 1, posted) == 1_765_000_125_000_000_000  # next whole 5 s at least 1 s on
    assert rec.switch_time_ns(posted + 1, posted) == posted + 1
    rows = [(posted + 20 * 10**9, True, posted), (posted + 40 * 10**9, False, posted + 10 * 10**9),
            (0, True, posted + 60 * 10**9)]
    syn.write_schedule(tmp_path / "s.csv", rows)
    # the second POST came before the first switch applied, at a later time: both switches apply
    assert rec.load_schedule(tmp_path / "s.csv") == [(posted + 20 * 10**9, True), (posted + 40 * 10**9, False),
                                                      (1_765_000_185_000_000_000, True)]
    # a POST before a pending switch's time drops it
    rows = [(posted + 40 * 10**9, True, posted), (posted + 20 * 10**9, False, posted + 10 * 10**9)]
    syn.write_schedule(tmp_path / "s.csv", rows)
    assert rec.load_schedule(tmp_path / "s.csv") == [(posted + 20 * 10**9, False)]


def test_a_switch_reposted_with_the_same_time_leaves_nothing_unresolved(tmp_path):
    """pathfinder_mask_schedule.sh retries a failed read-back with the same valid time while it is ahead."""
    posted = 1_765_000_123_400_000_000
    at = posted + 20 * 10**9
    syn.write_schedule(tmp_path / "s.csv", [(at, True, posted), (at, True, posted + 6 * 10**9)])
    reposts = []
    assert rec.load_schedule(tmp_path / "s.csv", reposts) == [(at, True)] and reposts == []
    syn.write_schedule(tmp_path / "s.csv", [(at, True, posted), (at + 10**9, True, posted + 6 * 10**9)])
    assert rec.load_schedule(tmp_path / "s.csv", reposts) == [(at + 10**9, True)] and reposts == [(at, at + 10**9)]


def test_an_unconfirmed_switch_leaves_the_bins_to_the_confirmed_one_unresolved(tmp_path):
    """The off switch not read back on every node in time, then posted with a new time and confirmed: between the
    two times a node may be off or still on. The bins there are unresolved, as for a re-posted switch."""
    start = SEQ0 + N_PF * 10 * np.arange(8)
    t = lambda b: syn.seq_time(start[b], PF)
    sched = tmp_path / "s.csv"
    rows = [(t(b), b % 2) for b in range(8)]
    half = (t(1) - t(0)) // 2
    assert p1b_run(tmp_path) == 0
    syn.write_schedule(sched, [r + ("", "confirmed") for r in rows[:4]]
                       + [(t(4) - half, False, "", "unconfirmed"), (t(4) + half, False, "", "confirmed")]
                       + [r + ("", "") for r in rows[5:]])
    reposts = []
    assert [e for _, e in rec.load_schedule(sched, reposts)] == [False, True] * 4
    assert reposts == [(t(4) - half, t(4) + half)]
    r = gate_check.run(PF, PF_BUNDLE, [str(tmp_path / "stat.npz")], [str(tmp_path / "n2.h5")],
                       schedule_path=str(sched))
    assert all(x["unresolved"] == 2 for x in r["pilots"].values()), r["pilots"]
    assert all(r["checks"].values()), r["checks"]


def test_schedule_status_rows(tmp_path):
    posted = 1_765_000_123_400_000_000
    s = lambda k: posted + k * 10**9
    sched = tmp_path / "s.csv"

    def read(rows):
        syn.write_schedule(sched, rows)
        reposts = []
        switches = rec.load_schedule(sched, reposts)
        label = rec.Schedule(switches, 0, 1, reposts)
        return switches, reposts, lambda k: label.times(s(k), s(k) + 1)

    # (a) unconfirmed, then confirmed with a new time: unresolved between them, the confirmed state after
    switches, reposts, at = read([(s(20), False, s(0), "confirmed"), (s(60), True, s(40), "unconfirmed"),
                                  (s(80), True, s(61), "confirmed"), (s(200), False, s(180), "confirmed")])
    assert switches == [(s(20), False), (s(80), True), (s(200), False)] and reposts == [(s(60), s(80))]
    assert [at(k) for k in (59, 60, 70, 80, 81, 199, 200)] == \
        ["off", "unresolved", "unresolved", "unresolved", "on", "on", "off"]
    # two unconfirmed times before the confirmed one: one interval from the first
    switches, reposts, at = read([(s(20), False, s(0), "confirmed"), (s(60), True, s(40), "unconfirmed"),
                                  (s(80), True, s(61), "unconfirmed"), (s(100), True, s(81), "confirmed")])
    assert switches == [(s(20), False), (s(100), True)] and reposts == [(s(60), s(100))]
    # (b) an unconfirmed last row: unresolved from its time to the end of the data
    switches, reposts, at = read([(s(20), False, s(0), "confirmed"), (s(60), True, s(40), "confirmed"),
                                  (s(260), False, s(240), "unconfirmed")])
    assert switches == [(s(20), False), (s(60), True)] and reposts == [(s(260), None)]
    assert [at(k) for k in (259, 260, 10**6)] == ["on", "unresolved", "unresolved"]
    # a first switch that is unconfirmed: unscheduled before it, as before any first row
    switches, reposts, at = read([(s(20), False, s(0), "unconfirmed"), (s(40), False, s(21), "confirmed")])
    assert switches == [(s(40), False)] and reposts == [(s(20), s(40))]
    assert [at(k) for k in (19, 30, 41)] == ["unscheduled", "unresolved", "off"]
    # (c) a file without the status column reads as every row confirmed
    rows = [(s(20), False, s(0)), (s(60), True, s(40)), (s(60), True, s(41)), (s(0), False, s(100))]
    plain = read(rows)[:2]
    assert sched.read_text().splitlines()[0] == "valid_at_time_ns,enabled,posted_time_ns"
    assert plain == ([(s(20), False), (s(60), True), (1_765_000_225_000_000_000, False)], [])
    assert read([r + ("confirmed",) for r in rows])[:2] == plain == read([r + ("",) for r in rows])[:2]
    with pytest.raises(ValueError, match="status must be"):
        read([(s(20), False, s(0), "maybe")])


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
    syn.write_schedule(sched, [(syn.seq_time(s, PF), b % 2) for b, s in enumerate(start)])
    args = ["--bundle", str(tmp_path / "b.json"), "--stat", str(tmp_path / "stat.npz"), "--n2", str(tmp_path / "n2.h5"),
            "--schedule", str(sched)]
    assert p1b_run(tmp_path) == 0 and gate_check.main(args) == 0
    syn.write_schedule(sched, [(syn.seq_time(start[0], PF), False)])  # the mask never on
    assert gate_check.main(args) == 1


def posted_to_some_nodes(own_state=(0.0, 1.0)):
    """A schedule off then on, posted to the node of bin 2531; bin 768, on a node that never got it, records the
    mask on throughout. One N2 sample in each period."""
    t0 = syn.FRAME0_NS + 10**12
    sched = rec.Schedule([(t0, False), (t0 + 100 * 10**9, True)], syn.FRAME0_NS, syn.SEQ_NS)
    start = np.array([(t0 + s * 10**9 - syn.FRAME0_NS) // syn.SEQ_NS for s in (10, 150)], np.int64)
    one = lambda enabled: dict(start=start, length=np.full(2, 10 * N_PF), enabled=np.array(enabled, np.float64),
                               dtv=np.zeros(2, np.int64))
    return sched, {2531: one(own_state), 768: one((1.0, 1.0))}


def test_schedule_is_compared_only_on_the_bins_it_was_posted_to(tmp_path):
    """Pathfinder, 14 Dec 2026: the switches went to three of eight nodes, and the receiver's N2 files hold all
    eight nodes' bins."""
    name = "frac_dtv_mask_enabled agrees with the schedule"
    sched, n2 = posted_to_some_nodes()
    every = rec.label_states(n2, sched, N_PF)
    assert every["disagreements"] == 1 and every["first_disagreements"][0]["freq"] == 768
    sched, n2 = posted_to_some_nodes()
    own = rec.label_states(n2, sched, N_PF, {2531})
    assert own["disagreements"] == 0 and list(n2[768]["schedule"]) == ["unscheduled"] * 2
    assert list(n2[768]["state"]) == ["on", "on"] and list(n2[2531]["state"]) == ["off", "on"]
    report, checks = rec.schedule_checks(n2, sched, disagreements=own["disagreements"])
    assert checks[name] and report["schedule_samples_compared"] == 2
    sched, n2 = posted_to_some_nodes(own_state=(1.0, 1.0))  # a bin the schedule was posted to still has to follow it
    wrong = rec.label_states(n2, sched, N_PF, {2531})
    assert wrong["disagreements"] == 1 and not rec.schedule_checks(n2, sched, disagreements=1)[1][name]
    bins = tmp_path / "bins.json"
    bins.write_text("[2531, 2532]")
    assert rec.read_schedule_bins(bins, n2) == {2531, 2532} and rec.read_schedule_bins(None, n2) is None
    for text in ("[5, 6]", "[]", '["2531"]', '{"2531": 1}'):  # no bin of the files, or not a list of freq IDs
        bins.write_text(text)
        with pytest.raises(ValueError):
            rec.read_schedule_bins(bins, n2)


def test_gate_check_takes_the_bins_the_schedule_was_posted_to(tmp_path):
    sched, bins = tmp_path / "s.csv", tmp_path / "bins.json"
    start = SEQ0 + N_PF * 10 * np.arange(8)
    syn.write_schedule(sched, [(syn.seq_time(s, PF), b % 2) for b, s in enumerate(start)])
    args = ["--bundle", str(tmp_path / "b.json"), "--stat", str(tmp_path / "stat.npz"), "--n2", str(tmp_path / "n2.h5")]
    assert p1b_run(tmp_path) == 0
    bins.write_text("[2531, 2869]")
    out = tmp_path / "r.json"
    assert gate_check.main(args + ["--schedule", str(sched), "--schedule-bins", str(bins), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["schedule"]["scheduled_bins"] == 2
    with pytest.raises(ValueError, match="needs --schedule"):
        gate_check.main(args + ["--schedule-bins", str(bins)])
    bins.write_text("[5]")
    with pytest.raises(ValueError, match="none of its 1 freq IDs"):
        gate_check.main(args + ["--schedule", str(sched), "--schedule-bins", str(bins)])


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
