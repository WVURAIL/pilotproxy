"""The reader of the CHIME upgrade's rawFileWrite dtv_mask and dtv_stat files, on synthetic files."""
import numpy as np
import pytest

from chime_raw import META_SIZE, write_raw
from pilot_proxy.chime import raw_files
from pilot_proxy.fine_decision import MISSING_ROW

FREQS = list(range(836, 852))


def _stat(frames, fill):
    rows = np.zeros((frames, 16, 2), np.uint64)
    rows[:] = [0, MISSING_ROW]
    rows[:, 8] = [[fill + i, 1000] for i in range(frames)]
    return rows


def test_the_frame_record_is_the_kotekan_layout():
    assert raw_files.frame_dtype("stat").itemsize == 4 + META_SIZE + 16 * 16
    assert raw_files.frame_dtype("mask").itemsize == 4 + META_SIZE + 16


def test_read_a_stat_and_a_mask_file(tmp_path):
    seqs = [16384 * i for i in range(5)]
    stat = write_raw(tmp_path / "cn01_dtv_stat_n1_0000003.raw", "stat", seqs, FREQS, _stat(5, 100),
                     times=[(1_800_000_000 + i, 500) for i in range(5)], truncate=1000)
    frames = raw_files.read_file(stat)
    # the frame still being written is left out
    assert frames["fpga_seq_num"].tolist() == seqs
    assert frames["time_ns"].tolist() == [(1_800_000_000 + i) * 10**9 + 500_000 for i in range(5)]
    assert frames["coarse_freq"][0].tolist() == FREQS
    assert frames["data"].shape == (5, 16, 2) and frames["data"][2, 8].tolist() == [102, 1000]
    mask_rows = np.zeros((5, 16), np.int8)
    mask_rows[1, 8] = 1
    mask = write_raw(tmp_path / "cn01_dtv_mask_n1_0000003.raw", "mask", seqs, FREQS, mask_rows)
    assert raw_files.read_file(mask)["data"][:, 8].tolist() == [0, 1, 0, 0, 0]


def test_refuses_another_layout(tmp_path):
    path = write_raw(tmp_path / "cn01_dtv_stat_n0_0000000.raw", "stat", [0], FREQS, _stat(1, 1))
    with pytest.raises(ValueError, match="array name"):
        raw_files.read_file(path, "mask", num_freq=16 * 16)            # same payload size, other product
    raw = bytearray(path.read_bytes())
    raw[0:4] = (148880).to_bytes(4, "little")
    path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="metadata size"):
        raw_files.read_file(path)
    with pytest.raises(ValueError, match="file name"):
        raw_files.read_file(tmp_path / "other.raw")


def test_read_channel_orders_files_and_drops_copies(tmp_path):
    a = tmp_path / "node_a"
    a.mkdir()
    write_raw(a / "cn01_dtv_stat_n0_0000001.raw", "stat", [16384 * i for i in range(2, 4)], FREQS, _stat(2, 200))
    write_raw(a / "cn01_dtv_stat_n0_0000000.raw", "stat", [16384 * i for i in range(2)], FREQS, _stat(2, 100))
    # a copy of the first file elsewhere is read once
    write_raw(tmp_path / "cn01_dtv_stat_n0_0000000.raw", "stat", [16384 * i for i in range(2)], FREQS, _stat(2, 100))
    seq, times, rows = raw_files.read_channel(tmp_path, "stat", 844)
    assert seq.tolist() == [0, 16384, 32768, 49152]
    assert rows[:, 0].tolist() == [100, 101, 200, 201]
    assert raw_files.read_channel(tmp_path, "stat", 999)[0].size == 0
    # a different frame with a sequence number already read is refused
    write_raw(tmp_path / "cn02_dtv_stat_n0_0000000.raw", "stat", [0], FREQS, _stat(1, 999))
    with pytest.raises(ValueError, match="differ"):
        raw_files.read_channel(tmp_path, "stat", 844)


def test_pilot_freq_ids_of_the_test_plan():
    # test plan Section 4, from the CHIME bundles' pilot_profiles.json
    assert [raw_files.pilot_freq_id(c) for c in (14, 21, 23, 25, 29, 37)] == [844, 736, 706, 675, 614, 491]
