"""The reader of the CHIME upgrade's dtv_mask and dtv_stat files, on synthetic raw files and Kotekan's HDF5 files."""
import gzip
from pathlib import Path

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


# Written by Kotekan's hdf5FileWrite as config/chime/dtv.j2 renders it (WVURAIL/kotekan dtv-chime-writer), with
# frames_per_file 4, from six K128 detector blocks of random voltages under chime-fixed-word-5a180a8b.
KOTEKAN_HDF5 = Path(__file__).parents[1] / "data" / "chime_dtv_hdf5"
HDF5_SEQS = [16384 * i for i in range(17, 23)]


def _unpack(tmp_path):
    acq = tmp_path / "acq_20261209_045738_317797083"
    acq.mkdir()
    for packed in sorted(KOTEKAN_HDF5.glob("*.h5.gz")):
        (acq / packed.name[:-3]).write_bytes(gzip.decompress(packed.read_bytes()))
    return acq


def test_read_kotekan_hdf5_files(tmp_path):
    acq = _unpack(tmp_path)
    stat = raw_files.read_file(acq / "02ad721027b3_dtv_stat_n0.00000000.h5")
    assert stat["fpga_seq_num"].tolist() == HDF5_SEQS[:4]
    assert (stat["time_ns"] > 1_700_000_000 * 10**9).all()
    assert stat["coarse_freq"].shape == (4, 16) and stat["coarse_freq"][0, :6].tolist() == [844, 736, 706, 675, 614,
                                                                                             491]
    assert stat["data"].shape == (4, 16, 2) and stat["data"].dtype == np.uint64
    assert stat["data"][0, 0].tolist() == [529541742, 107735768]
    mask = raw_files.read_file(acq / "02ad721027b3_dtv_mask_n0.00000004.h5")
    assert mask["fpga_seq_num"].tolist() == HDF5_SEQS[4:]
    assert mask["data"].shape == (2, 16) and not mask["data"].any()
    with pytest.raises(ValueError, match="no dtv_mask dataset"):
        raw_files.read_file(acq / "02ad721027b3_dtv_stat_n0.00000000.h5", "mask")


def test_read_channel_over_kotekan_hdf5_and_raw_files(tmp_path):
    acq = _unpack(tmp_path)
    assert [Path(p).name for p in raw_files.product_files(tmp_path, "stat")] == [
        "02ad721027b3_dtv_stat_n0.00000000.h5", "02ad721027b3_dtv_stat_n0.00000004.h5"]
    seq, times, rows = raw_files.read_channel(tmp_path, "stat", 844)
    assert seq.tolist() == HDF5_SEQS and (times > 0).all()
    assert rows[[0, 4]].tolist() == [[529541742, 107735768], [486637886, 114168779]]
    # an earlier run's raw file of the same writer is read beside them
    write_raw(tmp_path / "cn01_dtv_stat_n0_0000000.raw", "stat", [0, 16384], FREQS, _stat(2, 100))
    assert raw_files.read_channel(tmp_path, "stat", 844)[0].tolist() == [0, 16384, *HDF5_SEQS]
    assert acq.is_dir()


def test_read_channel_refuses_one_frame_at_two_times(tmp_path):
    # the same statistics at one fpga_seq_num a day apart: a counter reset, not a copy of a file
    write_raw(tmp_path / "cn01_dtv_stat_n0_0000000.raw", "stat", [0], FREQS, _stat(1, 100), times=[(1_800_000_000, 0)])
    write_raw(tmp_path / "cn02_dtv_stat_n0_0000000.raw", "stat", [0], FREQS, _stat(1, 100), times=[(1_800_086_400, 0)])
    with pytest.raises(ValueError, match="two times"):
        raw_files.read_channel(tmp_path, "stat", 844)


def test_read_channel_refuses_a_frequency_in_two_columns(tmp_path):
    freqs = [844, *FREQS[:8], 844, *FREQS[9:15]]  # 844 at columns 0 and 9; the reader took the first
    write_raw(tmp_path / "cn01_dtv_stat_n0_0000000.raw", "stat", [0], freqs, _stat(1, 100))
    with pytest.raises(ValueError, match="more than one column"):
        raw_files.read_channel(tmp_path, "stat", 844)


def test_hdf5_frames_are_read_once_every_field_holds_them(tmp_path):
    import h5py

    acq = _unpack(tmp_path)
    path = acq / "02ad721027b3_dtv_stat_n0.00000000.h5"
    with h5py.File(path, "r+") as handle:  # a writer that has extended some fields, not yet the others
        for field in ("COARSE_FREQ", "FIRST_PACKET_RECV_TIME/TV_SEC"):
            dataset = handle["frame_metadata"][field]
            dataset.resize(3, axis=0)
    stat = raw_files.read_file(path)
    assert {len(v) for v in stat.values()} == {3}
    assert stat["fpga_seq_num"].tolist() == HDF5_SEQS[:3]
