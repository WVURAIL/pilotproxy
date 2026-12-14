"""CHIME baseband captures, raw and archived, cut into detector frames."""
import h5py
import numpy as np
import pytest

from pilot_proxy.chime import baseband

E = 8           # inputs, small for the test


def _slot(event, freq, seq, valid, data, slot_samples, window=(100, 140)):
    meta = np.zeros(1, baseband.METADATA)
    meta["event_id"] = event
    meta["freq_id"], meta["frame_fpga_seq"], meta["valid_to"], meta["num_elements"] = freq, seq, valid, E
    meta["event_start_seq"], meta["event_end_seq"], meta["time0_fpga"] = window[0], window[1], window[0]
    block = np.zeros((slot_samples, E), np.uint8)
    block[:valid] = data[:valid]
    return meta.tobytes() + block.tobytes()


def test_metadata_is_96_bytes():
    assert baseband.METADATA.itemsize == 96


def test_raw_file_with_a_gap_and_a_short_slot(tmp_path):
    slot = 4
    values = (np.arange(40 * E) % 251).astype(np.uint8).reshape(40, E)
    path = tmp_path / "baseband_7_614.data"
    with open(path, "wb") as out:
        # slots from fpga_seq_num 100, the third missing, the last one only 2 samples
        for k, valid in ((0, 4), (1, 4), (3, 4), (4, 2)):
            out.write(_slot(7, 614, 100 + slot * k, valid, values[slot * k:], slot))
    capture = baseband.read_raw(path, num_elements=E, slot_samples=slot)
    assert (capture["freq_id"], capture["event_id"], capture["start_seq"]) == (614, 7, 100)
    assert capture["present"].tolist() == [True] * 8 + [False] * 4 + [True] * 6
    frames, complete = baseband.cut_frames(capture, [100, 104, 108, 112, 116, 99], frame_samples=4)
    assert complete.tolist() == [True, True, False, True, False, False]
    assert np.array_equal(frames[1], values[4:8]) and not frames[2].any()
    frames, complete = baseband.cut_frames(capture, [116], frame_samples=2)
    assert complete.tolist() == [True] and np.array_equal(frames[0], values[16:18])


def test_raw_file_refuses_mixed_slots(tmp_path):
    path = tmp_path / "baseband_7_614.data"
    data = np.zeros((4, E), np.uint8)
    path.write_bytes(_slot(7, 614, 0, 4, data, 4) + _slot(7, 615, 4, 4, data, 4))
    with pytest.raises(ValueError, match="freq_id"):
        baseband.read_raw(path, num_elements=E, slot_samples=4)


def test_raw_file_of_two_dumps_is_refused(tmp_path):
    # BasebandFileRaw appends: an event_id sent twice gives one file holding both dumps, an hour apart here
    path = tmp_path / "baseband_7_614.data"
    data = np.zeros((4, E), np.uint8)
    later = 100 + 1_406_250_000
    path.write_bytes(_slot(7, 614, 100, 4, data, 4) + _slot(7, 614, 104, 4, data, 4)
                     + _slot(7, 614, later, 4, data, 4, window=(later, later + 40)))
    with pytest.raises(ValueError, match="more than one dump"):
        baseband.read_raw(path, num_elements=E, slot_samples=4)


def test_raw_file_with_a_slot_outside_the_event_window_is_refused(tmp_path):
    # one wrong frame_fpga_seq would otherwise size the read by the distance to it
    path = tmp_path / "baseband_7_614.data"
    data = np.zeros((4, E), np.uint8)
    path.write_bytes(_slot(7, 614, 100, 4, data, 4) + _slot(7, 614, 100 + 1_406_250_000, 4, data, 4))
    with pytest.raises(ValueError, match="more than the event window of 40"):
        baseband.read_raw(path, num_elements=E, slot_samples=4)


def test_archive(tmp_path):
    path = tmp_path / "baseband_7_614.h5"
    values = (np.arange(32 * E) % 256).astype(np.uint8).reshape(32, E)
    with h5py.File(path, "w") as handle:
        handle["baseband"] = values
        handle.attrs.update(event_id=7, freq_id=614, time0_fpga_count=np.uint64(5000), delta_time=2.56e-6)
    capture = baseband.read_archive(path, num_elements=E)
    frames, complete = baseband.cut_frames(capture, [5000, 5016, 5020], frame_samples=16)
    assert complete.tolist() == [True, True, False]
    assert np.array_equal(frames[1], values[16:32])


def test_archive_of_another_input_count_is_refused(tmp_path):
    path = tmp_path / "baseband_7_614.h5"
    with h5py.File(path, "w") as handle:
        handle["baseband"] = np.zeros((32, 256), np.uint8)
        handle.attrs.update(event_id=7, freq_id=614, time0_fpga_count=np.uint64(5000))
    with pytest.raises(ValueError, match=r"\(32, 256\), not uint8 \[time, 2048 inputs\]"):
        baseband.read_archive(path)


def test_raw_file_with_slots_outside_its_declared_window_is_refused(tmp_path):
    # the slots span 4 samples, within the 40 of the window, but at 200 where the window is 100 to 140
    path = tmp_path / "baseband_7_614.data"
    path.write_bytes(_slot(7, 614, 200, 4, np.zeros((4, E), np.uint8), 4))
    with pytest.raises(ValueError, match="outside the event window 100 to 140"):
        baseband.read_raw(path, num_elements=E, slot_samples=4)
