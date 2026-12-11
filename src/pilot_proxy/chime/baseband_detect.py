"""The detector run offline on CHIME baseband captures, block by block, with the bundle's fixed words.

Nothing runs live on CHIME, so there is no recorded dtv_stat to compare with. Each whole detector block of a capture
goes through the stage's packing and the CPU reference of the statistic (pathfinder_baseband.block_stat, the path
that matched Kotekan's GPU detector bit for bit on the Pathfinder), and the pair [n_peak, d_rho] is decided at the
channel's word with DtvRfiMask's comparison (fine_keep_v3): kept when n_peak * 2**16 <= word * d_rho. A block with
d_rho = 0 has no decision. It is listed as no_decision and not counted as flagged; DtvRfiMask rejects it.

Facts of the CHIME detector, from WVURAIL/kotekan chime-upgrade-dtv-v3 (kotekan#2012) and chime/upgrade:

- A block is 16384 samples, 128 windows of 128 (config/chime/dtv.j2, detector_window_samples 128).
- The detector reads xposed_voltage, the output of cudaTranspose2048_chime, which only moves the bytes of
  host_voltage_buffer into [T, F, P, D] order with the scatter indices of input_reorder. basebandReadout copies the
  same host_voltage_buffer bytes, in F-engine input order. The statistic sums the power of every input, so the
  order of the inputs does not change it.
- Blocks start on multiples of 16384: iceBoardHandler starts every stream on a multiple of its alignment,
  3 * samples_per_data_set (chime_upgrade_2numa.j2), and the detector takes one block per 16384-sample frame.
- The detector zeroes the inputs bufferBadInputs flags. A capture has no record of them, so every input is summed
  unless a list of bad inputs is given. Without one, the capture's problems say that the live decisions can differ.
  The list is in the capture's input order, the order of the F-engine stream. Kotekan's bad_inputs list
  (chime_upgrade_2numa.j2) is in cylinder order and is not this list; the mapping between the two is not pinned
  here. The words assume 2048 summed inputs.
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from pilot_proxy.chime.baseband import FRAME_SAMPLES, SAMPLE_SECONDS, freq_mhz
from pilot_proxy.fine_decision import MULTIPLIER_ONE, fine_keep_v3, fine_keep_word_v3
from pilot_proxy.pathfinder_baseband import ZERO_SAMPLE, Channel, block_stat

ALL_INPUTS_SUMMED = ("every input is summed; the live detector zeroes the inputs bufferBadInputs flags, so its "
                     "decisions can differ")


def _utc(ctime: float) -> str | None:
    if not np.isfinite(ctime):
        return None
    return datetime.fromtimestamp(ctime, timezone.utc).isoformat(timespec="microseconds")


def good_inputs(bad_inputs, num_elements: int) -> np.ndarray | None:
    """Return the mask [E] with 0 at each bad input, or None (every input summed) when there is none."""
    bad = [int(i) for i in bad_inputs]
    if not bad:
        return None
    good = np.ones(num_elements, np.int8)
    for index in bad:
        if not 0 <= index < num_elements:
            raise ValueError(f"input {index} is outside [0, {num_elements})")
        good[index] = 0
    return good


def detect(capture: dict, channels: dict[int, Channel], bad_inputs=(), grid_phase: int = 0) -> tuple[dict, list]:
    """Return the capture's summary and one entry per detector block it touches.

    A block the capture holds only in part, or with a sample missing, is listed as partial and not evaluated.
    A whole block is kept, flagged, or has no decision (d_rho = 0). Blocks start at fpga_seq_num = grid_phase
    modulo 16384.
    """
    freq_id, samples, present, start = capture["freq_id"], capture["samples"], capture["present"], capture["start_seq"]
    stop = start + len(samples)
    channel = channels.get(freq_id)
    summary = dict(file=capture.get("path"), event_id=capture["event_id"], freq_id=freq_id,
                   freq_mhz=freq_mhz(freq_id), channel=channel.physical_channel if channel else None,
                   word_q16=channel.word_q16 if channel else None, start_seq=start, stop_seq=stop,
                   samples_present=int(present.sum()), inputs=int(samples.shape[1]),
                   time0_fpga=capture["time0_fpga"], time0_utc=_utc(capture["time0_ctime"]),
                   problems=list(capture.get("problems", [])))
    if channel is None:
        summary["problems"].append("not a bound channel of the bundle")
        return summary, []
    good = good_inputs(bad_inputs, samples.shape[1])
    if good is None:
        summary["problems"].append(ALL_INPUTS_SUMMED)
    blocks = []
    first = start - (start - grid_phase) % FRAME_SAMPLES
    for seq in range(first, stop, FRAME_SAMPLES):
        at = seq - start
        lo, hi = max(at, 0), min(at + FRAME_SAMPLES, len(samples))
        held = int(present[lo:hi].sum())
        entry = dict(event_id=capture["event_id"], freq_id=freq_id, channel=channel.physical_channel,
                     fpga_seq_num=seq,
                     utc=_utc(capture["time0_ctime"] + (seq - capture["time0_fpga"]) * SAMPLE_SECONDS),
                     samples_in_capture=held)
        if held < FRAME_SAMPLES:
            entry["status"] = "partial"
            blocks.append(entry)
            continue
        block = samples[at:at + FRAME_SAMPLES]
        n_peak, d_rho = block_stat(block, channel, good)
        keep = fine_keep_v3(n_peak, d_rho, channel.word_q16)
        entry.update(n_peak=n_peak, d_rho=d_rho, ratio_q16=None if d_rho == 0 else n_peak * MULTIPLIER_ONE / d_rho,
                     keep_word_q16=fine_keep_word_v3(n_peak, d_rho), word_q16=channel.word_q16, keep=keep,
                     status={1: "kept", 0: "flagged", None: "no_decision"}[keep],
                     zero_samples=int((block == ZERO_SAMPLE).all(axis=1).sum()),
                     good_inputs=int(block.shape[1] if good is None else np.count_nonzero(good)))
        blocks.append(entry)
    return summary, blocks


def summarize(blocks: list) -> dict:
    """Return the counts of the blocks by status, overall and by freq_id."""
    statuses = ("kept", "flagged", "no_decision", "partial")
    by_freq = {}
    for entry in blocks:
        row = by_freq.setdefault(entry["freq_id"], dict(channel=entry["channel"], **{s: 0 for s in statuses}))
        row[entry["status"]] += 1
    total = {s: sum(row[s] for row in by_freq.values()) for s in statuses}
    return dict(blocks_evaluated=total["kept"] + total["flagged"] + total["no_decision"], blocks_kept=total["kept"],
                blocks_flagged=total["flagged"], blocks_no_decision=total["no_decision"],
                partial_blocks_dropped=total["partial"], by_freq_id={str(k): v for k, v in sorted(by_freq.items())})
