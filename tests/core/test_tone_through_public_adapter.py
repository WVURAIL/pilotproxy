# coding=utf-8
"""A pilot tone through the public adapter instructions, for every receiver profile and both weight banks.

The tone is synthesized from first principles: the ATSC pilot RF of the channel, the coarse channel the bundle row
binds (whose centre is checked against the receiver's channel map where one is declared), the receiver's Nyquist
zone (zone 2 mirrors each coarse channel, so the pilot sits at centre - pilot in the samples) and its baseband frame
(the normalized frequency of the coarse-channel centre in the samples). The adapter
does only what the exported bundle states (input_preprocessing.time_reverse_detector_windows_before_kernel) and
reads the row's own bank bytes. The exact fine powers then must put the tone in the target term, flag the frame at
the channel's noise-only word, and lose the target when the tone is mirrored. A bank whose orientation does not
match its adapter instruction (the raw bank with post-bank metadata, or a selection flag used for reversal) loses
tens of dB here.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pilot_proxy.atsc_channels import physical_channel_to_pilot_hz
from pilot_proxy.detector_contract import VALID_WEIGHT_COORDINATE_SYSTEMS
from pilot_proxy.detector_reference import quantize_complex_numpy, unpack_packed_complex
from pilot_proxy.fine_decision import fine_keep_v3, fine_stat_v3
from pilot_proxy.fxfft import fine_power_fx
from pilot_proxy.runtime_bundle import export_runtime_weight_bundle

ROOT = Path(__file__).resolve().parents[2]
# the telescope receivers; reference_800mhz_pfb is the synthetic testbench channelizer, checked by its own tests
PROFILES = [ROOT / "configs" / "receiver_profiles" / f"{name}.json"
            for name in ("chime_dtv_fengine", "chord_dtv_fengine", "chord_pathfinder_dtv_fengine")]
CORE = ROOT / "configs" / "detector_core" / "pilotproxy_cuda_local_reference_power_ratio.json"
CHANNELS = [14, 21, 25, 29, 36]
WINDOWS = 128
# the receivers' channel maps: centre of receiver_channel_id i
CENTRES = {"chime_freq_id": lambda i: 800e6 - 390625.0 * i, "chord_freq_id": lambda i: 195312.5 * i}


@pytest.fixture(scope="module", params=[(p, c) for p in PROFILES for c in sorted(VALID_WEIGHT_COORDINATE_SYSTEMS)],
                ids=lambda pc: f"{pc[0].stem}-{pc[1]}")
def bundle(request, tmp_path_factory):
    profile, coordinates = request.param
    out = tmp_path_factory.mktemp("bundle")
    export_runtime_weight_bundle(receiver_profile_path=profile, detector_core_profile_path=CORE,
                                 physical_channels=CHANNELS, weight_coordinate_system=coordinates, output_dir=out)
    profiles = json.loads((out / "pilot_profiles.json").read_text())
    contract = json.loads((out / "detector_contract.json").read_text())
    receiver = json.loads(profile.read_text())
    zone = receiver["channelizer"]["frequency_axis"]["nyquist_zone"]
    return dict(rows={r["physical_channel"]: r for r in profiles["profiles"]}, weights=(out / "weights.bin").read_bytes(),
                k=int(contract["detector_window_samples"]),
                reverse=profiles["input_preprocessing"]["time_reverse_detector_windows_before_kernel"],
                namespace=profiles.get("receiver_channel_id_namespace"), zone=int(zone),
                centre_normalized=float(receiver["baseband_frame"]["channel_center_normalized"]))


def _fine(bundle, row, tone):
    """Exact fine powers of one stream of WINDOWS windows of the tone, through the adapter and the row's bank."""
    k = bundle["k"]
    packed = quantize_complex_numpy(tone.reshape(WINDOWS, k), 4, 1.0)
    if bundle["reverse"]:
        packed = packed[:, ::-1]
    x = unpack_packed_complex(packed, 4)
    start = row["weight_bank_offset_bytes"]
    w = unpack_packed_complex(np.frombuffer(bundle["weights"][start:start + row["weight_bank_nbytes"]],
                                            np.int8).reshape(3, k), 4)
    rows = np.empty((3, WINDOWS, 2), np.int64)
    for term in range(3):
        z = (x * np.conj(w[term])).sum(axis=1)
        rows[term, :, 0], rows[term, :, 1] = np.round(z.real), np.round(z.imag)
    return fine_power_fx(rows, num_streams=1)


@pytest.mark.parametrize("channel", CHANNELS)
def test_pilot_tone_through_the_public_adapter(bundle, channel):
    row = bundle["rows"][channel]
    centre = row["coarse_channel_center_hz"]
    if bundle["namespace"] in CENTRES:
        assert centre == pytest.approx(CENTRES[bundle["namespace"]](row["receiver_channel_id"]), abs=1e-3)
    rate = 195312.5 if bundle["k"] == 64 else 390625.0
    assert abs(physical_channel_to_pilot_hz(channel) - centre) <= rate / 2      # the row's coarse channel holds it
    offset = physical_channel_to_pilot_hz(channel) - centre
    sign = -1.0 if bundle["zone"] % 2 == 0 else 1.0
    n = np.arange(WINDOWS * bundle["k"])
    # the receiver's baseband frame puts the coarse-channel centre at this normalized frequency
    tone = 5.5 * np.exp(2j * np.pi * ((sign * offset / rate + bundle["centre_normalized"]) * n + 0.3))
    fine = _fine(bundle, row, tone)
    power = fine.astype(np.float64).sum(axis=1)
    assert power[0] > 100 * power[1] and power[0] > 100 * power[2]             # the target term holds the tone
    stat = fine_stat_v3(fine)
    null_word = (2 * row["target_norm_sq"] << 16) // row["reference_norm_sum_sq"]
    assert fine_keep_v3(stat.n_peak, stat.d_rho, null_word) in (0, None)        # flagged
    mirrored = _fine(bundle, row, np.conj(tone)).astype(np.float64).sum(axis=1)
    assert mirrored[0] * 100 < power[0]                                          # orientation: the mirror loses it
