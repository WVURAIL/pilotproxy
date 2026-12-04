# PilotProxy method specification

This specification fixes the detector geometry and the statistic used by the
CHIME real-data workflow. We state the operations in the order they are
applied so that a result can be reproduced from the recorded statistic and
weight norms.

Each frame is decided by an exact integer fine-bin comparison
(`fine_decision.py`). It has three versions, and "Decision status" below gives
where each one runs. Under v3 the detector writes the statistic, and the
consumer decides. The weight norms set a noise-only level by the ratio of
expected powers, which differs from the exact expectation of a noisy ratio.

## Detector geometry

The baseline detector uses:

```text
detector_window_samples = 128
num_weight_terms = 3
skipped_guard_bins = 1
reference_offset_bins = 2
sample_bits_per_component = 4
power_accumulator = uint64
```

The two offset parameters obey
`reference_offset_bins = skipped_guard_bins + 1`. The target term is centered
on the nominal ATSC pilot. The lower and upper reference terms sample the
local non-DTV power on either side of that target.

## Target and reference powers

First, the exact integer matched-filter row projections `z[n, m]` are formed
for each weight term `n` (target, lower reference, and upper reference) and
detector row `m`. Then the exact fine power spectrum `S[n, f]` of each term is
formed. It is the frozen fixed-point 256-point transform (`fxfft256_v1`) of the
128 projections of each stream, squared and summed over streams (see
"Time-coherent fine reduction" below). Every decision is formed from these
exact `uint64` fine powers. Kernel core 5.0.0 removed the frame powers
`P_n = sum_f S[n, f]` and the coarse ratio `2 P_target / (P_ref_lower +
P_ref_upper)` formed from them, since no decision used them.

## Noise-only level of the weights

Under the null hypothesis (`H0`), the local spectrum contains no pilot excess
and is treated as flat across the three detector terms. Because the steering
vectors are quantized to int4, their squared norms are not exactly equal.
Therefore, in each fine bin,

```text
E[S_term] = sigma^2 * ||w_term||^2
2 E[S_target] / E[S_ref_lower + S_ref_upper] = mu_0 = 2 * target_norm_sq / reference_norm_sum_sq
```

Here, `target_norm_sq = ||w_target||^2` and
`reference_norm_sum_sq = ||w_ref_lower||^2 + ||w_ref_upper||^2`. These are exact
integer norms computed from the packed weights, and the runtime bundle records
them with `null_power_ratio = mu_0` for each channel. By independent
recomputation from the shipped manifest for ATSC channels 14 to 36, we find
that `mu_0` ranges from 0.9853298815 to 1.0111111111. A fixed word is set
relative to the channel's own `mu_0` (`fixed_word.py`).

## Time-coherent fine reduction

The front end, present since kernel core 2.0.0, is an exact int32 complex row
sum. For each weight term `n` and detector row `m`, stage 1 returns

```text
z[n, m] = sum_k w_term[n, k] * x[m, k]        (exact integer complex)
```

In stage 2, the rows of each term are reshaped to
`[num_streams, windows_per_stream]`, the frozen fixed-point transform
`fxfft256_v1` is applied along the window axis with `pad = 2` zero padding, and
the result is summed incoherently over streams:

```text
S[n, b] = sum_streams |fxfft256(z[n, stream, :])[b]|^2      (exact uint64)
F2[b]   = 2 * S_target[b] / (S_ref_lower[b] + S_ref_upper[b])
```

The reduction is coherent in time over one frame and incoherent over streams
and frames. The fine powers of the fused entry points and of the staged
`PilotProxy_Compute_FinePowers_U64` must equal `fxfft.fine_power_fx(z)`
exactly, and this equality is the gate (`tests/kernel`).

The float prototype `fine_reduction.fine_reduce` uses `numpy.fft` or
`cupy.fft` instead of the fixed-point transform. Its float Parseval identity
`sum_b S[n, b] = pad * windows * sum_m |z[n, m]|^2` is a property of that
float prototype only, gated at ULP tolerance in its own tests.

### Decision status

The decision paths in the repository have different operational status:

- The floating-point fine reduction is a measurement and makes no decision.
  The archive products of earlier releases and their post-processing are no
  longer read here.
- Kernel core 5.0.0 implements three exact integer fine decisions, each with
  bit-equality tests against its Python reference in `fine_decision.py`. Fine
  decisions v1 and v2 test the designated bins
  `anchor_bin +/- designated_half_width` against a ranked reference over the
  bundle's bulk bins, and the kernel writes the mask bit. Fine decision v3 has
  no anchor or search width. The kernel writes the pair `[n_peak, d_rho]`: the
  largest target power over all 256 fine bins and the median reference power
  over the 128 even bins. The consumer keeps a frame when
  `n_peak * 2^16 <= word * d_rho`, with the Q16 keep word of the channel. A
  frame with `d_rho = 0` has no decision, and `DtvRfiMask` rejects it.
- On 2026-11-22, every bundle installed in Kotekan, on `develop` and on
  `chord`, is fine decision v1 with a designated half-width of 32. Kotekan
  `develop` runs v1, v2 and, since kotekan#1924, v3 bundles.
  `bind-fixed-words` writes v3 only.
- Under v3, each bound channel carries a fixed word `cfar_multiplier_q16`.
  It is computed from the checked power limit of the forecast, the coupling,
  the pilot passband factor, the null level of the weights and the detector
  geometry (`fixed_word.py`, [FIXED_WORD.md](FIXED_WORD.md)). No word is set
  from measured data. Setting a word from data is future work.
  Kotekan's `DtvRfiMask` applies `power_limit_multiplier_q16` where an older
  bundle carries one (`fine_decision.v3_word`), and `cfar_multiplier_q16`
  otherwise.
- An exported bundle marks its profiles `pending_campaign`, and a pending
  profile never reaches a mask. `bind-fixed-words` marks the bound channels
  `calibrated` and the control `control`. `calibrated` is the historical name
  of the status of a bound word; no word is calibrated on data. Kotekan turns
  the mask on only when every `calibrated` channel of the bundle carries a
  `mask_qualification` record. `bind-fixed-words` writes it with the SHA-256
  of the word table and the name of the reviewer.

Thus, a decision path can be implemented and validated and still be inactive.
A kernel entry point becomes an active observing policy only when its
channels are bound and the receiver integration selects it.

## Dynamic range and frequency capture

The mask remains useful after the target-to-reference response has reached its
ceiling. We independently recomputed the following bounds from
the shipped packed weights and a pure-tone response.

Pilot power that enters a reference term through the quantized int4 weights,
known as weight crosstalk, limits the target-to-reference response ratio to
between `+39.055` and `+62.136` dB over ATSC channels 14 to 36. The crosstalk of
an individual reference term is between `-68.244` and `-36.730` dB relative to
the target term and depends on the channel.

A transmitter offset `df` from the nominal pilot places power in the
references at exactly `+/-2` fine bins. At `|df| = 300 Hz`, this effect limits
the target-to-reference response ratio to about `+25` to `+28` dB for the
shipped weights. The exact value depends on the channel and the sign of the
offset and is independent of additional pilot power.

Both ceilings are far above `mu_0`, so they do not change the decision for a
strong pilot.

For a rectangular `K`-sample window, the target-term capture factor is
`sinc^2(df / 3051.7578125 Hz)`, where
`sinc(x) = sin(pi*x)/(pi*x)`. By independent evaluation, we find losses of
`0.1385` dB at `|df| = 300 Hz` and `0.3870` dB at `|df| = 500 Hz`. The factor
must be applied at each measured offset. The size of this correction relative to the
uncertainty budget of the word is not assumed here.

## Reference-placement resolver

The resolver starts with `reference_offset_bins = 2` and changes placement
only when the receiver geometry requires it:

- A valid requested reference stays at its requested offset.
- A reference requested past the baseband-frame origin (nu = 0) wraps modulo 1
  in the periodic coarse-channel FFT coordinate and is recorded as
  `edge_wrapped`. Under a center-at-DC profile, nu = 0 is the coarse-channel
  center (DC) and not the channel edge, and the `frame_origin_description` of
  the manifest states which convention applies.
- A reference that would land on the forbidden coarse-channel DC tone moves
  away from that tone.
- A target and DC collision fails, because the target signal cannot be moved.

A reference requested more than fs/2 from the channel center is not moved. It
aliases to the opposite channel edge and is reported in the
`*_crosses_channel_edge` fields of the manifest, because it samples the
channelizer roll-off.

The manifest records the selected placement. In the shipped bank for ATSC
channels 14 to 36, built for the verified DC-centered frame convention, DTV 14
is the only adaptive case. Its pilot is one fine bin above the coarse-channel
center, so its lower reference lands one bin below DC, with the forbidden DC
tone in the skipped guard between them. No shipped channel collides with, or
shifts around, the forbidden DC tone. The upper reference of DTV 21 crosses the
physical coarse-channel half-width and is reported as crossing.

## Supported `K` family

`K = 64` and `K = 128` are both implemented, compiled, and regression-tested.
The CHIME profile and bank select `K = 128`, and the full and Pathfinder CHORD
profiles and bank select `K = 64`. Both geometries use 128 windows per stream
and therefore the same frozen 256-bin padded fine transform.

`K = 256` is not a supported detector configuration. It would require a new
fixed-point bound, compiled kernel geometry, weight bank, receiver contract,
and validation campaign.
