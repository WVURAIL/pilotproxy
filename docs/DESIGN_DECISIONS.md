# Design decisions

The purpose of this file is to record the choices that affect the
interpretation of CHIME DTV products. Each choice is kept with its reason and
its limits, so that a reviewer finds the reasoning in one place.

## Every decision reads the fine powers only

Every fine decision is formed from the exact fine powers `S_r[f]`, and each
channel's word is set relative to its own noise-only level

```text
mu_0 = null_power_ratio = 2 * target_norm_sq / reference_norm_sum_sq
```

implied by the packed weights. Int4 quantization leaves the target and
reference norms unequal. By independent recomputation from the shipped
manifest for ATSC channels 14 to 36, we find that `mu_0` ranges from
0.9853298815 to 1.0111111111 instead of being exactly 1.

The kernel forms no frame powers and no coarse ratio. The validator accepts a
revision-2 detector contract, which carries the strings of a coarse ratio
rule. It checks that these strings are exactly the ones of revision 2.

## `K = 128` for CHIME and `K = 64` for CHORD

The compiled detector family and detector-core profile support `K = 64` and
`K = 128`. CHIME keeps `K = 128` because it matches the CHIME receiver profile,
the shipped CHIME manifest, and the regression data. The full and Pathfinder
CHORD profiles select `K = 64`, and their 8192-sample frames still produce the
frozen 128 windows per stream.

`K = 256` is neither implemented nor tested. It would require its own
fixed-point bound, weight bank, contract, and validation set.

`K = 512` is not a candidate.

## Guard and reference terms have distinct names

The public terms are:

```text
skipped_guard_bins
reference_offset_bins
```

They obey:

```text
reference_offset_bins = skipped_guard_bins + 1
```

A user-authored detector-core configuration specifies
`skipped_guard_bins`. Generated metadata may also record
`reference_offset_bins` so that the selected geometry can be audited.

## Reference placement is adaptive and recorded

The resolver keeps the requested reference offset when the receiver geometry
permits it. If a reference reaches a circular FFT edge, it wraps. If a
reference would collide with the forbidden coarse-channel DC tone, it moves
away. A target and DC collision is invalid, because moving the target would
change the signal being tested.

In the shipped bank for ATSC channels 14 to 36, DTV 14 is the only adaptive
case, and its lower reference wraps across the coarse-channel center (DC). No shipped
channel collides with, or shifts around, the forbidden DC tone.

Run products store the reference-placement summary. Validators and later
analyses should read the recorded placement instead of reconstructing it from
the nominal offset.

## The runtime bundle is the Kotekan interface

The runtime exporter writes:

```text
detector_contract.json
pilot_profiles.json
weights.bin
weights.manifest.json
sha256sums.txt
```

The deployment model is:

```text
same detector software on every node
same weight bundle on every node
first-frame integer CHIME channel ID selects active profile
non-pilot channel disables detector
pilot channel selects one weight-bank pointer
```

The `cudaPilotProxyDetector` stage of Kotekan (pull request 1677, in its
`develop` branch) consumes this bundle, and this repository holds no Kotekan
code. A valid bundle shows only that the bundle is well formed, and
commissioning follows [OPERATOR_HANDOFF.md](OPERATOR_HANDOFF.md).

## Fine decision v3: the kernel forms the statistic, the consumer decides

The fine front end replaces the logic after the dot product. Instead of
squaring the dot product of each window and summing incoherently over all rows,
the windows are integrated coherently by the padded window-axis FFT of each
feed, and only the feed sum remains incoherent. For W = 128 windows, this
recovers up to 10 log10(sqrt(W)) ~ 10.5 dB of deflection sensitivity over the
coarse reduction. The test over every fine bin then turns the refined spectrum
into a decision at the channel's word.

The fine path was chosen on the measured receiver operating characteristic
(ROC) curves. On the archive, the coarse null bulk and the weak-signal bulk
overlap almost completely, so each coarse operating point either discards about
half of the clean time or misses most weak-channel detections. The
null_power_ratio point holds Pd ~ 1.0 on every channel but discards 48.5% of the
verified-quiet time by construction, and the null-calibrated fixed-Pfa points
lose most of their detections on weak channels. In the table below, the null is
the ch35 off-state (n = 66), and the signal is the on-epochs from 2024 on of the
first three scanned channels.

| Pfa (null quantile) | theta (F/null_power_ratio) | ch36 Pd | ch35 Pd | ch34 Pd |
|---|---|---|---|---|
| 0.10 (P90) | 1.114 | 0.904 | 0.996 | 0.099 |
| 0.05 (P95) | 1.124 | 0.872 | 0.996 | 0.089 |
| 0.015 (null max) | 1.146 | 0.805 | 0.996 | 0.071 |

Here, the null is a transmitter-off epoch inferred from the archive (the ch35
off state), and it is not a verified signal-free population. A false-alarm
limit for deployment is not set from it.

The statistic is formed as one solid kernel. `PilotProxy_Compute_FineStatV3_U64`
takes the packed samples and the packed weights. One block is launched per
stream. The exact int32 row sums of the stream are computed in shared memory
and are never written to global memory. The frozen fxfft256 is then run in
place with cooperative butterflies, whose writes in each stage are disjoint so
that the bits do not depend on scheduling, and the exact fine powers of the
feed sum are accumulated. A last-block epilogue forms the statistic over the
finalized sums, with a completion counter per batch entry (threadfence, then
atomic). The row sums are exposed only through an optional debug tap.
`PilotProxy_Compute_FusedFine_U64` is the same launch without the statistic,
and `PilotProxy_Compute_FinePowers_U64` is the staged fine-power entry. The
epilogue is deterministic because it reads order-independent exact integer
sums. The governing rule is bit identity with the frozen reference and the
golden vectors.

With `num[b] = 2 S_t[b]` and `den[b] = S_l[b] + S_u[b]`, the statistic is the
pair

- `n_peak`, the largest `num[b]` over all 256 fine bins, and
- `d_rho`, the `den[b]` of zero-based rank 63 over the 128 even fine bins,
  zeros included.

Zero padding makes the odd bins interpolations of the even ones, so the even
bins are the independent samples, and their median is an order-statistic CFAR
reference in the standard sense. The median ignores lines, pilot leakage into
the references and stray bins while fewer than half of the bins carry them, so
no bin is excluded. There is no anchor or search width, so a line is found
wherever it falls in the channel, and the padded bins cut the worst scalloping
from 3.9 dB to 0.9 dB. A bundle block carries only its words.

The kernel writes the pair `[n_peak, d_rho]`. Each consumer applies its own Q16
word with `pilotproxy_v3_keep` in `cuda/pilotproxy_decision.h`: it keeps when
`n_peak * 2^16 <= word * d_rho`, formed exactly in 128 bits, and returns 1 to
keep and 0 to flag, as Kotekan's RFI mask does. A frame with `d_rho = 0` (lost
packets or every input flagged) has no decision. `fine_keep_v3` in
`src/pilotproxy/fine_decision.py` is the Python counterpart, checked against a
`fractions.Fraction` oracle (`tests/core/test_fine_decision_even_median.py`).
The GPU pair agrees with the Python reference at every keep boundary
(`tests/kernel/test_fine_stat_gpu.py`).

The statistic uses ranks and exact integers instead of a location and scale
estimate, for the same reason that the FFT is fixed-point. Float medians and
interpolated quantiles cannot be made bit-exact across numpy, nvcc, and
compiler versions. The rank statistic is exact and needs no contamination
fallback mode.

The threshold belongs to the consumer because the backends tolerate different
residuals. N2 needs the strict word that the BAO forecast sets, and the FRB and
baseband backends would lose good data at it. A bundle carries the word
`cfar_multiplier_q16`, and may also carry `power_limit_multiplier_q16`.
Kotekan's `DtvRfiMask` applies `power_limit_multiplier_q16` where a row carries
it, and `cfar_multiplier_q16` otherwise. A backend can set its own word from
its own residual analysis. A bundle row must carry `decision_version`
`fine_decision_v3`, and the bundle validator refuses any other version.

With core 4.2.0 on an RTX 5000 Ada laptop GPU at 2048 inputs (WSL2, no
correlator load), the entry took 0.40 ms for one channel, 5.99 ms for 16 in
sequence and 4.29 ms for 16 in one call, against the 41.94 ms frame
(`docs/evidence/v3_timing_laptop_2026-11-21`). One channel runs the batched
kernel at batch 1. Over four idle runs on the same GPU, a build with this path
took 0.41 ms for one channel, 6.11 ms for 16 in sequence and 4.58 ms for 16 in
one call. The current core is not yet timed on a deployment GPU.

## The word is fixed from the instrument and the forecast

Each CHIME channel's word is computed from the checked power limit of the BAO
forecast, the coupling, the pilot passband factor as the detector reads the pilot,
the null level of the weights and the detector geometry (`fixed_word.py`,
[FIXED_WORD.md](FIXED_WORD.md)). No fixed word is set from detector scores. Four inputs are read from recordings: the
phase call, the frequency of each pilot line, the noise spectrum of the control channel and the width of the fine
ratio. `bind-fixed-words` binds the words into a bundle. Calibrating a CHIME word on data recorded on the
telescope is future work. The Pathfinder has no forecast, and its words are set from its channel-37 control
(`pathfinder-words`).

The outcome at these words was read on the CHIME archive (pilotproxy 63e2e27). On the whole archive 6 channels
(14, 16, 21, 23, 25 and 29) pass within the 5-year budget, and the same six on the last 12 months, channel 14
at 4.92 years ([FIXED_WORD.md](FIXED_WORD.md), Archive result). A rising DTV level lowers the kept fraction, so
drift costs exposure, not bias.

## The source stamp is memoized per process

`package_source_sha256` hashes every `*.py` under `src/pilotproxy`. The imported
code cannot change during a process, so the hash is computed once per process, at
first use, and reused. `producer_identity` records it as `source_digest`. The
archive scan was removed (tag `pre-purge-2026-11-23`). Its resume compared the full
`detector_version` stamp, which held the hash, and aborted on any change. Its
combine compared only the geometry tokens of the stamp. The commit behind a stamp
can be recovered by recomputing the hash at each candidate checkout.

## The stored fine surface is the exact integer terms

The archive products of record hold the fine axis as `fine_power_u64`, a uint64
array of shape `(N, 3, fine_num_bins)` with the target, lower-reference, and
upper-reference terms per fine bin. The code that wrote and read them was removed
(tag `pre-purge-2026-11-23`). Every quantity derived from those terms is
recomputed in post-processing and is never written. These are the float ratio,
the CFAR location, scale, threshold, and mode, the null-bulk exceedance
fraction, and the ragged exceedance list. Products that violate the public
contract are unsupported and must be regenerated from authoritative inputs.

## No frame powers

The kernel writes no frame power `P_r = sum_f S_r[f]`. Kotekan `develop` still has
`dtv_powers`, with core 4.2.1, and kotekan#1995 removes it. Capture replay compares the recorded masks and `dtv_stat`. The
fine-validation testbench sums the fine powers on the host to compare the fine
statistic with the coarse ratio.

## Deferred work

The following items are not part of the minimum detector result and remain
open tasks:

- tone catalog and intermodulation classification;
- LimeSDR loopback;
- a `K = 256` implementation;
- a common-mode power veto;
- threshold fitting from CANFAR-measured means; and
- setting CHIME's words from data recorded on the telescope.

Offline studies can test alternative thresholds after the scan. Such a study
leaves the shipped real-data mask unchanged and adds no production mode, so
the papers distinguish between the recorded detector output and post-hoc
sensitivity studies.
