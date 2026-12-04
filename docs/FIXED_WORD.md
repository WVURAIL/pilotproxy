# Fixed operating word

Each DTV channel has one threshold word, set from the residual power the BAO forecast tolerates, a
coupling rule for the DTV and the detector geometry (`pilot_proxy.fixed_word`). No word is calibrated on
captures, on a run or on the control, and the word does not change when the interference level changes.
Calibrating words on data is future work.

## Coupling

`f_c` is the fraction of the kept shelf power that reaches the map. Geometry bounds the coherence `gamma`
of the DTV across the array at 1. A phase that is random between captures leaves `1/N` of the power after
`N` captures. The rule therefore takes, from the phase call and the capture count `N` of each channel over
all its captures (dissertation-proposal `coupling/phase_call.json`): coherent if `s > 0.7`, noise-like if
`s <= floor / 0.886`, mixed otherwise. The floor is the median over capture groups of
`0.886 sqrt(sum |g|^2) / sum |g|`, `0.886 / sqrt(N)` for unit phasors, so a noise-like channel has
`s <= 1/sqrt(N)`, and a steady part that passes leaves at most `1/N` of the power. The builder checks each
call against this threshold (`T_CALL = 1/0.886`).

- noise-like: `f_c = f_n = 1/N`;
- mixed or coherent: `f_c = 1`. The remainder test takes `f_n = 1/N` and `f_s = 1 - 1/N`, and channel 19
  (mixed, noise test) keeps `f_n = 1/N` in its noise test.

`1/N` over the captures is conservative: the survey averages far more independent phases than one capture
set holds. No capture coherence, temporal-factor amplitude, stacked bound or bootstrap factor enters.

## The word

The steady test tolerates the kept shelf `x_s = sqrt(a_lim / (f_c * power_scale))`, with `a_lim` the
checked power limit and `power_scale` from the RFIsher channel table. The second test (dissertation
Section 5.4, Appendix C.5) tolerates a shelf of its own. For a noise-test channel the forecast error grows
by `g = G f_n beta u^2`, and the test passes when `g <= sqrt(1 + b^2) - 1`, so `x_n = sqrt(A / (G f_n beta))`.
A remainder-test channel passes when `(1 + g)^2 + b_s^2 <= 1 + b^2`, with `b_s = b f_s beta u^2 / a_lim`,
which also has a closed-form shelf. Its `G` comes from a reference forecast at the rule power
`P_ref = a_lim / (N - 1)`, the wandering part of a kept power whose steady part `1 - 1/N` reaches `a_lim`
(dissertation-proposal `analytic/inputs/remainder_reference.json`). The steady test acts on the mean kept shelf and the second test, which
adds powers, on its mean square. `binding_test` names the test with the smaller shelf, `x = min(x_s, x_2)`.

A pilot at the shelf `s` raises the fine ratio of its bin by `delta(s) = 128 * scallop * r_c * s / C_s`,
with `scallop` the worst response of a bin to a pilot midway between two bins and `r_c` the pilot passband
factor of the channelizer model. A word `u` keeps such a frame with probability at most
`P_keep(s; u) = Phi((u / (null_level 2^16) - 1 - delta(s)) / (w sigma(delta(s))))`, with `w = 1.25` the noise
widening. The null level is `mu_0` of the deployed weights times the model ratio of the target to the
reference noise gain.

For any reference shelf `x_ref`, the mean shelf of the kept frames is at most `x_ref + (F_a / kappa) L`,
with `F_a <= 1` the share of frames at or above `x_ref`, `kappa` the kept fraction and the leakage bound
`L(x_ref; u) = max_{s >= x_ref} (s - x_ref) P_keep(s; u)`. A channel within the observing budget of `B = 10`
years keeps `kappa >= 1 / B`. The mean square of the kept shelf is bounded the same way, with
`L_2(x_ref; u) = max_{s >= x_ref} (s^2 - x_ref^2) P_keep(s; u)`. The word is the loosest one this guarantee
allows: the largest integer `u` with both

    min over x_ref in (0, x_s] of [x_ref + B L(x_ref; u)] <= x_s            (steady shelf, mean)
    min over x_ref in (0, x_2] of [x_ref^2 + B L_2(x_ref; u)] <= x_2^2      (second-test shelf, mean square)

Every channel within budget then keeps a mean shelf within `x_s` and a mean square within `x_2^2`, and every
test holds, with no archive data (dissertation proposal Section 5.2, `scripts/analytic_words.py`). `set_by`
names the bound that stops the next word. Raising a word keeps more frames, so this is also the safe word
of lowest observing cost.

Each bound runs on a grid in steps of `0.01 w sigma` at its shelf, from `80 w sigma` below it to `40 w sigma`
above it, and every fifth point up to the shelf is a candidate `x_ref`. `L` rises with `u`, so `u` is found by
bisection on the integers, between 20 widened sigmas below and 5 above the mean of a pilot at `x`.

No detection or false-alarm probability is chosen; a false alarm only costs exposure. The detection
probability at `x`, `1 - P_keep(x; u)`, is recorded as an outcome. Where the bound at `x` sets the word it
comes out at 0.9000 to 0.9001, because the term `s = x` of the bound forces `P_keep(x; u) <= 1 / B`: it is
`1 - 1/B`, not a choice. On 24 and 35 the mean bound at `x_s` sets the word while `x = x_2` lies lower, and
it is 0.911. The
bound assumes the worst scallop for every pilot, a Gaussian fine ratio no wider than `w sigma` and a pilot
that traces its shelf.

## Policy values

Not tuned on any outcome: the observing budget of 10 years (`BUDGET_YEARS`, 2026-12-03, the budget of the
archive check) and the noise widening of 1.25 (`WIDTH_FACTOR`, 2026-12-04), the largest robust width of the
fine ratio measured on real frames over the white-input `sigma` (channel 32; 1.07 on the channel-37
control), one value for every channel. There is no detection probability and no margin.

## Inputs

`tools/build_fixed_word_inputs.py` writes them into `projects/chime_atsc/fixed_word/` from the records of
the archive study. None is measured from the data.

| File | Content | Changes when |
| --- | --- | --- |
| `power_limits.json` | checked power limit `a_lim` | the forecast changes |
| `coupling.json` | `N`, the phase call, `f_c`, `f_n` and the remainder `f_s` | a transmitter setup changes the call or new captures change `N` |
| `second_test.json` | bias `b` at the limit, growth `G`, `f_n` and the remainder `f_s` | the forecast or the coupling changes |
| `pilot_passband.json` | `r_c` of the channelizer model | the weights or the F-engine change |
| `null_level.json` | `mu_0` of the weights times the model noise-gain ratio | the weights or the F-engine change |

## Commands

`fixed-words` needs scipy (`pip install -e ".[testbench]"`).

    python tools/build_fixed_word_inputs.py --records <dissertation-proposal>/data/assembly \
        --out projects/chime_atsc/fixed_word
    pilot-proxy fixed-words --inputs-dir projects/chime_atsc/fixed_word --summed-inputs 2048 \
        --output projects/chime_atsc/fixed_word/words.json
    pilot-proxy fixed-words ... --worst-case --output .../words_worst_case.json

Bind the words into a bundle that Kotekan masks with. Export a bundle with the channels to mask and the
control, then bind it:

    pilot-proxy export-runtime-weight-bundle --receiver-profile configs/receiver_profiles/chime_dtv_fengine.json \
        --detector-core-profile configs/detector_core/pilotproxy_cuda_local_reference_power_ratio.json \
        --physical-channel 14 --physical-channel 16 --physical-channel 23 --physical-channel 25 \
        --physical-channel 29 --physical-channel 32 --physical-channel 37 --output-dir exported
    pilot-proxy bind-fixed-words --bundle-dir exported --words projects/chime_atsc/fixed_word/words.json \
        --reviewer "<name>" --epoch "<label of the inputs>" --control-word-q16 <word> --output-dir bound

Each bound channel gets its word as `cfar_multiplier_q16`, a `fixed_word` record with the SHA-256 of the
word table, and the `mask_qualification` record that Kotekan's DtvRfiMask requires, with the same digest
and the reviewer. The control's word is given; it is recorded and masks only with Kotekan's `mask_control`.
List every DTV channel that is not bound in `dtv_permanent_mask_freq_ids`. Run the bundle detect-only, then
masked.

## Words

From the inputs in this repository. `x_s` and `x_2` are the steady and second-test shelves; the bounds are
`kept_shelf_bound` (mean, over `x_s`) and `rms_bound_over_second` (root mean square, over `x_2`).

| Channel | Call | N | f_c | Binding test | x_s / limit | x_2 / x_s | Mean bound / x_s | RMS bound / x_2 | Set by | Word (Q16) | eta | Word at f_c = 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 14 | noise-like | 38 | 1/38 | steady | 6.2 | 1.08 | 0.99996 | 0.92818 | mean | 83217 | 1.2698 | 66566 |
| 15 | mixed | 39 | 1 | steady | 1.0 | 2.56 | 0.99998 | 0.38993 | mean | 65784 | 1.0038 | 65784 |
| 16 | noise-like | 35 | 1/35 | noise | 5.9 | 0.43 | 0.42632 | 0.99992 | mean square | 71261 | 1.0874 | 66440 |
| 17 | mixed | 34 | 1 | steady | 1.0 | 1.01 | 0.99994 | 0.98772 | mean | 66574 | 1.0158 | 66574 |
| 18 | noise-like | 16 | 1/16 | steady | 4.0 | 2.42 | 0.99994 | 0.41285 | mean | 71798 | 1.0956 | 65729 |
| 19 | mixed | 70 | 1 | steady | 1.0 | 24.03 | 0.99964 | 0.04161 | mean | 65864 | 1.0050 | 65864 |
| 20 | mixed | 22 | 1 | steady | 1.0 | 15.73 | 0.99986 | 0.06386 | mean | 64220 | 0.9799 | 64220 |
| 21 | noise-like | 34 | 1/34 | steady | 5.8 | 3.65 | 0.99995 | 0.27385 | mean | 68914 | 1.0515 | 64385 |
| 22 | mixed | 38 | 1 | steady | 1.0 | 26.44 | 0.99964 | 0.03882 | mean | 65083 | 0.9931 | 65083 |
| 23 | noise-like | 34 | 1/34 | steady | 5.8 | 3.92 | 0.99992 | 0.25507 | mean | 71024 | 1.0837 | 64318 |
| 24 | mixed | 24 | 1 | steady | 1.0 | 1.02 | 0.90812 | 0.99958 | mean square | 64504 | 0.9843 | 64620 |
| 25 | noise-like | 34 | 1/34 | steady | 5.8 | 3.41 | 0.99994 | 0.29324 | mean | 72055 | 1.0995 | 64672 |
| 26 | noise-like | 34 | 1/34 | steady | 5.8 | 2.94 | 0.99990 | 0.34011 | mean | 72863 | 1.1118 | 65324 |
| 27 | noise-like | 15 | 1/15 | steady | 3.9 | 2.34 | 0.99994 | 0.42699 | mean | 69167 | 1.0554 | 64439 |
| 28 | mixed | 80 | 1 | steady | 1.0 | 1.01 | 0.99973 | 0.99629 | mean | 65428 | 0.9984 | 65428 |
| 29 | noise-like | 33 | 1/33 | noise | 5.7 | 0.67 | 0.67049 | 0.99994 | mean square | 71592 | 1.0924 | 65426 |
| 30 | mixed | 24 | 1 | remainder | 1.0 | 0.92 | 0.91485 | 0.99968 | mean square | 65630 | 1.0014 | 65867 |
| 31 | mixed | 23 | 1 | steady | 1.0 | 1.01 | 0.99982 | 0.98827 | mean | 66154 | 1.0094 | 66154 |
| 32 | noise-like | 21 | 1/21 | steady | 4.6 | 1.58 | 0.99999 | 0.63195 | mean | 70498 | 1.0757 | 64696 |
| 33 | coherent | 15 | 1 | steady | 1.0 | 1.03 | 0.99986 | 0.96974 | mean | 65912 | 1.0057 | 65912 |
| 34 | noise-like | 23 | 1/23 | steady | 4.8 | 2.28 | 0.99991 | 0.43917 | mean | 73392 | 1.1199 | 65595 |
| 35 | mixed | 35 | 1 | steady | 1.0 | 1.01 | 0.90101 | 0.99967 | mean square | 63974 | 0.9762 | 64099 |
| 36 | noise-like | 37 | 1/37 | steady | 6.1 | 2.33 | 0.99996 | 0.42865 | mean | 73145 | 1.1161 | 64283 |

## Archive check (removed)

Before the calibration and validation code was removed, the words were read on the CHIME baseband archive
(pilotproxy `fixed-word` 63e2e27, tag `fixed-word-archive-check`). The dissertation proposal repeats that check
on the whole archive, with no eras, and reads only the kept fraction `kappa` from the scores. At the words
above, 6 channels pass within the 10-year budget: 14, 16, 23, 25, 29 and 32, at 2.5 to 8.9 observing years.
The largest factor by which `f_c` can grow with a channel still within budget is 3.62 on 14, 1.24 on 16, 1.34
on 23, 1.65 on 25, 1.58 on 29 and 1.041 on 32. On the last 12 months the same 6 stay within budget; on night
frames alone 5 do, and with paired frames 4. A rising DTV level lowers `kappa`, so drift costs exposure, not
bias. The tolerance is the lenient maximum `|b| <= sigma` (z = 1); at z = 0.5 only channel 14 stays within
budget. The joint test of the six stays within one error with the damping shared across redshift bins (0.60)
and with one damping per bin (0.83). The six are the channels of the example above.

## Open items

- Drift: the kept fraction falls as the faint DTV level rises; the cause is not identified.
- Calibration of the words on data.
- The phase call of channel 19 is mixed over all captures and noise-like over its current era
  (`phase_call.json` flags it). Repeat the call when a transmitter setup changes.
- Pathfinder: no BAO forecast applies, so no tolerance and no fixed word. It keeps its commissioning bundle, and a
  threshold sweep (kept and flagged fraction against the word, on the pilot channels and the control) characterizes
  the detector on CHORD data.
