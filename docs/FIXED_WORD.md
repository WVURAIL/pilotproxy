# Fixed operating word

Each DTV channel has one threshold word, set from the residual power the BAO forecast tolerates, a
coupling rule for the DTV and the detector geometry (`pilot_proxy.fixed_word`). No word is calibrated on
captures, on a run or on the control, and the word does not change when the interference level changes.
Calibrating words on data is future work.

## Coupling

`f_c` is the fraction of the kept shelf power that reaches the map. Geometry bounds the coherence `gamma`
of the DTV across the array at 1. A phase that is random between captures leaves `1/N` of the power after
`N` captures. The rule therefore takes, from the phase call and the capture count `N` of each channel over
all its captures (dissertation-proposal `coupling/phase_call.json`; coherent if `s > 0.7`, noise-like if
`s <= 2` times the random-phase floor, mixed otherwise):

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
which also has a closed-form shelf. The smaller of the two shelves, `x`, sets the word, and `binding_test`
names the test.

A pilot at the shelf `s` raises the fine ratio of its bin by `delta(s) = 128 * scallop * r_c * s / C_s`,
with `scallop` the worst response of a bin to a pilot midway between two bins and `r_c` the pilot passband
factor of the channelizer model. A word `u` keeps such a frame with probability at most
`P_keep(s; u) = Phi((u / (null_level 2^16) - 1 - delta(s)) / (w sigma(delta(s))))`, with `w = 1.25` the noise
widening. The null level is `mu_0` of the deployed weights times the model ratio of the target to the
reference noise gain.

For any reference shelf `x_ref`, the mean shelf of the kept frames is at most `x_ref + (F_a / kappa) L`,
with `F_a <= 1` the share of frames at or above `x_ref`, `kappa` the kept fraction and the leakage bound
`L(x_ref; u) = max_{s >= x_ref} (s - x_ref) P_keep(s; u)`. A channel within the observing budget of `B = 10`
years keeps `kappa >= 1 / B`. The word is the loosest one this guarantee allows: the largest integer `u`
with `min over x_ref in (0, x] of [x_ref + B L(x_ref; u)] <= x`. Every channel within budget then keeps a
mean shelf of at most `x`, and every test holds at it, with no archive data (dissertation proposal
Section 5.2, `scripts/analytic_words.py`). Raising a word keeps more frames, so this is also the safe word
of lowest observing cost.

The shelves run on a grid in steps of `0.01 w sigma` at `x`, from `80 w sigma` below `x` to `40 w sigma`
above it, and every fifth point up to `x` is a candidate `x_ref`. `L` rises with `u`, so `u` is found by
bisection on the integers, between 20 widened sigmas below and 5 above the mean of a pilot at `x`.

No detection or false-alarm probability is chosen; a false alarm only costs exposure. The detection
probability at `x`, `1 - P_keep(x; u)`, is recorded as an outcome. It comes out at 0.9000 to 0.9001,
because the term `s = x` of the bound forces `P_keep(x; u) <= 1 / B`: it is `1 - 1/B`, not a choice. The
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
        --physical-channel 26 --physical-channel 29 --physical-channel 32 --physical-channel 37 \
        --output-dir exported
    pilot-proxy bind-fixed-words --bundle-dir exported --words projects/chime_atsc/fixed_word/words.json \
        --reviewer "<name>" --epoch "<label of the inputs>" --control-word-q16 <word> --output-dir bound

Each bound channel gets its word as `cfar_multiplier_q16`, a `fixed_word` record with the SHA-256 of the
word table, and the `mask_qualification` record that Kotekan's DtvRfiMask requires, with the same digest
and the reviewer. The control's word is given; it is recorded and masks only with Kotekan's `mask_control`.
List every DTV channel that is not bound in `dtv_permanent_mask_freq_ids`. Run the bundle detect-only, then
masked.

## Words

From the inputs in this repository. `x_tol` is the tolerated shelf `x`, `x_ref` the minimizing reference
shelf and the bound `x_ref + B L`; the table records each as `reference_shelf`, `kept_shelf_bound` and
`detection_probability_at_tolerated`.

| Channel | Call | N | f_c | Binding test | x_tol / limit | x_ref / x_tol | Bound / x_tol | Word (Q16) | eta | Word at f_c = 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 14 | noise-like | 38 | 1/38 | steady | 6.2 | 0.933 | 0.99996 | 83217 | 1.2698 | 66566 |
| 15 | noise-like | 39 | 1/39 | noise | 2.6 | 0.845 | 0.99993 | 70429 | 1.0747 | 65784 |
| 16 | noise-like | 35 | 1/35 | noise | 2.5 | 0.852 | 0.99993 | 71261 | 1.0874 | 66440 |
| 17 | mixed | 33 | 1 | steady | 1.0 | 0.662 | 0.99994 | 66574 | 1.0158 | 66574 |
| 18 | noise-like | 15 | 1/15 | steady | 3.9 | 0.847 | 0.99990 | 71540 | 1.0916 | 65729 |
| 19 | mixed | 46 | 1 | steady | 1.0 | 0.508 | 0.99964 | 65864 | 1.0050 | 65864 |
| 20 | noise-like | 21 | 1/21 | steady | 4.6 | 0.868 | 0.99994 | 70927 | 1.0823 | 64220 |
| 21 | noise-like | 34 | 1/34 | steady | 5.8 | 0.789 | 0.99995 | 68914 | 1.0515 | 64385 |
| 22 | noise-like | 38 | 1/38 | steady | 6.2 | 0.878 | 0.99993 | 73383 | 1.1197 | 65083 |
| 23 | noise-like | 34 | 1/34 | steady | 5.8 | 0.861 | 0.99992 | 71024 | 1.0837 | 64318 |
| 24 | mixed | 24 | 1 | steady | 1.0 | 0.155 | 0.99944 | 64620 | 0.9860 | 64620 |
| 25 | noise-like | 34 | 1/34 | steady | 5.8 | 0.871 | 0.99994 | 72055 | 1.0995 | 64672 |
| 26 | noise-like | 34 | 1/34 | steady | 5.8 | 0.873 | 0.99990 | 72863 | 1.1118 | 65324 |
| 27 | noise-like | 14 | 1/14 | steady | 3.7 | 0.823 | 0.99985 | 68950 | 1.0521 | 64439 |
| 28 | mixed | 80 | 1 | steady | 1.0 | 0.464 | 0.99973 | 65428 | 0.9984 | 65428 |
| 29 | noise-like | 33 | 1/33 | noise | 3.9 | 0.856 | 0.99994 | 71592 | 1.0924 | 65426 |
| 30 | mixed | 24 | 1 | remainder | 0.9 | 0.576 | 0.99997 | 65632 | 1.0015 | 65867 |
| 31 | mixed | 23 | 1 | steady | 1.0 | 0.599 | 0.99982 | 66154 | 1.0094 | 66154 |
| 32 | noise-like | 21 | 1/21 | steady | 4.6 | 0.842 | 0.99999 | 70498 | 1.0757 | 64696 |
| 33 | coherent | 14 | 1 | steady | 1.0 | 0.555 | 0.99986 | 65912 | 1.0057 | 65912 |
| 34 | noise-like | 23 | 1/23 | steady | 4.8 | 0.883 | 0.99991 | 73392 | 1.1199 | 65595 |
| 35 | mixed | 34 | 1 | steady | 1.0 | 0.154 | 0.99967 | 64099 | 0.9781 | 64099 |
| 36 | noise-like | 37 | 1/37 | steady | 6.1 | 0.892 | 0.99996 | 73145 | 1.1161 | 64283 |

## Archive check (removed)

Before the calibration and validation code was removed, the words were read on the CHIME baseband archive
(pilotproxy `fixed-word` 63e2e27, tag `fixed-word-archive-check`). The dissertation proposal repeats that check
and reads only the kept fraction `kappa` from the scores (dissertation-proposal 88f968f). At the words of the
coupling rule, 7 channels pass on the whole era within the 10-year budget: 14, 16, 23, 25, 26, 29 and 32, at
2.5 to 9.9 observing years. The largest factor by which `f_c` can grow with a channel still within budget is
3.62 on 14, 1.65 on 25, 1.57 on 29, 1.34 on 23, 1.24 on 16, 1.11 on 32 and 1.003 on 26. On the last 12 months
of each era and on night frames alone, 6 stay within budget (26 goes over); with paired frames, 4 do (14, 23,
25, 29). A rising DTV level lowers `kappa`, so drift costs exposure, not bias. The tolerance is the lenient
maximum `|b| <= sigma` (z = 1); at z = 0.5 only channel 14 stays within budget. The seven are the channels of
the example above.

## Open items

- Drift: the kept fraction falls as the faint DTV level rises; the cause is not identified.
- Calibration of the words on data.
- The phase call of channel 19 is mixed over all captures and noise-like over its current era
  (`phase_call.json` flags it). Repeat the call when a transmitter setup changes.
- Pathfinder: no forecast applies, and it keeps its existing qualified bundle.
