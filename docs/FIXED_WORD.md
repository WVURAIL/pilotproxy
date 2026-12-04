# Fixed operating word

Each DTV channel has one threshold word, set from the residual power the BAO forecast tolerates, the
measured coupling of the DTV and the detector geometry (`pilot_proxy.fixed_word`). No word is calibrated
on captures, on a run or on the control, and the word does not change when the interference level
changes. Calibrating words on data is future work.

## The word

The steady test tolerates the kept shelf `x_s = sqrt(a_lim / (f_c * power_scale))`, with `a_lim` the
checked power limit, `f_c` the coupling fraction and `power_scale` from the RFIsher channel table.
`f_c = min[(gamma s)^2, gamma_tot_max^2]`: `gamma` and `s` come from the captures, and `gamma_tot_max` is
the largest stacked bound over the epochs of CHIME stacked data we have (`coupling/tier2_epochs.json`),
because the stack term moved between epochs while the capture term did not. No geometric model predicts
the coupling (CHIME's stacking gives every plane wave one phase), so it is the one measured input. The
second test (dissertation Section 5.4, Appendix C.5) tolerates a shelf of its own. For a noise-like channel
the coupled noise power is `f_n = gamma^2 <s_b^2>`, the forecast error grows by `g = G f_n beta u^2`, and
the test passes when `g <= sqrt(1 + b^2) - 1`, so `x_n = sqrt(A / (G f_n beta))`. A mixed or coherent
channel uses the remainder test, with noise fraction `gamma^2 / N` and steady fraction
`min(gamma^2 (s^2 - 1/N), gamma_tot_max^2)`: it passes when `(1 + g)^2 + b_s^2 <= 1 + b^2`, with
`b_s = b f_s beta u^2 / a_lim`, which also has a closed-form shelf. The smaller of the two shelves, `x`,
sets the word, and `binding_test` names the test.

A pilot at the shelf `s` raises the fine ratio of its bin by `delta(s) = 128 * scallop * r_c * s / C_s`,
with `scallop` the worst response of a bin to a pilot midway between two bins and `r_c` the pilot passband
factor of the channelizer model. The word flags a pilot at the design shelf `x_d` with probability 0.9:
`eta = 1 + delta(x_d) - z_0.9 w sigma(delta(x_d))`, with `w = 1.25` the noise widening, and the word is `u = floor(null_level * eta * 2^16)`. The
null level is `mu_0` of the deployed weights times the model ratio of the target to the reference noise gain.

A frame whose pilot is at `s >= x_d` is still kept, with probability at most
`P_keep(s) = Phi((u / (null_level 2^16) - 1 - delta(s)) / (w sigma(delta(s))))`. The mean shelf of the kept
frames is then at most `x_eff = x_d + (F_a / kappa) L(x_d)`, with `F_a <= 1` the share of frames at or above
`x_d`, `kappa` the kept fraction and the leakage bound `L(x_d) = max_{s >= x_d} (s - x_d) P_keep(s)`, read at
the floored word with the worst scallop on a grid out to `x_d + 40 w sigma`. A channel within the observing
budget of `B = 10` years keeps `kappa >= 1 / B`, so `x_d` is the root of `x_d + B L(x_d) = x * 10^(-margin/10)`,
found by bisection on `(0, x]`. Every channel within budget then keeps a mean shelf of at most `x`, and
every test holds at it, with no archive data: the guarantee of dissertation proposal Section 5.2
(`scripts/analytic_words.py`). The design shelf lies at 0.95 to 0.99 of `x` with the measured coupling.
The bound assumes the worst scallop for every pilot, a Gaussian fine ratio no wider than `w sigma` and a
pilot that traces its shelf.

## Policy values

Fixed on 2026-12-03 and not tuned on any outcome: detection probability 0.9, margin 0 dB, observing
budget 10 years (`BUDGET_YEARS`, the budget of the archive check). Fixed on 2026-12-04: noise widening
1.25 (`WIDTH_FACTOR`), the largest robust width of the fine ratio measured on real frames over the
white-input `sigma` (channel 32; 1.07 on the channel-37 control), one value for every channel.

## Inputs

`tools/build_fixed_word_inputs.py` writes them into `projects/chime_atsc/fixed_word/` from the records of
the archive study. None is measured from the data.

| File | Content | Changes when |
| --- | --- | --- |
| `power_limits.json` | checked power limit `a_lim` | the forecast changes |
| `coupling.json` | `f_c` and its 84% bound | a transmitter or the array layout changes, or a new stack epoch reads higher |
| `second_test.json` | bias `b` at the limit, growth `G`, noise and steady fractions | the forecast or the coupling changes |
| `pilot_passband.json` | `r_c` of the channelizer model | the weights or the F-engine change |
| `null_level.json` | `mu_0` of the weights times the model noise-gain ratio | the weights or the F-engine change |

## Commands

    python tools/build_fixed_word_inputs.py --records <dissertation-proposal>/data/assembly \
        --out projects/chime_atsc/fixed_word
    pilot-proxy fixed-words --inputs-dir projects/chime_atsc/fixed_word --summed-inputs 2048 \
        --output projects/chime_atsc/fixed_word/words.json
    pilot-proxy fixed-words ... --coupling-field coupling_upper_84 --output .../words_upper_84.json

Bind the words into a bundle that Kotekan masks with. Export a bundle with the channels to mask and the
control, then bind it:

    pilot-proxy export-runtime-weight-bundle --receiver-profile configs/receiver_profiles/chime_dtv_fengine.json \
        --detector-core-profile configs/detector_core/pilotproxy_cuda_local_reference_power_ratio.json \
        --physical-channel 14 --physical-channel 16 --physical-channel 19 --physical-channel 21 \
        --physical-channel 23 --physical-channel 25 --physical-channel 26 --physical-channel 29 \
        --physical-channel 32 --physical-channel 37 --output-dir exported
    pilot-proxy bind-fixed-words --bundle-dir exported --words projects/chime_atsc/fixed_word/words.json \
        --reviewer "<name>" --epoch "<label of the inputs>" --control-word-q16 <word> --output-dir bound

Each bound channel gets its word as `cfar_multiplier_q16`, a `fixed_word` record with the SHA-256 of the
word table, and the `mask_qualification` record that Kotekan's DtvRfiMask requires, with the same digest
and the reviewer. The control's word is given; it is recorded and masks only with Kotekan's `mask_control`.
List every DTV channel that is not bound in `dtv_permanent_mask_freq_ids`. Run the bundle detect-only, then
masked.

## Words

From the inputs in this repository. `x_tol` is the tolerated shelf `x`, `x_d` the design shelf and `B L` the
leakage bound at the budget; the table records each, with `kept_shelf_bound = x_d + B L`.

| Channel | Class | Binding test | x_tol / limit | x_d / x_tol | B L / x_tol | Word (Q16) | eta | Word at the 84% bound |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 14 | noise-like | noise | 7.6 | 0.981 | 1.9% | 87454 | 1.3344 | 86323 |
| 15 | noise-like | noise | 2.6 | 0.950 | 5.0% | 70086 | 1.0694 | 69182 |
| 16 | noise-like | noise | 2.9 | 0.958 | 4.2% | 72165 | 1.1012 | 71821 |
| 17 | mixed | remainder | 17.1 | 0.990 | 1.0% | 118339 | 1.8057 | 115146 |
| 18 | noise-like | noise | 13.4 | 0.983 | 1.7% | 90504 | 1.3810 | 86094 |
| 19 | noise-like | steady | 6.2 | 0.970 | 3.0% | 76827 | 1.1723 | 75772 |
| 20 | noise-like | steady | 14.7 | 0.983 | 1.7% | 89549 | 1.3664 | 79331 |
| 21 | noise-like | steady | 8.2 | 0.950 | 5.0% | 70764 | 1.0798 | 70323 |
| 22 | noise-like | steady | 15.6 | 0.982 | 1.8% | 88090 | 1.3441 | 79242 |
| 23 | noise-like | steady | 7.8 | 0.964 | 3.6% | 73365 | 1.1195 | 72583 |
| 24 | mixed | remainder | 20.0 | 0.982 | 1.8% | 88422 | 1.3492 | 86574 |
| 25 | noise-like | steady | 8.0 | 0.967 | 3.3% | 74951 | 1.1437 | 74294 |
| 26 | noise-like | steady | 8.4 | 0.969 | 3.1% | 76539 | 1.1679 | 75334 |
| 27 | noise-like | noise | 11.6 | 0.978 | 2.2% | 81566 | 1.2446 | 79406 |
| 28 | mixed | steady | 12.1 | 0.981 | 1.9% | 87290 | 1.3319 | 85322 |
| 29 | noise-like | noise | 4.8 | 0.962 | 3.8% | 73342 | 1.1191 | 72684 |
| 30 | mixed | remainder | 6.2 | 0.975 | 2.5% | 79930 | 1.2196 | 78552 |
| 31 | mixed | steady | 12.9 | 0.986 | 1.4% | 98939 | 1.5097 | 95870 |
| 32 | noise-like | steady | 9.6 | 0.973 | 2.7% | 78253 | 1.1940 | 75647 |
| 33 | coherent | steady | 7.2 | 0.975 | 2.5% | 79968 | 1.2202 | 78698 |
| 34 | noise-like | steady | 6.9 | 0.971 | 2.9% | 77336 | 1.1801 | 74534 |
| 35 | mixed | remainder | 13.3 | 0.975 | 2.5% | 79326 | 1.2104 | 78198 |
| 36 | noise-like | noise | 17.8 | 0.985 | 1.5% | 93164 | 1.4216 | 87955 |

## Archive check (removed)

Before the calibration and validation code was removed, the words were read on the CHIME baseband archive
(pilotproxy `fixed-word` 63e2e27, tag `fixed-word-archive-check`). The dissertation proposal repeats that check
with the words above and reads only the kept fraction `kappa` from the scores (dissertation-proposal 0d2ee05).
On the whole era, 9 channels pass within the 10-year budget: 14, 16, 19, 21, 23, 25, 26, 29 and 32, at 2.0 to
6.3 observing years. At the 84% bound of the coupling and with paired frames, 8 stay within budget (21 goes
over); on the last 12 months of each era, 7 do (21 and 26 go over); with night frames alone, all 9 do. A
rising DTV level lowers `kappa`, so drift costs exposure, not bias. The joint test of the nine passes with the
damping shared across redshift bins (0.80 sigma) and fails with one damping per bin (1.21 sigma) unless one of
channels 23, 25 or 26 is also masked. The nine are the channels of the example above.

## Open items

- Drift: the kept fraction falls as the faint DTV level rises; the cause is not identified.
- Calibration of the words on data.
- Re-measuring `f_c`: the capture term was stable across years on the passing channels (lower at night, so
  the daytime record is on the safe side); the stacked bound was not, hence its largest epoch. Re-measure with
  20 to 40 captures over day and night per transmitter setup, and read each new stack epoch.
- Pathfinder: no forecast applies, and it keeps its existing qualified bundle.
