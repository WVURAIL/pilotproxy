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
`eta = 1 + delta(x_d) - z_0.9 sigma(delta(x_d))`, and the word is `u = floor(null_level * eta * 2^16)`. The
null level is `mu_0` of the deployed weights times the model ratio of the target to the reference noise gain.

A frame whose pilot is at `s >= x_d` is still kept, with probability at most
`P_keep(s) = Phi((u / (null_level 2^16) - 1 - delta(s)) / sigma(delta(s)))`. The mean shelf of the kept
frames is then at most `x_eff = x_d + (F_a / kappa) L(x_d)`, with `F_a <= 1` the share of frames at or above
`x_d`, `kappa` the kept fraction and the leakage bound `L(x_d) = max_{s >= x_d} (s - x_d) P_keep(s)`, read at
the floored word with the worst scallop on a grid out to `x_d + 40 sigma`. A channel within the observing
budget of `B = 10` years keeps `kappa >= 1 / B`, so `x_d` is the root of `x_d + B L(x_d) = x * 10^(-margin/10)`,
found by bisection on `(0, x]`. Every channel within budget then keeps a mean shelf of at most `x`, and
every test holds at it, with no archive data: the guarantee of dissertation proposal Section 5.2
(`scripts/analytic_words.py`). The design shelf lies at 0.96 to 0.99 of `x` and lowers the words by at most
0.43%. The bound assumes the worst scallop for every pilot, the Gaussian law of the fine ratio and a pilot
that traces its shelf.

## Policy values

Fixed on 2026-12-03 and not tuned on any outcome: detection probability 0.9, margin 0 dB, observing
budget 10 years (`BUDGET_YEARS`, the budget of the archive check).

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
| 14 | noise-like | noise | 7.6 | 0.985 | 1.5% | 88166 | 1.3453 | 87027 |
| 15 | noise-like | noise | 2.6 | 0.961 | 3.9% | 70678 | 1.0785 | 69767 |
| 16 | noise-like | noise | 2.9 | 0.967 | 3.3% | 72773 | 1.1104 | 72426 |
| 17 | mixed | remainder | 17.1 | 0.992 | 0.8% | 119223 | 1.8192 | 116014 |
| 18 | noise-like | noise | 13.4 | 0.986 | 1.4% | 91236 | 1.3922 | 86798 |
| 19 | noise-like | steady | 6.2 | 0.976 | 2.4% | 77469 | 1.1821 | 76406 |
| 20 | noise-like | steady | 14.7 | 0.987 | 1.3% | 90271 | 1.3774 | 79987 |
| 21 | noise-like | steady | 8.2 | 0.960 | 4.0% | 71362 | 1.0889 | 70917 |
| 22 | noise-like | steady | 15.6 | 0.986 | 1.4% | 88806 | 1.3551 | 79900 |
| 23 | noise-like | steady | 7.8 | 0.971 | 2.9% | 73981 | 1.1289 | 73193 |
| 24 | mixed | remainder | 20.0 | 0.986 | 1.4% | 89140 | 1.3602 | 87280 |
| 25 | noise-like | steady | 8.0 | 0.974 | 2.6% | 75578 | 1.1532 | 74917 |
| 26 | noise-like | steady | 8.4 | 0.975 | 2.5% | 77179 | 1.1777 | 75966 |
| 27 | noise-like | noise | 11.6 | 0.982 | 1.8% | 82239 | 1.2549 | 80064 |
| 28 | mixed | steady | 12.1 | 0.985 | 1.5% | 88001 | 1.3428 | 86021 |
| 29 | noise-like | noise | 4.8 | 0.970 | 3.0% | 73958 | 1.1285 | 73296 |
| 30 | mixed | remainder | 6.2 | 0.981 | 1.9% | 80592 | 1.2297 | 79205 |
| 31 | mixed | steady | 12.9 | 0.989 | 1.1% | 99720 | 1.5216 | 96633 |
| 32 | noise-like | steady | 9.6 | 0.979 | 2.1% | 78904 | 1.2040 | 76279 |
| 33 | coherent | steady | 7.2 | 0.980 | 2.0% | 80631 | 1.2303 | 79353 |
| 34 | noise-like | steady | 6.9 | 0.977 | 2.3% | 77982 | 1.1899 | 75160 |
| 35 | mixed | remainder | 13.3 | 0.980 | 2.0% | 79983 | 1.2204 | 78848 |
| 36 | noise-like | noise | 17.8 | 0.988 | 1.2% | 93909 | 1.4329 | 88668 |

## Archive check (removed)

Before the calibration and validation code was removed, the words were read on the CHIME baseband archive
(pilotproxy `fixed-word` 63e2e27, tag `fixed-word-archive-check`). The dissertation proposal repeats that check
with the words above and reads only the kept fraction `kappa` from the scores. On the whole era, 9 channels
pass within the 10-year budget: 14, 16, 19, 21, 23, 25, 26, 29 and 32, at 1.9 to 5.0 observing years. All
nine stay within budget at the 84% bound of the coupling, on the last 12 months (2.1 to 9.9 years) and with
paired frames. A rising DTV level lowers `kappa`, so drift costs exposure, not bias. The joint test of the
nine passes with the damping shared across redshift bins (0.80 sigma) and fails with one damping per bin
(1.21 sigma) unless one of channels 23, 25 or 26 is also masked. The nine are the channels of the example
above.

## Open items

- Drift: the kept fraction falls as the faint DTV level rises; the cause is not identified.
- Calibration of the words on data.
- Re-measuring `f_c`: the capture term was stable across years on the passing channels (lower at night, so
  the daytime record is on the safe side); the stacked bound was not, hence its largest epoch. Re-measure with
  20 to 40 captures over day and night per transmitter setup, and read each new stack epoch.
- Pathfinder: no forecast applies, and it keeps its existing qualified bundle.
