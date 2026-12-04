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
| `coupling.json` | `f_c` and its 84% bound | a transmitter or the array layout changes, or a new stack epoch reads higher |
| `second_test.json` | bias `b` at the limit, growth `G`, noise and steady fractions | the forecast or the coupling changes |
| `pilot_passband.json` | `r_c` of the channelizer model | the weights or the F-engine change |
| `null_level.json` | `mu_0` of the weights times the model noise-gain ratio | the weights or the F-engine change |

## Commands

`fixed-words` needs scipy (`pip install -e ".[testbench]"`).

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

From the inputs in this repository. `x_tol` is the tolerated shelf `x`, `x_ref` the minimizing reference
shelf and the bound `x_ref + B L`; the table records each as `reference_shelf`, `kept_shelf_bound` and
`detection_probability_at_tolerated`.

| Channel | Class | Binding test | x_tol / limit | x_ref / x_tol | Bound / x_tol | P_d at x_tol | Word (Q16) | eta | Word at the 84% bound |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 14 | noise-like | noise | 7.6 | 0.942 | 0.99999 | 0.9001 | 87910 | 1.3414 | 86775 |
| 15 | noise-like | noise | 2.6 | 0.854 | 0.99997 | 0.9000 | 70466 | 1.0752 | 69558 |
| 16 | noise-like | noise | 2.9 | 0.874 | 0.99991 | 0.9001 | 72555 | 1.1071 | 72210 |
| 17 | mixed | remainder | 17.1 | 0.969 | 0.99999 | 0.9000 | 118905 | 1.8143 | 115703 |
| 18 | noise-like | noise | 13.4 | 0.948 | 0.99997 | 0.9001 | 90973 | 1.3881 | 86546 |
| 19 | noise-like | steady | 6.2 | 0.912 | 0.99993 | 0.9001 | 77238 | 1.1786 | 76179 |
| 20 | noise-like | steady | 14.7 | 0.948 | 0.99996 | 0.9001 | 90011 | 1.3735 | 79752 |
| 21 | noise-like | steady | 8.2 | 0.845 | 0.99991 | 0.9001 | 71147 | 1.0856 | 70704 |
| 22 | noise-like | steady | 15.6 | 0.947 | 0.99999 | 0.9001 | 88549 | 1.3512 | 79664 |
| 23 | noise-like | steady | 7.8 | 0.890 | 0.99999 | 0.9000 | 73761 | 1.1255 | 72974 |
| 24 | mixed | remainder | 20.0 | 0.946 | 1.00000 | 0.9000 | 88883 | 1.3562 | 87027 |
| 25 | noise-like | steady | 8.0 | 0.898 | 0.99994 | 0.9001 | 75353 | 1.1498 | 74694 |
| 26 | noise-like | steady | 8.4 | 0.904 | 0.99995 | 0.9001 | 76949 | 1.1741 | 75739 |
| 27 | noise-like | noise | 11.6 | 0.929 | 0.99999 | 0.9001 | 81997 | 1.2512 | 79828 |
| 28 | mixed | steady | 12.1 | 0.945 | 0.99996 | 0.9001 | 87745 | 1.3389 | 85770 |
| 29 | noise-like | noise | 4.8 | 0.882 | 0.99996 | 0.9001 | 73737 | 1.1251 | 73077 |
| 30 | mixed | remainder | 6.2 | 0.928 | 0.99996 | 0.9001 | 80354 | 1.2261 | 78971 |
| 31 | mixed | steady | 12.9 | 0.958 | 0.99999 | 0.9000 | 99440 | 1.5173 | 96359 |
| 32 | noise-like | steady | 9.6 | 0.921 | 0.99995 | 0.9001 | 78670 | 1.2004 | 76053 |
| 33 | coherent | steady | 7.2 | 0.923 | 0.99995 | 0.9001 | 80393 | 1.2267 | 79118 |
| 34 | noise-like | steady | 6.9 | 0.913 | 0.99993 | 0.9001 | 77750 | 1.1864 | 74936 |
| 35 | mixed | remainder | 13.3 | 0.922 | 0.99996 | 0.9001 | 79747 | 1.2168 | 78615 |
| 36 | noise-like | noise | 17.8 | 0.952 | 0.99998 | 0.9001 | 93641 | 1.4288 | 88412 |

## Archive check (removed)

Before the calibration and validation code was removed, the words were read on the CHIME baseband archive
(pilotproxy `fixed-word` 63e2e27, tag `fixed-word-archive-check`). The dissertation proposal repeats that check
with the words of the previous rule (design shelf and `z_0.9`, 0.5% below those above) and reads only the
kept fraction `kappa` from the scores (dissertation-proposal 0d2ee05).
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
