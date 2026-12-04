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

A pilot at the shelf `x` raises the fine ratio of its bin by `delta = 128 * scallop * r_c * x / C_s`, with
`scallop` the worst response of a bin to a pilot midway between two bins and `r_c` the pilot passband factor
of the channelizer model. The word flags such a frame with probability 0.9:
`eta = 1 + delta - z_0.9 sigma(delta)`, and the word is `floor(null_level * eta * 2^16)`. The null level is
`mu_0` of the deployed weights times the model ratio of the target to the reference noise gain.

The word bounds the pilot of each kept frame, not the mean shelf of the kept frames, and it assumes the
pilot traces the shelf.

## Policy values

Fixed on 2026-12-03 and not tuned on any outcome: detection probability 0.9, margin 0 dB.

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
        --physical-channel 16 --physical-channel 19 --physical-channel 21 --physical-channel 23 \
        --physical-channel 25 --physical-channel 32 --physical-channel 37 --output-dir exported
    pilot-proxy bind-fixed-words --bundle-dir exported --words projects/chime_atsc/fixed_word/words.json \
        --reviewer "<name>" --epoch "<label of the inputs>" --control-word-q16 <word> --output-dir bound

Each bound channel gets its word as `cfar_multiplier_q16`, a `fixed_word` record with the SHA-256 of the
word table, and the `mask_qualification` record that Kotekan's DtvRfiMask requires, with the same digest
and the reviewer. The control's word is given; it is recorded and masks only with Kotekan's `mask_control`.
List every DTV channel that is not bound in `dtv_permanent_mask_freq_ids`. Run the bundle detect-only, then
masked.

## Words

From the inputs in this repository.

| Channel | Class | Binding test | Word (Q16) | eta | Tolerated / limit | Word at the 84% bound |
| --- | --- | --- | --- | --- | --- | --- |
| 14 | noise-like | noise | 88531 | 1.3509 | 7.6 | 87389 |
| 15 | noise-like | noise | 70981 | 1.0831 | 2.6 | 70067 |
| 16 | noise-like | noise | 73085 | 1.1152 | 2.9 | 72737 |
| 17 | mixed | remainder | 119675 | 1.8261 | 17.1 | 116459 |
| 18 | noise-like | noise | 91611 | 1.3979 | 13.4 | 87159 |
| 19 | noise-like | steady | 77798 | 1.1871 | 6.2 | 76731 |
| 20 | noise-like | steady | 90641 | 1.3831 | 14.7 | 80324 |
| 21 | noise-like | steady | 71668 | 1.0936 | 8.2 | 71222 |
| 22 | noise-like | steady | 89173 | 1.3607 | 15.6 | 80238 |
| 23 | noise-like | steady | 74297 | 1.1337 | 7.8 | 73506 |
| 24 | mixed | remainder | 89508 | 1.3658 | 20.0 | 87642 |
| 25 | noise-like | steady | 75900 | 1.1581 | 8.0 | 75237 |
| 26 | noise-like | steady | 77507 | 1.1827 | 8.4 | 76290 |
| 27 | noise-like | noise | 82583 | 1.2601 | 11.6 | 80402 |
| 28 | mixed | steady | 88365 | 1.3483 | 12.1 | 86379 |
| 29 | noise-like | noise | 74274 | 1.1333 | 4.8 | 73610 |
| 30 | mixed | remainder | 80931 | 1.2349 | 6.2 | 79539 |
| 31 | mixed | steady | 100120 | 1.5277 | 12.9 | 97024 |
| 32 | noise-like | steady | 79237 | 1.2091 | 9.6 | 76604 |
| 33 | coherent | steady | 80971 | 1.2355 | 7.2 | 79689 |
| 34 | noise-like | steady | 78312 | 1.1949 | 6.9 | 75481 |
| 35 | mixed | remainder | 80320 | 1.2256 | 13.3 | 79181 |
| 36 | noise-like | noise | 94290 | 1.4388 | 17.8 | 89033 |
## Archive check (removed)

Before the calibration and validation code was removed, the words were read on the CHIME baseband archive
(pilotproxy `fixed-word` 63e2e27, tag `fixed-word-archive-check`). The dissertation proposal repeats that check
with the coupling above (`data/assembly/fixed_word/`). On the whole era, 8 channels pass both tests within a
10-year budget: 14, 16, 19, 21, 23, 25, 29 and 32, at 1.9 to 3.9 observing years. At the 84% bound of the
coupling, 6 pass: 16, 19, 21, 23, 25 and 32. On the last 12 months none pass, because the faint DTV level
rose on every channel. Those words used the measured `r_c` and null level; the model values here move the
words by at most 0.7% (channel 18), and by at most 0.5% on the eight. The six are the channels of the
example above.

## Open items

- Drift: a guard against a rising faint DTV level, chosen before it is tested.
- Calibration of the words on data.
- Re-measuring `f_c`: the capture term was stable across years on the passing channels (lower at night, so
  the daytime record is on the safe side); the stacked bound was not, hence its largest epoch. Re-measure with
  20 to 40 captures over day and night per transmitter setup, and read each new stack epoch.
- Pathfinder: no forecast applies, and it keeps its existing qualified bundle.
