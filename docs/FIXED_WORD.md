# Fixed operating word

`pilot_proxy.fixed_word` gives each DTV channel one threshold word from the BAO tolerance, the coupling
fraction and the detector geometry. It reads no captures and no control, so it does not change when the
interference level changes. It replaces the calibrated power-limit word; the calibration path is
removed once the results below are recorded.

## Inputs

| Input | Source | Changes when |
| --- | --- | --- |
| checked power limit, power scale | RFIsher channel table and limits | the forecast changes |
| coupling `f_c` and its 84% bound | `projects/chime_atsc/coupling.json` | a transmitter or the array layout changes |
| second test: bias `b`, growth `G`, noise and steady fractions | `projects/chime_atsc/second_test.json` | the forecast, the coupling or the temporal rule changes |
| pilot passband factor `r_c`, null level | weights and channelizer passband | the weights or the F-engine change |
| shelf scale `C_s`, inputs, windows | receiver profile | the telescope changes |

## Policy values

`DETECTION_PROBABILITY` and `MARGIN_DB` are fixed before any outcome is computed and are not tuned on it.

- Detection probability: 0.9
- Margin (dB): 0
- Frozen 2026-12-03; first steady-test run at pilotproxy `fixed-word` 3900c01

## Results at the fixed words (pending the run with the second test)

| Channel | Word (Q16) | eta | Binding test | Kept (%) | Kept shelf / tolerated | Cost (yr) | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PLACEHOLDER | | | | | | | |

Pooled era, last 12 months and the 84% coupling bound are reported separately. A channel passes when
its kept shelf passes the steady test and its second test, and its cost is within the observing budget.

## The second test and the cost

Each word is the smaller of two: the steady test's tolerated shelf, and the shelf at which the second test
(dissertation Section 5.4, Appendix C.5) uses its whole allowance. For a noise-like channel the coupled
noise power is `f_n = gamma^2 <s_b^2>`, the forecast error grows by `g = G f_n beta u^2`, and it passes
when `g <= sqrt(1 + b^2) - 1`, so the shelf is `x_n = sqrt(A / (G f_n beta))`. A mixed or coherent channel
uses the remainder test, with noise fraction `gamma^2 / N` and steady fraction
`min(gamma^2 (s^2 - 1/N), gamma_tot^2)`: it passes when `(1 + g)^2 + b_s^2 <= 1 + b^2`, with
`b_s = b f_s beta u^2 / a_lim`, which has a closed-form shelf as well. `binding_test` names the test that set
the word. The observing cost is `(1 + g)^2 / kappa` survey lengths, against a budget of 10 years by default
(`--budget-years`). The 84% bound scales the noise and steady fractions with the coupling.

## First run, steady test only (2026-12-03, superseded)

Read with schema v1 at 3900c01, before the second test; `bind-fixed-words` refuses these reports.

Inputs: `projects/chime_atsc/fixed_word/`, written by `tools/build_fixed_word_inputs.py` from the records of
the archive study (dissertation-proposal `data/assembly`, with their SHA-256 in `coupling.json`) and the score
cache `v3-rerun-2026-11-23-gate2`. Read with `--corrections`; the reports are in `data/fixed_word/`. Each cell is the steady test at the word, as
upper power over the limit; below 1 passes. "Last 12 months" is the last 12 months of each channel's era.

**The noise test is not read** by `fixed_word_outcome.py`, and `shelf_cap` is null. The words of the
noise-bound channels 14, 16, 18, 27 and 29 come from the steady tolerance alone and overstate what they
tolerate; their passes are not results until the noise test has a closed form.

| Channel | Class | Word (Q16) | eta | Tolerated / limit | Era: kept (%) | Era | Last 12 months | At 84% coupling bound |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 14 (noise test not read) | noise-like | 136754 | 2.0867 | 22.4 | 49.8 | pass (0.36) | pass (0.75) | pass (0.38) |
| 15 | noise-like | 183652 | 2.8023 | 40.9 | 0.0 | < 30 captures | no frame kept | < 30 captures |
| 16 (noise test not read) | noise-like | 89702 | 1.3687 | 8.2 | 45.9 | pass (0.43) | pass (0.83) | pass (0.44) |
| 17 | mixed | 123506 | 1.8846 | 18.2 | 1.0 | pass (0.13) | no frame kept | pass (0.15) |
| 18 (noise test not read) | noise-like | 142059 | 2.1676 | 38.9 | 21.3 | pass (1.00) | **over** (1.04) | **over** (1.10) |
| 19 | noise-like | 77752 | 1.1864 | 6.2 | 47.7 | pass (0.96) | **over** (1.12) | pass (0.97) |
| 20 | noise-like | 97726 | 1.4912 | 18.5 | 0.4 | < 30 captures | < 30 captures | < 30 captures |
| 21 | noise-like | 77428 | 1.1815 | 14.7 | 45.3 | pass (0.54) | **over** (1.47) | pass (0.56) |
| 22 | noise-like | 106053 | 1.6182 | 25.9 | 0.0 | no frame kept | no frame kept | no frame kept |
| 23 | noise-like | 74234 | 1.1327 | 7.8 | 39.5 | pass (0.81) | **over** (2.40) | pass (0.84) |
| 24 | mixed | 89937 | 1.3723 | 20.8 | 0.0 | no frame kept | no frame kept | no frame kept |
| 25 | noise-like | 80062 | 1.2216 | 10.7 | 41.6 | pass (0.53) | **over** (1.93) | pass (0.57) |
| 26 | noise-like | 79689 | 1.2160 | 9.9 | 26.1 | **over** (1.19) | **over** (2.52) | **over** (1.29) |
| 27 (noise test not read) | noise-like | 84256 | 1.2856 | 12.8 | 12.7 | **over** (1.39) | **over** (2.20) | **over** (1.53) |
| 28 | mixed | 88353 | 1.3482 | 12.1 | 0.0 | < 30 captures | < 30 captures | no frame kept |
| 29 (noise test not read) | noise-like | 81904 | 1.2498 | 8.5 | 67.4 | pass (0.49) | pass (0.76) | pass (0.53) |
| 30 | mixed | 112272 | 1.7131 | 17.3 | 0.1 | < 30 captures | no frame kept | < 30 captures |
| 31 | mixed | 111005 | 1.6938 | 16.7 | 0.1 | < 30 captures | no frame kept | < 30 captures |
| 32 | noise-like | 78837 | 1.2030 | 9.6 | 46.2 | pass (0.77) | **over** (1.17) | pass (0.94) |
| 33 | coherent | 80948 | 1.2352 | 7.2 | 0.3 | < 30 captures | no frame kept | < 30 captures |
| 34 | noise-like | 86903 | 1.3260 | 11.1 | 0.0 | no frame kept | no frame kept | no frame kept |
| 35 | mixed | 84249 | 1.2855 | 16.8 | 1.5 | pass (0.86) | no frame kept | pass (0.95) |
| 36 | noise-like | 172173 | 2.6272 | 61.7 | 0.3 | < 30 captures | < 30 captures | < 30 captures |

Summary. On the whole era, 11 channels pass the steady test at their fixed words: 14, 16, 17, 18, 19, 21,
23, 25, 29, 32 and 35 (17 and 35 keep about 1% of frames). On the last 12 months of each era the same words
pass on 14, 16 and 29 only: channels 18, 19, 21, 23, 25 and 32 go over, by 1.04 to 2.40. At the 84% bound of
the coupling, channel 18 goes over and the others keep their era outcome. A fixed word keeps the bound per
frame, but the steady test reads the mean kept shelf, and on the last 12 months that mean is over the limit on
six of the eleven.

## Commands

Read the acceptance test at the fixed words, on a whole era and on a span of it:

    python tools/fixed_word_outcome.py --scores scores --table channel_table.json --power-limits limits.json \
        --coupling projects/chime_atsc/coupling.json --pilot-passband pilot_passband.json \
        --second-test projects/chime_atsc/second_test.json --null-level null_level.json \
        --corrections corrections.json --inputs 2048 --budget-years 10 --out outcome_era
    python tools/fixed_word_outcome.py ... --start <t0> --stop <t1> --out outcome_last_year
    python tools/fixed_word_outcome.py ... --coupling-field coupling_upper_84 \
        --corrections corrections_upper_84.json --out outcome_bound

`--start` and `--stop` are in the units of the score cache's frame time. Without `--corrections` the
offset, the selection shift and the margin are read as 0, which reads a channel low: give them for a
result of record.

Bind the words into a bundle that Kotekan masks with. Export a bundle with only the channels that read
"passes" within the budget and the control, then bind it from the outcome of record (run with `--corrections`):

    pilot-proxy export-runtime-weight-bundle --receiver-profile configs/receiver_profiles/chime_dtv_fengine.json \
        --detector-core-profile configs/detector_core/pilotproxy_cuda_local_reference_power_ratio.json \
        --physical-channel 19 --physical-channel 23 --physical-channel 32 --physical-channel 37 --output-dir exported
    pilot-proxy bind-fixed-words --bundle-dir exported --outcome outcome_era/outcome.json \
        --reviewer "<name>" --epoch "<span of the outcome>" --control-word-q16 <word> --output-dir bound

Each bound channel gets its fixed word as `cfar_multiplier_q16`, a `fixed_word` record naming the outcome
report, and the `mask_qualification` record that Kotekan's DtvRfiMask requires, with the report's digest and
the reviewer. The control's word is given; it is recorded and masks only with Kotekan's `mask_control`. A
channel that does not pass within the budget is refused: leave it out of the export and list its receiver ID in
`dtv_permanent_mask_freq_ids`, since Kotekan refuses a bound channel that is pending.

Kept fraction against the word, for a telescope with no forecast:

    python tools/threshold_sweep_curve.py --scores scores --channels 18,24,29 --out curves --plot

## Open items

- Drift: on the last 12 months channels 23 and 25 kept shelves 1.56 and 1.33 times their tolerance at the
  steady test, because the faint DTV level rose. A fixed word bounds each kept frame's pilot, not the mean
  shelf, so a channel whose faint population grows needs a guard (see the design note).
- Evidence that `f_c` does not need recalibration: epoch stability, random-phase test, prediction from the
  transmitter census, and the outcome at the upper bound of `f_c`.
- Pathfinder: no forecast applies, so its channels get a threshold sweep (kept fraction against word),
  not a fixed word.
