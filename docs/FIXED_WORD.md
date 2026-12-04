# Fixed operating word

`pilot_proxy.fixed_word` gives each DTV channel one threshold word from the BAO tolerance, the coupling
fraction and the detector geometry. It reads no captures and no control, so it does not change when the
interference level changes. It replaces the calibrated power-limit word; the calibration path is
removed once the results below are recorded.

## Inputs

| Input | Source | Changes when |
| --- | --- | --- |
| checked power limit, power scale | RFIsher channel table and limits | the forecast changes |
| coupling `f_c`, `shelf_cap` | `projects/chime_atsc/coupling.json` | a transmitter or the array layout changes |
| pilot passband factor `r_c`, null level | weights and channelizer passband | the weights or the F-engine change |
| shelf scale `C_s`, inputs, windows | receiver profile | the telescope changes |

## Policy values (PLACEHOLDER)

`DETECTION_PROBABILITY` and `MARGIN_DB` are fixed before any outcome is computed and are not tuned on it.

- Detection probability: PLACEHOLDER
- Margin (dB): PLACEHOLDER
- Date frozen and commit: PLACEHOLDER

## Results at the fixed words (PLACEHOLDER)

| Channel | Word (Q16) | eta | Binding test | Kept (%) | Kept shelf / tolerated | Cost (yr) | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PLACEHOLDER | | | | | | | |

Pooled era and last 12 months are reported separately.

## Commands

Read the acceptance test at the fixed words, on a whole era and on a span of it:

    python tools/fixed_word_outcome.py --scores scores --table channel_table.json --power-limits limits.json \
        --coupling projects/chime_atsc/coupling.json --pilot-passband pilot_passband.json \
        --null-level null_level.json --inputs 2048 --out outcome_era
    python tools/fixed_word_outcome.py ... --start <t0> --stop <t1> --out outcome_last_year
    python tools/fixed_word_outcome.py ... --coupling-field coupling_upper_84 --out outcome_bound

`--start` and `--stop` are in the units of the score cache's frame time. Without `--corrections` the
offset, the selection shift and the margin are read as 0, which reads a channel low: give them for a
result of record.

Bind the words into a bundle that Kotekan masks with. Export a bundle with only the channels that read
"within limit" and the control, then bind it from the outcome of record (run with `--corrections`):

    pilot-proxy export-runtime-weight-bundle --receiver-profile configs/receiver_profiles/chime_dtv_fengine.json \
        --detector-core-profile configs/detector_core/pilotproxy_cuda_local_reference_power_ratio.json \
        --physical-channel 19 --physical-channel 23 --physical-channel 32 --physical-channel 37 --output-dir exported
    pilot-proxy bind-fixed-words --bundle-dir exported --outcome outcome_era/outcome.json \
        --reviewer "<name>" --epoch "<span of the outcome>" --control-word-q16 <word> --output-dir bound

Each bound channel gets its fixed word as `cfar_multiplier_q16`, a `fixed_word` record naming the outcome
report, and the `mask_qualification` record that Kotekan's DtvRfiMask requires, with the report's digest and
the reviewer. The control's word is given; it is recorded and masks only with Kotekan's `mask_control`. A
channel not within the limit is refused: leave it out of the export and list its receiver ID in
`dtv_permanent_mask_freq_ids`, since Kotekan refuses a bound channel that is pending.

Kept fraction against the word, for a telescope with no forecast:

    python tools/threshold_sweep_curve.py --scores scores --channels 18,24,29 --out curves --plot

## Open items

- Closed form of the noise test, to replace the `shelf_cap` input.
- Evidence that `f_c` does not need recalibration: epoch stability, random-phase test, prediction from the
  transmitter census, and the outcome at the upper bound of `f_c`.
- Pathfinder: no forecast applies, so its channels get a threshold sweep (kept fraction against word),
  not a fixed word.
