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

Kept fraction against the word, for a telescope with no forecast:

    python tools/threshold_sweep_curve.py --scores scores --channels 18,24,29 --out curves --plot

## Open items

- Closed form of the noise test, to replace the `shelf_cap` input.
- Evidence that `f_c` does not need recalibration: epoch stability, random-phase test, prediction from the
  transmitter census, and the outcome at the upper bound of `f_c`.
- Pathfinder: no forecast applies, so its channels get a threshold sweep (kept fraction against word),
  not a fixed word.
