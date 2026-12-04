# Design note: from calibrated thresholds to a fixed word

Status: proposed, December 2026. The steady test has been run (2026-12-03); the full results wait for the
run with the second test.

## The problem

The BAO threshold of each channel was selected on that channel's pooled archive era: the word that keeps
the most frames while the kept shelf stays within the forecast's limit. On the last 12 months of each era
none of the 14 frozen words stayed within its bounds (four had too few captures to test). On the captures
before those 12 months all nine candidates passed at the same words. The detector and the test work when
the interference is stable; what does not hold is one selected word per era, because the interference
level drifts.

Re-selecting the word whenever the level drifts needs a recorded control, fine powers, an era rule, a test
on held-out captures and a reviewer. That loop is hard to run while the telescope's state is changing.

## The idea

Set the word from quantities that do not drift with the interference level:

1. the tolerated shelf of the forecast, `x_tol = sqrt(limit / (f_c * power_scale))`;
2. the rise that a pilot at that shelf gives the fine ratio of its bin, `delta = M * scallop * r_c * x_tol / C_s`;
3. the word that flags such a frame with a stated probability.

A frame whose pilot is at the tolerated level is then flagged by design, so the kept frames are mostly
below tolerance. The bias requirement is met by construction, not estimated from an archive.

## Why the coupling is essential

At full coupling (`f_c = 1`) the tolerated shelf is the shelf limit, which is 2.9 to 8.8 dB below what one
frame can detect. A word aimed there sits inside the noise and flags nearly every frame. With the measured
coupling the tolerated shelf is several times the limit and the word clears the noise. The fixed word is
only usable because of the coupling measurement, and most of that comes from the temporal factor.

## What still has to be measured

| Input | Measured how often | Notes |
| --- | --- | --- |
| coupling `f_c` and its bound | once, then when a transmitter or the array changes | a few dozen baseband captures with gain solutions |
| second test: `G`, noise and steady fractions | with `f_c` | `b` from the forecast (Table A.6); closed form in `second_test_shelf` |
| pilot passband factor `r_c`, null level | when weights or the F-engine change | from the control spectrum and the weights |

What is no longer needed for a threshold: the threshold sweep as a selection, the era rule, the default
word (control quantile, false-discovery rate, knee), the night restriction, and the calibrate, test and
qualify steps.

## What a fixed word does not give

- **The outcome.** How many frames a word keeps, and the observing cost, depend on how often DTV is strong.
  They are measured with `tools/fixed_word_outcome.py`, on the era and on its last 12 months.
- **A guarantee on the mean.** The word bounds the pilot of each kept frame with a stated probability. It
  does not bound the mean shelf of the kept frames exactly.
- **Independence from the pilot-to-shelf ratio.** It assumes the pilot traces the shelf.
- **A word for the Pathfinder.** No forecast applies there. Its channels get the kept fraction against the
  word (`tools/threshold_sweep_curve.py`), which needs the per-frame peak and median alone.

## Policy values

`DETECTION_PROBABILITY` and `MARGIN_DB` are fixed and recorded before any outcome is computed, and are not
adjusted afterwards. Adjusting them on the outcome would be the calibration this design removes.

## Evidence that the coupling needs no recalibration (to do)

1. Epoch stability: the coupling from the 2020 captures against the 2026 dumps, with bootstrap intervals.
2. Random-phase test: a Rayleigh test on capture phases, and the temporal factor against the number of
   captures on held-out data.
3. Prediction from geometry: the redundant coupling predicted from the transmitter bearings of
   `data/census/census.csv` and the array layout, compared with the measurement. If it holds, the trigger
   for a new measurement is a change in the census.
4. Bound sensitivity: the outcome at `f_c`, at its 84% bound, and with the shelf coupled 2.5 times more
   strongly than the pilot.

## Provisional words (not results)

From the values printed in the dissertation, with every null level set to 1 and the worst scalloping:

| Channel | Fixed eta | Archive-selected eta | Binding test |
| --- | --- | --- | --- |
| 19 | 1.179 | 1.201 | steady |
| 21 | 1.177 | 1.299 | steady |
| 23 | 1.140 | 1.174 | steady |
| 25 | 1.224 | 1.404 | steady |
| 32 | 1.203 | 1.256 | steady |

Channels 14, 16, 18, 27 and 29 were bound by the noise test when the words were selected on the archive.
The word now takes the second test's shelf in closed form (`second_test_shelf`), so those channels are no
longer read at the steady formula alone.

## First run: the steady test (2026-12-03)

At detection probability 0.9 and margin 0 dB, on the pooled era, channels 19, 21, 23, 25 and 32 passed the
steady test (19: eta 1.186, 47.7% of frames kept). On the last 12 months:

- 19 and 32 stay within the limit on the point estimate (0.63 and 0.68 of it) and fail only on the margin
  at the upper bound; 21 sits at 0.97.
- 23 and 25 go over on the point estimate (1.56 and 1.33). Their faint DTV level rose, and a word that
  bounds each kept frame's pilot does not bound the mean of many faint frames. "Met by construction"
  holds for the strong frames only; a channel whose faint population drifts up still fails.
- 14, 16 and 29 pass the steady test (upper 0.75 to 0.83), but their noise test had not been read, and
  their words are above the archive-selected ones where that test was limiting.
- 17 and 35 keep about 1% of frames, which is over any budget; 18 sits at 0.997 and fails at the coupling
  bound.

Possible guards for drift, to be decided before they are tried, not after: a lower word on the faint
population (a second detection probability), or a running mean of the kept shelf as a monitor that takes a
channel out of the mask.

## Order of work

1. Apply the fixed-word patches (module, outcome tool, sweep curve, documents). Nothing is removed.
2. Fill `projects/chime_atsc/coupling.json` and the null levels. Freeze the policy values.
3. Fill `projects/chime_atsc/second_test.json`. Run the outcome, with the second test and the budget, on
   the era, on the last 12 months and at the coupling bound. Record it in `docs/FIXED_WORD.md`.
4. Bind the passing channels with `bind-fixed-words` and run the bundle detect-only, then masked.
5. Remove the calibration path.

## How a fixed word reaches Kotekan

Kotekan needs no code change. Its detector stage reads the `cfar_multiplier_q16` of a `fine_decision_v3`
channel with status `calibrated`, and its DtvRfiMask stage masks only when each such channel carries a
`mask_qualification` record with a 64-hex digest and a reviewer. It does not read what the digest is of.
`bind-fixed-words` writes the fixed word there, and the digest of the fixed-word outcome report, which is
the test that qualifies the channel. The validator accepts a calibrated channel with no null quantile only
when it carries the `fixed_word` record, whose word must equal `cfar_multiplier_q16`.

Before step 5:

- `bundle_calibration.py` holds the run readers that `run_scores`, `run_plans`, `run_spectrogram`,
  `input_counts`, `process_run` and `operating_policy` import. They move to their own module first.
- The acceptance test (`power_limit_word`, `characterization/threshold_rule`) stays. It is how the outcome
  at a fixed word is read.
- The Pathfinder has no tolerance, so it has no fixed word. Its existing qualified bundle keeps working;
  a new Pathfinder word after step 5 needs a binding from a given word (PLACEHOLDER: decide whether
  `bind-fixed-words` takes given words for a telescope with no forecast).

To be removed in step 5: `calibrate_bundle`, `test_bundle`, `qualify_bundle` and their helpers,
`false_discovery.py`, `sun.py`, `process_run.py`, `tools/calibration_length.py`, the matching commands and
tests, and `CALIBRATION_RUNBOOK.md`, `AUTOMATIC_RECALIBRATION.md`, `PATHFINDER_RECALIBRATION.md` and the
calibration steps of `OPERATOR_HANDOFF.md` and `RUNNING_THE_DETECTOR.md`. On kotekan, `dtv_calibration_mode`
is no longer needed for thresholds; confirm first that the peak and median are written without it.
