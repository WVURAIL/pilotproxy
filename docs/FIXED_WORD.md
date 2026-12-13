# Fixed operating word

Each DTV channel has one threshold word, set from the residual power the BAO forecast tolerates, a
coupling rule for the DTV and the detector geometry (`pilot_proxy.fixed_word`). No word is calibrated on
captures, on a run or on the control, and the word does not change when the interference level changes.
Calibrating words on data is future work.

## Coupling

`f_c` is the fraction of the kept shelf power that reaches the map. Geometry bounds the coherence `gamma`
of the DTV across the array at 1. The DTV phase is taken as random from one day to the next, and the survey
averages `N_s = 365` independent phases, one per day of its one retained year (a property of the observing
plan, and conservative: on the captures the phases decorrelate within 15 s). The stacked power of `N_s`
random unit phasors is close to exponential with mean `1/N_s`, so:

- a channel that passes the phase call has `f_c = ln(1 / (1 - P_c)) / N_s = 0.018103`, with
  `P_c = Phi(3) = 0.99865` the one-sided 3-sigma quantile, for the steady test, which must hold on the one survey we get, and `f_n = 1/N_s`, the
  mean, for the noise test, which bounds an expected variance;
- any other channel has `f_c = 1`, `f_n = 1/N_s` and, for the remainder test, `f_s = 1 - 1/N_s`.

The phase call (dissertation-proposal `coupling/phase_call.json`, over the complete capture set) only tests
the random-phase assumption, pass or fail. A channel passes when its temporal factor
`s <= floor / 0.886`, where the floor is the median over capture groups of `0.886 sqrt(sum |g|^2) / sum |g|`,
`0.886 / sqrt(N)` for `N` unit phasors; so `s <= 1/sqrt(N)`. Channels 14, 16, 18, 21, 23, 25, 29, 34 and 36
pass; the other 14 fail. The capture count `N` enters only the call, never `f_c`.

`coupling_rule` in `pilot_proxy/fixed_word.py` is the one place the coupling is set. `fixed-words`
recomputes the call from `s` and the floor and every fraction from the policy values, and refuses inputs
that disagree, a wrong input schema or a duplicate channel key. A channel that passes takes the noise test,
and one that fails the remainder test, as the proposal does. There are no other classes.

## The word

The steady test tolerates the kept shelf `x_s = sqrt(a_lim / (f_c * power_scale))`, with `a_lim` the
power limit (the searched limit, or the shared tolerance of the channel's bins where that is lower) and `power_scale` from the RFIsher channel table. The second test (dissertation
proposal) tolerates a shelf of its own. The wandering power `f_n beta u^2` is added to the thermal noise of
the forecast, and the distance error grows by `g`. A noise-test channel passes when
`g <= A = sqrt(1 + b^2) - 1`, with `b` the bias at the limit at full precision; a remainder-test channel when
`(1 + g)^2 + b_s^2 <= 1 + b^2`, with `b_s = b f_s beta u^2 / a_lim`. The dissertation solves each test on the
direct forecast by bisection (`analytic/inputs/second_test_direct.json`) and records the growth per power `G`
at which the closed forms, `x_n = sqrt(A / (G f_n beta))` and the root of the remainder quadratic, return
that solution; `second_test.json` carries this `G`, so `x_2` here is the direct one. The steady test acts on the mean kept
shelf and the second test, which adds powers, on its mean square. `binding_test` names the test with the
smaller shelf, `x = min(x_s, x_2)`; `set_by` names the bound that stops the next word, which is not always
the same test.

A pilot at the shelf `s` raises the fine ratio of its bin by `delta(s) = 128 * scallop * r_c * s / C_s` over
`mu_0`, with `scallop` the worst response of a bin to a pilot midway between two bins and `r_c` the pilot
passband factor of the channelizer model. `r_c` divides by the noise gain at the references, so the ratio has
the mean `mu_0 (h_c + delta)`, and its excess over the null level `mu_c = mu_0 h_c` is `r = delta / h_c`, with
`h_c` the model noise gain at the target over that at the references (`noise_gain_ratio.json`). The
reference-median term of the variance scales with the square of the mean:
`sigma^2(r) = [1 + 2 r + pi (1 + r)^2 / (4 * 128)] / 2048`. A word `u` keeps such a frame with probability
`P_keep(s; u) = Phi((u / (null_level 2^16) - 1 - r(s)) / (w sigma(r(s))))`, with `w = 1.15` the noise
widening. It is an upper bound for shelves at or above the threshold shelf, where the argument of `Phi` is
negative and a wider real width can only lower the keep rate. Below the threshold shelf it is not, but the
bound uses `P_keep` only above each reference shelf, and every reference shelf of the passing channels lies
above the threshold shelf. A test checks that no word is looser at any width from 1 to 1.15. The null level is `mu_0` of the deployed weights times the model ratio of the target to the
reference noise gain.

For any reference shelf `x_ref`, the mean shelf of the kept frames is at most `x_ref + (F_a / kappa) L`,
with `F_a <= 1` the share of frames at or above `x_ref`, `kappa` the kept fraction and the leakage bound
`L(x_ref; u) = max_{s >= x_ref} (s - x_ref) P_keep(s; u)`. A channel within the observing budget of `B = 5`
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
probability at `x`, `1 - P_keep(x; u)`, is recorded as an outcome. It is 0.800 to 0.864 here, never below
`1 - 1/B = 0.8`, because the term `s = x` of the bound forces `P_keep(x; u) <= 1 / B`; it is not a choice.
It lies near 0.8 where the bound at `x` sets the word, and higher where the mean-square bound at `x_2` stops
the next word first. The bound assumes the worst scallop for every pilot, a
Gaussian fine ratio no wider than `w sigma` and a pilot that traces its shelf.

## Policy values

Not tuned on any outcome: the observing budget of 5 years (`BUDGET_YEARS`), the planned length of CHORD
(Vanderlinde et al. 2019), which is also the `B` of the bound; the noise widening of 1.15 (`WIDTH_FACTOR`),
the 99% upper bound, from a bootstrap over captures, on the robust width of the fine ratio over the
white-input `sigma` (1.145 on the even bins of channel 29's night frames, rounded up; the proposal's
`noise_widening.json`), one value for every channel; and the coupling, `N_s = 365` survey phases
(`SURVEY_PHASES`) at `P_c = Phi(3)` (`COUPLING_LEVEL`). There is no detection probability and no
margin.

## Inputs

`tools/build_fixed_word_inputs.py` writes them into `projects/chime_atsc/fixed_word/` from hashed records of
the dissertation proposal, and refuses, naming the reason, any DTV channel it cannot fill. Each file has a
schema. Only `N`, `s` and the floor are measured, on the captures, and they enter only the phase call; the
archive result in `budget.json` is
read on the archive frames but does not set any word. The power scale is a further input, the packaged
channel table, and the word table records its SHA-256 with those of the files.

| File | Content | Changes when |
| --- | --- | --- |
| `power_limits.json` | power limit `a_lim`: the searched limit or, if lower, the shared tolerance | the forecast changes |
| `coupling.json` | the phase call with `N`, `s` and the floor, `N_s`, the level, `f_c`, `f_n` and the remainder `f_s` | a transmitter setup changes the call, or a policy value changes |
| `second_test.json` | test and bias `b` at the limit at full precision (proposal `analytic/inputs/second_test.json`), growth per power `G` of the direct solve (`analytic/inputs/second_test_direct.json`), `f_n`, the remainder `f_s` | the forecast or the coupling changes |
| `pilot_passband.json` | `r_c` of the channelizer model | the weights or the F-engine change |
| `null_level.json` | `mu_0` of the weights times the model noise-gain ratio | the weights or the F-engine change |
| `noise_gain_ratio.json` | the model noise-gain ratio `h_c` of the target to the references | the weights or the F-engine change |
| `receiver.json` | receiver profile id, SHA-256 and input count, each channel's `mu_0` | the receiver profile or the weights change |
| `budget.json` | the archive result of each word: within budget, cost, `kappa` | the archive check is rerun |

## Live input count

The words assume the 2048 summed inputs of the CHIME receiver profile, recorded as `inputs` in the table
and `summed_inputs` in the bundle; `fixed-words` refuses more inputs than the profile has, and
`bind-fixed-words` a count other than the profile's. Fewer live inputs widen the fine ratio by
`sqrt(2048 / N_live)` and loosen the bound. Re-evaluated at the live count, the binding bound of the five
channels within budget rises by 0.06 to 0.12% per 1% of missing inputs (at 10% missing, 0.7 to 1.4% over
its shelf; in power, about twice that). The widening of 1.15 was measured on real frames, which had bad
inputs of their own, so it may already absorb part of this.

## Commands

`fixed-words` needs scipy (`pip install -e ".[testbench]"`).

    python tools/build_fixed_word_inputs.py --records <dissertation-proposal>/data/assembly \
        --out projects/chime_atsc/fixed_word
    pilot-proxy fixed-words --inputs-dir projects/chime_atsc/fixed_word --summed-inputs 2048 \
        --output projects/chime_atsc/fixed_word/words.json
    pilot-proxy fixed-words ... --worst-case --output .../words_worst_case.json

Export a bundle with the channels to mask and the control, bind it detect-only, run it, then bind it again
with `--qualify` and the report of that run:

    pilot-proxy export-runtime-weight-bundle --receiver-profile configs/receiver_profiles/chime_dtv_fengine.json \
        --detector-core-profile configs/detector_core/pilotproxy_cuda_local_reference_power_ratio.json \
        --weight-coordinate-system post_nyquist_zone_normalization \
        --physical-channel 14 --physical-channel 21 --physical-channel 23 --physical-channel 25 \
        --physical-channel 29 --physical-channel 37 --output-dir exported
    pilot-proxy bind-fixed-words --bundle-dir exported --words projects/chime_atsc/fixed_word/words.json \
        --reviewer "<name>" --epoch "<label of the inputs>" --control-word-q16 76891 --output-dir detect_only
    pilot-proxy bind-fixed-words ... --qualify <report of the detect-only run> --output-dir masked

Each bound channel gets its word as `cfar_multiplier_q16` and a `fixed_word` record with the SHA-256 of the
word file and the table's own digest, and whether a worst-case table or an over-budget channel was allowed.
Only `--qualify` writes the `mask_qualification` record that Kotekan's DtvRfiMask requires before it masks,
with the SHA-256 of the report and the reviewer; without it the bundle is detect-only.

Bind refuses:

- a table of another schema, with missing fields, or whose `table_sha256` does not match its content (an
  edit after `fixed-words`);
- a row without the full record, a word that is not an integer, a budget or widening other than the policy
  values, recorded bounds over their shelves, or a word other than the one its recorded shelves and geometry
  set (recomputed);
- a table for another receiver profile, a `mu_0` other than the bundle's `null_power_ratio`, or a summed-input
  count other than the profile's;
- a bundle without the control (channel 37);
- a worst-case table, unless `--allow-worst-case`;
- a channel over budget, without an archive result for its word, or whose word keeps under `1/B` of
  noise-only frames under the noise model, unless `--allow-over-budget`. The table carries the archive result
  (`within_budget`, `cost_years`), from `budget.json`, and applies it only to the word it was read at.

A refusal, of `bind-fixed-words` or of `fixed-words`, prints one `FAIL: <reason>` line and exits with status 1,
as `pathfinder-words` and `bind-pathfinder-words` do.

The control's word is given. No rule sets it now that nothing is calibrated: it is recorded, and has effect
only with Kotekan's `mask_control`. List every DTV channel that is not bound in `dtv_permanent_mask_freq_ids`;
neither pilotproxy nor Kotekan checks that list, and an unlisted, unbound channel is not masked.

`--worst-case` writes the words of every channel as if it failed the phase call: `f_c = 1`, with its second
test kept at `f_n = 1/N_s` (and `f_s = 1 - 1/N_s`), so no worst-case word is looser than the table of record
(a test checks it). It is a reference: no channel keeps enough frames at it.

## Legacy fields

The block names `pending_campaign` and `calibrated`, and the provenance fields `epochs`, `null_quantile` and
`source_product_sha256`, come from the calibrated path that fixed words replaced; Kotekan reads them, so
they keep their names. A bound word has `status: calibrated`, `null_quantile: null`, the label of its inputs
as its epoch and the word file's SHA-256 as its source. `power_limit_multiplier_q16` is legacy: bundles
calibrated before 2026-12-03 carry it and `v3_word` and Kotekan still prefer it there, so they replay and
run as before. No export or bind writes it, and the validator refuses it beside a `fixed_word` record.

## Words

From the inputs in this repository. `x_s` and `x_2` are the steady and second-test shelves; the bounds are
`kept_shelf_bound` (mean, over `x_s`) and `rms_bound_over_second` (root mean square, over `x_2`).

| Channel | Call | N (captures) | f_c | Binding test | x_s / limit | x_2 / x_s | Mean bound / x_s | RMS bound / x_2 | Set by | Word (Q16) | eta | Word at f_c = 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 14 | pass | 38 | 0.018103 | steady | 7.4 | 5.15 | 0.99996 | 0.19435 | mean | 82760 | 1.2628 | 66759 |
| 15 | fail | 39 | 1 | steady | 1.0 | 1.00 | 0.99916 | 0.99966 | mean square | 66025 | 1.0075 | 66025 |
| 16 | pass | 35 | 0.018103 | noise | 7.4 | 0.35 | 0.35372 | 0.99996 | mean square | 70595 | 1.0772 | 66632 |
| 17 | fail | 56 | 1 | steady | 1.0 | 1.00 | 0.99980 | 0.99944 | mean | 67099 | 1.0238 | 67099 |
| 18 | pass | 38 | 0.018103 | steady | 7.4 | 3.69 | 0.99993 | 0.27101 | mean | 77905 | 1.1887 | 66420 |
| 19 | fail | 84 | 1 | steady | 1.0 | 1.00 | 0.99985 | 0.99972 | mean | 66934 | 1.0213 | 66934 |
| 20 | fail | 44 | 1 | steady | 1.0 | 1.00 | 1.00000 | 0.99871 | mean | 66267 | 1.0112 | 66267 |
| 21 | pass | 34 | 0.018103 | steady | 7.4 | 5.76 | 0.99997 | 0.17376 | mean | 77641 | 1.1847 | 66163 |
| 22 | fail | 38 | 1 | steady | 1.0 | 1.00 | 0.99980 | 0.99850 | mean | 67137 | 1.0244 | 67137 |
| 23 | pass | 34 | 0.018103 | steady | 7.4 | 5.29 | 0.99996 | 0.18894 | mean | 76206 | 1.1628 | 65511 |
| 24 | fail | 24 | 1 | steady | 1.0 | 1.00 | 0.82775 | 0.99967 | mean square | 65323 | 0.9967 | 65323 |
| 25 | pass | 34 | 0.018103 | steady | 7.4 | 5.32 | 0.99996 | 0.18782 | mean | 75530 | 1.1525 | 65608 |
| 26 | fail | 58 | 1 | steady | 1.0 | 1.00 | 0.96085 | 0.99963 | mean square | 66395 | 1.0131 | 66395 |
| 27 | fail | 38 | 1 | steady | 1.0 | 1.00 | 0.95435 | 0.99975 | mean square | 65334 | 0.9969 | 65334 |
| 28 | fail | 80 | 1 | steady | 1.0 | 1.00 | 0.96757 | 0.99961 | mean square | 66115 | 1.0088 | 66115 |
| 29 | pass | 33 | 0.018103 | noise | 7.4 | 0.74 | 0.73649 | 0.99992 | mean square | 72766 | 1.1103 | 65756 |
| 30 | fail | 24 | 1 | remainder | 1.0 | 0.99 | 0.97022 | 0.99968 | mean square | 65863 | 1.0050 | 65863 |
| 31 | fail | 23 | 1 | steady | 1.0 | 1.00 | 0.92310 | 0.99956 | mean square | 65740 | 1.0031 | 65740 |
| 32 | fail | 44 | 1 | steady | 1.0 | 1.00 | 0.69131 | 0.99991 | mean square | 64521 | 0.9845 | 64521 |
| 33 | fail | 36 | 1 | steady | 1.0 | 1.00 | 0.92440 | 0.99974 | mean square | 65953 | 1.0064 | 65953 |
| 34 | pass | 23 | 0.018103 | steady | 7.4 | 5.37 | 0.99997 | 0.18629 | mean | 77767 | 1.1866 | 66258 |
| 35 | fail | 52 | 1 | steady | 1.0 | 1.00 | 0.71178 | 0.99986 | mean square | 64346 | 0.9818 | 64346 |
| 36 | pass | 37 | 0.018103 | steady | 7.4 | 5.75 | 0.99994 | 0.17384 | mean | 74347 | 1.1344 | 64920 |

## Archive result

The words are read on the CHIME baseband archive by pilotproxy `fixed-word` 63e2e27 (tag
`fixed-word-archive-check`; that code is not in this tree). The dissertation proposal reads the kept fraction
`kappa` of each word on the whole archive, with no eras (the dissertation's `analytic/archive.json`, carried
here as `budget.json`). At the words above, 5 channels pass within the
5-year budget: 14, 21, 23, 25 and 29, at 3.48, 2.24, 2.37, 2.75 and 1.98 observing years. The next are 16
(8.49 years) and 18 (12.33 years). The 14 channels that fail the phase call keep no frame at their words. The
largest factor by which `f_c` can grow with a channel still within budget is 2.18 on 14, 4.02 on 21, 3.34 on
23, 2.93 on 25 and 1.95 on 29. On night frames alone and with paired frames the same five stay within budget;
on the last 12 months 21, 23, 25 and 29 do, and 14 does not. A rising DTV level lowers `kappa`, so drift costs exposure, not bias. The five are
the channels of the example above, with the control, channel 37, at its word 76881 (`eta` 1.173) from the same rule.

## Open items

- Drift: the kept fraction falls as the faint DTV level rises; the cause is not identified.
- Calibration of the words on data.
- Repeat the phase call when a transmitter setup changes. Channel 34 passes it by 0.1%
  (`s / (floor / 0.886) = 0.999`).
- Pathfinder: no BAO forecast applies, so no tolerance and no fixed word. Its words come from the night frames of
  the channel-37 control in a detect-only record (`pathfinder-words`, `bind-pathfinder-words`; see
  RUNNING_THE_DETECTOR.md), and a threshold sweep (kept and flagged fraction against the word, on the pilot channels
  and the control) characterizes the detector on CHORD data.
