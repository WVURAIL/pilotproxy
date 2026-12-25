# Fixed operating word

On CHIME each DTV channel has one threshold word, set from the residual power the BAO forecast tolerates, a
coupling rule for the DTV and the detector geometry (`pilotproxy.fixed_word`). No fixed word is calibrated on
detector scores, of captures, of a run or of the control, and the word does not change when the interference
level changes. Four inputs are read from recordings (Inputs below). Calibrating CHIME's words on data is future
work. The Pathfinder's words are set another way ([RUNNING_THE_DETECTOR.md](RUNNING_THE_DETECTOR.md)).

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

`coupling_rule` in `pilotproxy/fixed_word.py` is the one place the coupling is set. `fixed-words`
recomputes the call from `s` and the floor and every fraction from the policy values, and refuses inputs
that disagree, a wrong input schema or a duplicate channel key. A channel that passes takes the noise test,
and one that fails the remainder test, as the proposal does. There are no other classes.

## The word

The steady test tolerates the kept shelf `x_s = sqrt(a_lim / (f_c * power_scale))`, with `a_lim` the
power limit (the searched limit, or the shared tolerance of the channel's bins where that is lower) and `power_scale` from the RFIsher channel table. The second test (dissertation
proposal) tolerates a shelf of its own. The wandering power `f_n beta u^2` is added to the thermal noise of
the forecast, and the distance error grows by `g`. The test holds the error at the acceptance criterion
`zeta` of the power limits (`|b_d|/sigma_d <= zeta`, `zeta = 1`): a bias of `zeta` errors raises the
root-mean-square error by `sqrt(1 + zeta^2)`. A noise-test channel passes when
`g <= A = sqrt(1 + zeta^2) - 1`, the same on every channel; a remainder-test channel when
`(1 + g)^2 + b_s^2 <= 1 + zeta^2`, with `b_s = b f_s beta u^2 / a_lim` and `b` the bias at the limit, the
smallest magnitude over the quadrature orders (4, 8), (8, 16) and (16, 32) of the finite fit, at full
precision. The dissertation solves each test on the
direct forecast by bisection (`analytic/inputs/second_test_direct.json`) and records the growth per power `G`
at which the closed forms, `x_n = sqrt(A / (G f_n beta))` and the root of the remainder quadratic, return
that solution; `second_test.json` carries this `G`, so `x_2` here is the direct one. The steady test acts on the mean kept
shelf and the second test, which adds powers, on its mean square. `binding_test` names the test with the
smaller shelf, `x = min(x_s, x_2)`; `set_by` names the bound that stops the next word, which is not always
the same test.

A pilot at the shelf `s` raises the fine ratio of its bin by `delta(s) = 128 * scallop * r_c * s / C_s` over
`mu_0`, with `scallop` the worst response of a bin to a pilot midway between two bins and `r_c` the pilot
passband factor as the detector reads the pilot, `r_c = t_c l_c (1 - lambda_c) / n_c`: `t_c` the tone gain of
the channelizer model at the measured pilot line, `l_c` the response of the stored four-bit target weight at
that line, `lambda_c` the most that a pilot in the target band raises the reference per unit rise of the peak
(at most 7.7e-4), and `n_c` the noise gain at the references of the recorded spectrum of the control channel,
which includes the four-bit quantization noise that every recorded frame carries (the dissertation's
`pilot_passband.json`, `detector`). `r_c` divides by the noise gain at the references, so the ratio has
the mean `mu_0 (h'_c + delta)`, and its excess over the null level `mu_c = mu_0 h'_c` is `r = delta / h'_c`, with
`h'_c = h_c (1 + eps_min)` (`noise_gain_ratio.json`): `h_c` the model noise gain at the target over that at the
references, and `1 + eps_min` the lowest null of the 256 fine bins of the band over the band mean. The channelizer
correlates adjacent windows, so bin `b` carries `1 + eps_b` times the band-mean noise, with
`eps_b = 2 (127/128) Re[C_1 exp(2 pi i b / 256)] / q` from the channelizer model; the lowest bin is the worst
case over where the pilot line sits, as the worst scallop is. The
reference-median term of the variance scales with the square of the mean:
`sigma^2(r) = [1 + 2 r + pi (1 + r)^2 / (4 * 128)] / 2048`. A word `u` keeps such a frame with probability
`P_keep(s; u) = Phi((u / (null_level 2^16) - 1 - r(s)) / (w sigma(r(s))))`, with `w = 1.15` the noise
widening. It is an upper bound for shelves at or above the threshold shelf, where the argument of `Phi` is
zero or negative: a wider width raises the keep rate there, so the widened `P_keep` bounds the keep rate of
every real width up to `w`. Below the threshold shelf the widened `P_keep` can understate the keep rate, and
some reference shelves of the mean-square bound lie there, so the certificate counts every frame below the
threshold shelf as kept. A test checks that no word is looser at any width from 1 to 1.15. The null level is `mu_0` of the deployed weights times
`h'_c`.

For any reference shelf `x_ref`, the mean shelf of the kept frames is at most `x_ref + (F_a / kappa) L`,
with `F_a <= 1` the share of frames at or above `x_ref`, `kappa` the kept fraction and the leakage bound
`L(x_ref; u) = sup over x_ref <= s <= x_cap of (s - x_ref) P_keep(s; u)`. It is a supremum because the
certificate counts `P_keep` as one below the threshold shelf: the count steps down there, and the least upper
bound can be the limit from below the step. A channel within the observing budget of
`B = 5` years keeps `kappa >= 1 / B`. The mean square of the kept shelf is bounded the same way, with
`L_2(x_ref; u) = sup over x_ref <= s <= x_cap of (s^2 - x_ref^2) P_keep(s; u)`. The mean is over the population
of frames, of any distribution of shelves up to `x_cap`. The word is the loosest one this guarantee allows on the shelf
grid below: the largest integer `u` with both

    min over x_ref in (0, x_s] of [x_ref + B L(x_ref; u)] <= x_s            (steady shelf, mean)
    min over x_ref in (0, x_2] of [x_ref^2 + B L_2(x_ref; u)] <= x_2^2      (second-test shelf, mean square)

Every channel within budget then keeps a mean shelf within `x_s` and a mean square within `x_2^2`, and every
test holds, with no archive data (dissertation proposal Section 5.2, `scripts/analytic_words.py`). `set_by`
names the bound that stops the next word. Raising a word keeps more frames, so the stored word keeps the most
frames of the words the grid admits. The observing cost also depends on the growth `g`, which takes the
mean-square bound where that exceeds `x_tol^2` and can rise with the word.

Each bound runs on a grid in steps of `0.01 w sigma` at its shelf, from `80 w sigma` below it to `40 w sigma`
above it, and every fifth point up to the shelf is a candidate `x_ref`. `L` rises with `u`, so `u` is found by
bisection on the integers, between 20 widened sigmas below and 5 above the mean of a pilot at `x`.

The shelves run up to `x_cap = 1e4`, 40 dB above the receiver noise (`SHELF_CAP`), far above the shelf of any
recorded frame. `P_keep` falls with the shelf towards `Phi(-sqrt(4 R N_in / pi) / w) = Phi(-502)`, which is not
zero, so `(s - x_ref) P_keep` has no maximum over all shelves and the bound needs a cap. Between the end of the
grid and the cap the certificate uses only that `P_keep` falls with the shelf: it is at most its value at the
end of the grid, which adds less than `1e-100` of the allowed moment on every stored word. The cap is not a
delicate choice: any value up to `1e5` gives the same.

The grid proposes the word and `certify_word` decides it: it refines the reference shelf, finds each maximum
over the continuum of shelves up to the cap and counts a frame below the threshold shelf as kept. It is the
tighter of the two, so it also admits 1 word above the stored one on channels 21, 22 and 33, 2 on channel 35
and 3 on channel 32.
The stored word stays the largest the grid admits, one rule for every channel; the difference is at most 5
parts in 100 000 of the word.

No detection or false-alarm probability is chosen; a false alarm only costs exposure. The detection
probability at `x`, `1 - P_keep(x; u)`, is recorded as an outcome. It is 0.800 to 0.805 here, never below
`1 - 1/B = 0.8`, because the term `s = x` of the bound forces `P_keep(x; u) <= 1 / B`; it is not a choice.
It lies near 0.8 where the bound at `x` sets the word, as on every channel here, and higher where the
mean-square bound at `x_2` stops the next word first. The bound assumes the worst scallop for every pilot, a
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
the dissertation proposal, whose repository is private, and refuses, naming the reason, any DTV channel it
cannot fill. Each file has a schema. Four inputs are read from recordings: `N`, `s` and the floor, on the
captures, which enter only the phase call; the frequency of each pilot line and the noise spectrum of the
control channel, which enter `r_c`; and the width behind the noise widening (Policy values). None is a
detector score at a word. The archive result in `budget.json` is read on the archive frames but does not set
any word. The power scale is a further input, the packaged channel table, and the word table records its
SHA-256 with those of the files.

| File | Content | Changes when |
| --- | --- | --- |
| `power_limits.json` | power limit `a_lim`: the searched limit or, if lower, the shared tolerance | the forecast changes |
| `coupling.json` | the phase call with `N`, `s` and the floor, `N_s`, the level, `f_c`, `f_n` and the remainder `f_s` | a transmitter setup changes the call, or a policy value changes |
| `second_test.json` | test, the criterion `zeta` and, on a remainder channel, the bias `b` at the limit, the smallest over the quadrature orders, at full precision (`analytic/inputs/second_test.json`), growth per power `G` of the direct solve (`analytic/inputs/second_test_direct.json`), `f_n`, the remainder `f_s` | the forecast, the criterion or the coupling changes |
| `pilot_passband.json` | `r_c` as the detector reads the pilot: channelizer tone gain at the measured pilot line, stored four-bit target weight, reference leak, noise gain of the recorded control spectrum | the weights, the F-engine or the recorded control spectrum change |
| `null_level.json` | `mu_0` of the weights times `h_c (1 + eps_min)` | the weights or the F-engine change |
| `noise_gain_ratio.json` | `h_c (1 + eps_min)`: the model noise-gain ratio of the target to the references times the lowest bin null of the band | the weights or the F-engine change |
| `receiver.json` | receiver profile id, SHA-256 and input count, each channel's `mu_0` | the receiver profile or the weights change |
| `budget.json` | the archive result of each word: within budget, cost, `kappa` | the archive check is rerun |

## Live input count

The words assume the 2048 summed inputs of the CHIME receiver profile, recorded as `inputs` in the table
and `summed_inputs` in the bundle; `fixed-words` refuses more inputs than the profile has, and
`bind-fixed-words` a count other than the profile's. Fewer live inputs widen the fine ratio by
`sqrt(2048 / N_live)` and loosen the bound. Re-evaluated at the live count, the binding bound of the six
channels within budget rises by 0.05 to 0.07% per 1% of missing inputs (at 10% missing, 0.5 to 0.8% over
its shelf; in power, about twice that). The widening of 1.15 was measured on real frames, which had bad
inputs of their own, so it may already absorb part of this.

## Commands

`fixed-words` needs scipy (`pip install -e ".[testbench]"`).

    python tools/build_fixed_word_inputs.py --records <dissertation-proposal>/data/assembly \
        --out projects/chime_atsc/fixed_word
    pilotproxy fixed-words --inputs-dir projects/chime_atsc/fixed_word --summed-inputs 2048 \
        --output projects/chime_atsc/fixed_word/words.json
    pilotproxy fixed-words ... --worst-case --output .../words_worst_case.json

Export a bundle with the channels to mask and the control, bind it detect-only, run it, then bind it again
with `--qualify` and the report of that run:

    pilotproxy export-runtime-weight-bundle --receiver-profile configs/receiver_profiles/chime_dtv_fengine.json \
        --detector-core-profile configs/detector_core/pilotproxy_cuda_local_reference_power_ratio.json \
        --weight-coordinate-system post_nyquist_zone_normalization \
        --physical-channel 14 --physical-channel 16 --physical-channel 21 --physical-channel 23 \
        --physical-channel 25 --physical-channel 29 --physical-channel 37 --output-dir exported
    pilotproxy bind-fixed-words --bundle-dir exported --words projects/chime_atsc/fixed_word/words.json \
        --reviewer "<name>" --epoch "<label of the inputs>" --control-word-q16 76862 --output-dir detect_only
    pilotproxy bind-fixed-words ... --qualify <report of the detect-only run> --output-dir masked

Each bound channel gets its word as `cfar_multiplier_q16` and a `fixed_word` record with the SHA-256 of the
word file and the table's own digest, and whether a worst-case table or an over-budget channel was allowed.
Only `--qualify` writes the `mask_qualification` record that Kotekan's DtvRfiMask requires before it masks,
with the SHA-256 of the report and the reviewer; without it the bundle is detect-only. The report is the
`report.json` of `tools/report_chime_fixed_words.py --epoch <the bind's --epoch>` on the detect-only run: bind
refuses an empty or other file, the report of another table (its `table_sha256`) or of another epoch or none,
and a report without a result over tested frames for each bound channel at its word and on its receiver
channel (`freq_id`, the bundle's `receiver_channel_id`).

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
  (`within_budget`, `cost_years`), from `budget.json`, and applies it only to the word it was read at and
  only while the inputs still give its cost, `(1 + g)^2 / kappa` with `g = G f_n P_s max(x_tol^2, M_2)`.
  `fixed-words` refuses a `budget.json` row whose `within_budget` is not a JSON boolean, whose cost is not
  finite and positive (or null exactly at `kappa` 0), or whose `within_budget` does not follow from its cost.

A refusal, of `bind-fixed-words` or of `fixed-words`, prints one `FAIL: <reason>` line and exits with status 1,
as `pathfinder-words` and `bind-pathfinder-words` do.

The committed tables are the tables of record. `table_sha256` covers every field, and one of them,
`noise_flag_rate`, is `1 - Phi(z)^128`, a difference that carries the rounding of the C library's error function.
Python 3.12 regenerates both tables bit for bit (a test checks it). Under Python 3.14 three values of
`noise_flag_rate` move by `1.4e-14`, which changes the digest of a regenerated `words.json` and no word. A table
regenerated in another environment does not replace the committed one.

The control's word is given on the command line, because the table holds the 23 television channels only. Its
word of record is 76862, which the same rule gives channel 37 (Archive result below). It is recorded, and has
effect only with Kotekan's `mask_control`. A DTV channel that is not bound is not masked. Kotekan's
`dtv_permanent_mask_freq_ids`, which with `dtv_apply_mask` clears every sample of the listed receiver
frequency IDs, is read only by the F-engine template `config/fengine/chord.j2`. To mask a whole DTV channel,
each node lists the channel's receiver IDs that it holds. The CHIME and Pathfinder templates do not pass it.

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
| 14 | pass | 38 | 0.018103 | steady | 7.4 | 8.24 | 0.99995 | 0.12139 | mean | 83349 | 1.2718 | 66773 |
| 15 | fail | 39 | 1 | steady | 1.0 | 1.84 | 0.99971 | 0.54250 | mean | 65812 | 1.0042 | 65812 |
| 16 | pass | 35 | 0.018103 | steady | 7.4 | 8.31 | 0.99999 | 0.12027 | mean | 82627 | 1.2608 | 66515 |
| 17 | fail | 56 | 1 | steady | 1.0 | 1.89 | 0.99978 | 0.52791 | mean | 67001 | 1.0224 | 67001 |
| 18 | pass | 38 | 0.018103 | steady | 7.4 | 9.02 | 0.99996 | 0.11083 | mean | 77178 | 1.1776 | 66041 |
| 19 | fail | 84 | 1 | steady | 1.0 | 1.40 | 0.99989 | 0.71389 | mean | 66778 | 1.0190 | 66778 |
| 20 | fail | 44 | 1 | steady | 1.0 | 1.00 | 0.99967 | 0.99759 | mean | 66171 | 1.0097 | 66171 |
| 21 | pass | 34 | 0.018103 | steady | 7.4 | 5.77 | 0.99993 | 0.17345 | mean | 77162 | 1.1774 | 65780 |
| 22 | fail | 38 | 1 | steady | 1.0 | 1.01 | 0.99966 | 0.99439 | mean | 67042 | 1.0230 | 67042 |
| 23 | pass | 34 | 0.018103 | steady | 7.4 | 9.72 | 1.00000 | 0.10289 | mean | 76026 | 1.1601 | 65363 |
| 24 | fail | 24 | 1 | steady | 1.0 | 1.53 | 0.99998 | 0.73859 | mean | 65218 | 0.9951 | 65218 |
| 25 | pass | 34 | 0.018103 | steady | 7.4 | 11.38 | 0.99999 | 0.08791 | mean | 75483 | 1.1518 | 65538 |
| 26 | fail | 58 | 1 | steady | 1.0 | 1.42 | 0.99994 | 0.72707 | mean | 66233 | 1.0106 | 66233 |
| 27 | fail | 38 | 1 | steady | 1.0 | 1.61 | 0.99955 | 0.64303 | mean | 65238 | 0.9955 | 65238 |
| 28 | fail | 80 | 1 | steady | 1.0 | 2.06 | 0.99975 | 0.49618 | mean | 66161 | 1.0095 | 66161 |
| 29 | pass | 33 | 0.018103 | steady | 7.4 | 8.30 | 0.99993 | 0.12043 | mean | 75723 | 1.1554 | 65491 |
| 30 | fail | 24 | 1 | steady | 1.0 | 3.26 | 0.99949 | 0.31257 | mean | 65738 | 1.0031 | 65738 |
| 31 | fail | 23 | 1 | steady | 1.0 | 2.20 | 0.99948 | 0.48261 | mean | 65751 | 1.0033 | 65751 |
| 32 | fail | 44 | 1 | steady | 1.0 | 1.73 | 0.99981 | 0.73643 | mean | 64524 | 0.9846 | 64524 |
| 33 | fail | 36 | 1 | steady | 1.0 | 1.48 | 0.99944 | 0.71874 | mean | 65948 | 1.0063 | 65948 |
| 34 | pass | 23 | 0.018103 | steady | 7.4 | 7.19 | 0.99995 | 0.13899 | mean | 77807 | 1.1872 | 66151 |
| 35 | fail | 52 | 1 | steady | 1.0 | 1.26 | 0.99994 | 0.98442 | mean | 64376 | 0.9823 | 64376 |
| 36 | pass | 37 | 0.018103 | steady | 7.4 | 7.87 | 0.99993 | 0.12700 | mean | 74433 | 1.1358 | 64855 |

## Archive result

The words are read on the CHIME baseband archive by pilotproxy `fixed-word` 63e2e27 (tag
`fixed-word-archive-check`; that code is not in this tree). The dissertation proposal reads the kept fraction
`kappa` of each word on the whole archive, with no eras (the dissertation's `analytic/archive.json`, carried
here as `budget.json`). At the words above, 6 channels pass within the
5-year budget: 14, 16, 21, 23, 25 and 29, at 3.41, 2.47, 2.29, 2.38, 2.76 and 1.71 observing years. The next
are 18 (13.32 years) and 34 (199.14 years). The 14 channels that fail the phase call keep no frame at their
words. The largest factor by which `f_c` can grow with a channel still within budget is 2.31 on 14, 6.27 on
16, 3.55 on 21, 3.19 on 23, 2.88 on 25 and 3.38 on 29. On night frames alone, with paired frames and on the
last 12 months, each taken alone, the same six stay within budget; channel 14 does so on the last 12 months at
4.92 years, close to the limit. These three results are the dissertation's, each for one condition, and none
is a result for their combinations. A rising
DTV level lowers `kappa`, so drift costs exposure, not bias. The same rule gives the control, channel 37, the
word 76862 (`eta` 1.173). Kotekan's CHIME bundle `chime-fixed-word-03c20ced` (kotekan#1995) binds the six
channels and the control at these words, detect-only. It is built with the commands above. The words of
pilotproxy b94ecb0 took `r_c` from the channelizer model alone. On the six channels they are 41 to 419 counts
higher.

## Open items

- Drift: the kept fraction falls as the faint DTV level rises; the cause is not identified.
- Calibration of the words on data.
- Repeat the phase call when a transmitter setup changes. Channel 34 passes it by 0.1%
  (`s / (floor / 0.886) = 0.999`).
- Pathfinder: no BAO forecast applies, so no tolerance and no fixed word. Its words come from the night frames of
  the channel-37 control in a detect-only record (`pathfinder-words`, `bind-pathfinder-words`; see
  RUNNING_THE_DETECTOR.md), and a threshold sweep (kept and flagged fraction against the word, on the pilot channels
  and the control) characterizes the detector on CHORD data.
