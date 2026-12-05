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

- a channel that passes the phase call has `f_c = ln(1 / (1 - 0.999)) / N_s = ln(1000) / 365 = 0.018925`,
  the 0.999 quantile, for the steady test, which must hold on the one survey we get, and `f_n = 1/N_s`, the
  mean, for the noise test, which bounds an expected variance;
- any other channel has `f_c = 1`, `f_n = 1/N_s` and, for the remainder test, `f_s = 1 - 1/N_s`.

The phase call (dissertation-proposal `coupling/phase_call.json`, over the complete capture set) only tests
the random-phase assumption, pass or fail. A channel passes (is called noise-like) when its temporal factor
`s <= floor / 0.886`, where the floor is the median over capture groups of `0.886 sqrt(sum |g|^2) / sum |g|`,
`0.886 / sqrt(N)` for `N` unit phasors; so `s <= 1/sqrt(N)`. Channels 14, 16, 18, 21, 23, 25, 29, 34 and 36
pass; the other 14 fail. The capture count `N` enters only the call, never `f_c`.

`coupling_rule` in `pilot_proxy/fixed_word.py` is the one place the coupling is set. `fixed-words`
recomputes the call from `s` and the floor and every fraction from the policy values, and refuses inputs
that disagree, a wrong input schema or a duplicate channel key. A channel that passes takes the noise test;
one that fails takes the remainder test, except the seven the forecast gives a noise test (15, 19, 20, 22,
26, 27 and 32, listed in `noise_test_mixed`), as the proposal does.

## The word

The steady test tolerates the kept shelf `x_s = sqrt(a_lim / (f_c * power_scale))`, with `a_lim` the
checked power limit and `power_scale` from the RFIsher channel table. The second test (dissertation
Section 5.4, Appendix C.5) tolerates a shelf of its own. For a noise-test channel the forecast error grows
by `g = G f_n beta u^2`, and the test passes when `g <= sqrt(1 + b^2) - 1`, so `x_n = sqrt(A / (G f_n beta))`.
A remainder-test channel passes when `(1 + g)^2 + b_s^2 <= 1 + b^2`, with `b_s = b f_s beta u^2 / a_lim`,
which also has a closed-form shelf. Its `G` comes from a reference forecast at the rule power
`P_ref = a_lim / (N_s - 1)`, the wandering part of a kept power whose steady part `1 - 1/N_s` reaches `a_lim`
(dissertation-proposal `analytic/inputs/remainder_reference.json`). The steady test acts on the mean kept
shelf and the second test, which adds powers, on its mean square. `binding_test` names the test with the
smaller shelf, `x = min(x_s, x_2)`; `set_by` names the bound that stops the next word, which is not always
the same test.

A pilot at the shelf `s` raises the fine ratio of its bin by `delta(s) = 128 * scallop * r_c * s / C_s`,
with `scallop` the worst response of a bin to a pilot midway between two bins and `r_c` the pilot passband
factor of the channelizer model. A word `u` keeps such a frame with probability
`P_keep(s; u) = Phi((u / (null_level 2^16) - 1 - delta(s)) / (w sigma(delta(s))))`, with `w = 1.25` the noise
widening. It is an upper bound for shelves at or above the threshold shelf, where the argument of `Phi` is
negative and a wider real width can only lower the keep rate. Below the threshold shelf it is not, but the
bound uses `P_keep` only above each reference shelf, and every reference shelf of the passing channels lies
above the threshold shelf. A test checks that no word is looser at any width from 1 to 1.25. The null level is `mu_0` of the deployed weights times the model ratio of the target to the
reference noise gain.

For any reference shelf `x_ref`, the mean shelf of the kept frames is at most `x_ref + (F_a / kappa) L`,
with `F_a <= 1` the share of frames at or above `x_ref`, `kappa` the kept fraction and the leakage bound
`L(x_ref; u) = max_{s >= x_ref} (s - x_ref) P_keep(s; u)`. A channel within the observing budget of `B = 10`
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
probability at `x`, `1 - P_keep(x; u)`, is recorded as an outcome. Where the bound at `x` sets the word it
comes out at 0.9000 to 0.9001, because the term `s = x` of the bound forces `P_keep(x; u) <= 1 / B`: it is
`1 - 1/B`, not a choice. On 24 and 35 the mean-square bound at `x_2` sets the word while `x = x_s` lies
lower, and it is 0.913 to 0.914. The bound assumes the worst scallop for every pilot, a
Gaussian fine ratio no wider than `w sigma` and a pilot that traces its shelf.

## Policy values

Not tuned on any outcome: the observing budget of 10 years (`BUDGET_YEARS`, 2026-12-03, the budget of the
archive check); the noise widening of 1.25 (`WIDTH_FACTOR`, 2026-12-04), the largest robust width of the
fine ratio measured on real frames over the white-input `sigma` (channel 32; 1.07 on the channel-37
control), one value for every channel; and the coupling of 2026-12-05, `N_s = 365` survey phases
(`SURVEY_PHASES`) at the 0.999 quantile (`COUPLING_LEVEL`). There is no detection probability and no
margin.

## Inputs

`tools/build_fixed_word_inputs.py` writes them into `projects/chime_atsc/fixed_word/` from hashed records of
the dissertation proposal, and refuses, naming the reason, any DTV channel it cannot fill. Each file has a
schema. Only `N`, `s` and the floor are measured, on the captures, and they enter only the phase call; the
archive result in `budget.json` is
read on the archive frames but does not set any word. The power scale is a sixth input, the packaged
channel table, and the word table records its SHA-256 with those of the files.

| File | Content | Changes when |
| --- | --- | --- |
| `power_limits.json` | checked power limit `a_lim` | the forecast changes |
| `coupling.json` | the phase call with `N`, `s` and the floor, `N_s`, the level, `f_c`, `f_n` and the remainder `f_s` | a transmitter setup changes the call, or a policy value changes |
| `second_test.json` | test and bias `b` at the limit (proposal `analytic/inputs/second_test.json`), growth `G`, `f_n`, the remainder `f_s`, `noise_test_mixed` | the forecast or the coupling changes |
| `pilot_passband.json` | `r_c` of the channelizer model | the weights or the F-engine change |
| `null_level.json` | `mu_0` of the weights times the model noise-gain ratio | the weights or the F-engine change |
| `receiver.json` | receiver profile id, SHA-256 and input count, each channel's `mu_0` | the receiver profile or the weights change |
| `budget.json` | the archive result of each word: within budget, cost, `kappa` | the archive check is rerun |

## Live input count

The words assume the 2048 summed inputs of the CHIME receiver profile, recorded as `inputs` in the table
and `summed_inputs` in the bundle; `fixed-words` refuses more inputs than the profile has, and
`bind-fixed-words` a count other than the profile's. Fewer live inputs widen the fine ratio by
`sqrt(2048 / N_live)` and loosen the bound. Re-evaluated at the live count, the binding bound of the five
channels within budget rises by 0.06 to 0.12% per 1% of missing inputs (at 10% missing, 0.7 to 1.4% over
its shelf; in power, about twice that). The widening of 1.25 was measured on real frames, which had bad
inputs of their own, so it may already absorb part of this. A Kotekan warning at 5% missing inputs holds
the bound within 1% of its shelf; stop masking past 10%.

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
        --physical-channel 14 --physical-channel 16 --physical-channel 23 --physical-channel 25 \
        --physical-channel 29 --physical-channel 37 --output-dir exported
    pilot-proxy bind-fixed-words --bundle-dir exported --words projects/chime_atsc/fixed_word/words.json \
        --reviewer "<name>" --epoch "<label of the inputs>" --control-word-q16 <word> --output-dir detect_only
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
| 14 | noise-like | 38 | 0.018925 | steady | 7.3 | 2.83 | 1.00000 | 0.35317 | mean | 86791 | 1.3243 | 66566 |
| 15 | mixed | 39 | 1 | steady | 1.0 | 7.84 | 0.99998 | 0.12747 | mean | 65784 | 1.0038 | 65784 |
| 16 | noise-like | 35 | 0.018925 | steady | 7.3 | 1.12 | 0.99997 | 0.89245 | mean | 86349 | 1.3176 | 66440 |
| 17 | mixed | 56 | 1 | steady | 1.0 | 1.00 | 0.99994 | 0.99881 | mean | 66574 | 1.0158 | 66574 |
| 18 | noise-like | 38 | 0.018925 | steady | 7.3 | 6.37 | 1.00000 | 0.15709 | mean | 78429 | 1.1967 | 65729 |
| 19 | mixed | 84 | 1 | steady | 1.0 | 54.86 | 0.99964 | 0.01822 | mean | 65864 | 1.0050 | 65864 |
| 20 | mixed | 44 | 1 | steady | 1.0 | 64.07 | 0.99986 | 0.01568 | mean | 64220 | 0.9799 | 64220 |
| 21 | noise-like | 34 | 0.018925 | steady | 7.3 | 9.60 | 0.99996 | 0.10420 | mean | 70262 | 1.0721 | 64385 |
| 22 | mixed | 38 | 1 | steady | 1.0 | 81.96 | 0.99964 | 0.01253 | mean | 65083 | 0.9931 | 65083 |
| 23 | noise-like | 34 | 0.018925 | steady | 7.3 | 10.30 | 0.99997 | 0.09706 | mean | 73024 | 1.1143 | 64318 |
| 24 | mixed | 24 | 1 | steady | 1.0 | 1.00 | 0.88109 | 0.99953 | mean square | 64469 | 0.9837 | 64469 |
| 25 | noise-like | 34 | 0.018925 | steady | 7.3 | 8.96 | 0.99992 | 0.11157 | mean | 74257 | 1.1331 | 64672 |
| 26 | mixed | 58 | 1 | steady | 1.0 | 56.17 | 0.99959 | 0.01840 | mean | 65324 | 0.9968 | 65324 |
| 27 | mixed | 38 | 1 | steady | 1.0 | 44.74 | 0.99954 | 0.02280 | mean | 64439 | 0.9833 | 64439 |
| 28 | mixed | 80 | 1 | steady | 1.0 | 1.00 | 0.99923 | 0.99981 | mean square | 65427 | 0.9983 | 65427 |
| 29 | noise-like | 33 | 0.018925 | steady | 7.3 | 1.76 | 0.99997 | 0.56737 | mean | 78999 | 1.2054 | 65426 |
| 30 | mixed | 24 | 1 | remainder | 1.0 | 0.99 | 0.99451 | 0.99993 | mean square | 65852 | 1.0048 | 65852 |
| 31 | mixed | 23 | 1 | steady | 1.0 | 1.00 | 0.99982 | 0.99894 | mean | 66154 | 1.0094 | 66154 |
| 32 | mixed | 44 | 1 | steady | 1.0 | 30.23 | 0.99988 | 0.03388 | mean | 64696 | 0.9872 | 64696 |
| 33 | mixed | 36 | 1 | steady | 1.0 | 1.00 | 0.99986 | 0.99844 | mean | 65912 | 1.0057 | 65912 |
| 34 | noise-like | 23 | 0.018925 | steady | 7.3 | 5.98 | 0.99996 | 0.16711 | mean | 78486 | 1.1976 | 65595 |
| 35 | mixed | 52 | 1 | steady | 1.0 | 1.00 | 0.88469 | 0.99990 | mean square | 63953 | 0.9758 | 63953 |
| 36 | noise-like | 37 | 0.018925 | steady | 7.3 | 6.13 | 0.99994 | 0.16310 | mean | 75218 | 1.1477 | 64283 |

## Archive check (removed)

Before the calibration and validation code was removed, the words were read on the CHIME baseband archive
(pilotproxy `fixed-word` 63e2e27, tag `fixed-word-archive-check`). The dissertation proposal repeats that check
on the whole archive, with no eras, and reads only the kept fraction `kappa` from the scores (dissertation-proposal
7ca69cc, `analytic/archive.json`, carried here as `budget.json`). At the words above, 5 channels pass within the
10-year budget: 14, 16, 23, 25 and 29, at 3.12, 2.33, 2.76, 2.90 and 1.59 observing years. The next are 21
(11.55 years) and 18 (11.67 years). Channel 32 fails the phase call, and its word, 64696, keeps no frame. The
largest factor by which `f_c` can grow with a channel still within budget is 5.39 on 14, 10.27 on 16, 2.09 on
23, 2.58 on 25 and 5.65 on 29. On the last 12 months, on night frames alone and with paired frames, the same
five stay within budget. A rising DTV level lowers `kappa`, so drift costs exposure, not bias. The five are
the channels of the example above.

## Open items

- Drift: the kept fraction falls as the faint DTV level rises; the cause is not identified.
- Calibration of the words on data.
- Repeat the phase call when a transmitter setup changes. Channel 34 passes it by 0.1%
  (`s / (floor / 0.886) = 0.999`).
- Pathfinder: no BAO forecast applies, so no tolerance and no fixed word. It keeps its commissioning bundle, and a
  threshold sweep (kept and flagged fraction against the word, on the pilot channels and the control) characterizes
  the detector on CHORD data.
