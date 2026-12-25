# Changelog

All notable changes to PilotProxy are recorded here. The project follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

- The releases 1.0.0 and 1.1.0 and their tags are withdrawn from GitHub. They held records derived from CHIME data
  that are not cleared ([CHIME_DERIVED.md](CHIME_DERIVED.md)).

- Docs: the design document, the user guide and the Markdown documents are corrected against the code and Kotekan
  `develop`. The design document derives the fixed word as `fixed_word` computes it, with the bounds on the mean and
  the mean square of the kept shelf. One shipped bundle, `pathfinder-run1-day1-ef14658c`, is qualified for masking. The
  recv node writes 448 frames to a file. The Pathfinder's words come from its channel-37 control. A DTV channel that is
  not bound is not masked. Tools and options that no longer exist are gone from the text. The relay guide has the
  Pathfinder's 464 frequencies per pipeline and the state of kotekan#1995. No code changes. Both PDFs are rebuilt.
  They print the two dashes of an option, where they printed one, and no title stands alone at the foot of a page.

- Seven records derived from CHIME data are taken out: the coarse-versus-fine ROC, the stack-subset decision, the
  three archive summaries, the archive-selected threshold decisions and the control's keep words. The WVU RAIL group
  keeps them until CHIME clears their release. `CHIME_DERIVED.md` lists them, with the CHIME-derived values that
  remain. No code or test read them. `tools/make_code_only_cut.py` and `make code-only-cut` are removed, because the
  tree is now the cut they made. `tests/core/test_chime_derived.py` fails if one of the records comes back, wherever
  it is put, or if the page does not name an entry of a record folder.

- The user guide says which four inputs of the fixed words are read from recordings. It said that none is. The PDFs
  of the design document and the user guide are rebuilt. They lacked the text changes of the fixed words with the
  measured passband factor (below).

- The example in the help of `make-weights --pilot-override` is a made-up carrier.

- Docs: `docs/FIXED_WORD.md` and the docstring of `fixed_word` say that a wider width raises the keep rate of a
  shelf above the threshold shelf, so the widened `P_keep` bounds every real width up to `w` (the document had
  the direction reversed), that frames below the threshold shelf are counted as kept, that the leakage terms
  are suprema, and that the stored word keeps the most frames of the words the grid admits while the cost also
  depends on the growth. No word changes.

- Relay rehearsal: the summary of a pipeline and of a run gives the packets refused before the receiver's first
  frame (`unstarted`) beside the other refusals, and the printed line names them.

- Docs: `PROVENANCE.md` says what the provenance block of the packaged channel table names (RFIsher before its
  1.0.0 release and a RadioFisher fork that no longer exists) and that RFIsher 1.0.1 writes the same values. The
  table is unchanged.

- The fixed words take the pilot passband factor as the detector reads the pilot: the tone gain of the channelizer
  model at the measured pilot line, times the response of the stored four-bit target weight, less the pilot's leak
  into the reference, over the noise gain of the recorded control spectrum (`pilot_passband.json`, from
  `detector.r_c` of the dissertation's record; `tools/build_fixed_word_inputs.py` refuses a record without it). On
  the six channels within budget this factor is 0.4 to 3.1% below that of the channelizer model alone. Their words
  fall by 41 to 419 counts (14: 83349, 16: 82627, 21: 77162, 23: 76026, 25: 75483, 29: 75723) and the control's
  word of record to 76862. The same six stay within the 5-year budget. Both word tables and their digests
  change. The null level keeps the model's noise-gain ratio. Kotekan's bundle of these words is
  `chime-fixed-word-03c20ced` (kotekan#1995 and kotekan#2012). Its weights and contract are those of
  `chime-fixed-word-e54db645`, which held the words of b94ecb0.

- `fixed_word.certify_word` states the shelves it covers: up to `SHELF_CAP = 1e4`, 40 dB above the receiver
  noise. `P_keep` falls with the shelf to `Phi(-502)`, which is not zero, so no bound of this form holds over every
  shelf. Between the end of the grid and the cap the certificate adds the leakage with `P_keep` held at the end
  of the grid, below `1e-100` of the allowed moment on every stored word. The cap changes no word.
  `docs/FIXED_WORD.md` also records that the certificate admits 1 word above the stored one on channels 21, 22 and
  33, 2 on channel 35 and 3 on channel 32, and that the digest of a table regenerated under Python 3.14 differs
  through `noise_flag_rate` alone.

- `coupling`: a group enters the temporal factor only when it is live in at least two samples (`MIN_SAMPLES`),
  since one sample has `s_b = 1` whatever its phase, and `temporal_factor` and `phase_test` raise when no group
  has data. `pair_coherence` gives NaN, not zero, for two samples with no group live in both, and `lag_coherence`
  leaves those pairs out. `effective_phases_range` takes both lag classes from the same bootstrap draw and reports
  the draws it used; `long_max` ends the long lag class. `PhaseTest.s_sqrt_n` is `s_c` over the cutoff in use. The
  dissertation's phase tests and `N_eff` are reproduced as before.

- The relay receiver counts the packets refused before its first frame (`unstarted`); the reason stays `ahead`.
  The loopback tests allow these refusals and no other.

- Docs: the control word of record is 76862 and channel 16 is in the bind examples; `OPERATOR_HANDOFF.md` gives
  the six channels within budget; `TERMINOLOGY.md` and `PAPER_CODE_MAP.md` describe the fixed word as a bound on
  the mean and mean square of the kept shelf; `CHIME_DERIVED.md` lists the fixed-word inputs that carry
  CHIME-derived values.

- The package is renamed `pilotproxy` throughout: the distribution (`pip install pilotproxy`), the import
  (`import pilotproxy`, from `src/pilotproxy`), and the command (`pilotproxy`). PilotProxy is the name in prose.
  The version is unchanged. The kernel cache moves to `~/.cache/pilotproxy`; a library staged at
  `~/.cache/pilot_proxy` is still found. Entries below keep the names they were written with, as do committed
  records, bundles and schema names (`pilot_proxy_detector_register_v1` and the other `pilot_proxy_*` schemas,
  the `pilot-proxy/<version>` build token of a `detector_version`).

  Until the 1.0 release, the old names still work. `import pilot_proxy` and `pilot_proxy.<module>` give the same
  module objects as `pilotproxy` and `pilotproxy.<module>`, with one `DeprecationWarning`, and `pilot-proxy` is
  a second name of the command. They stay because Kotekan's tests (develop, chime/upgrade, chord-dtv-stack)
  import `pilot_proxy` at an older pinned commit, and the dissertation scripts import `pilot_proxy`. Both move to
  `pilotproxy` before the alias is removed. Kotekan's CI script checks
  `importlib.metadata.distribution("pilot-proxy")`; that matters only when Kotekan's pinned commit is bumped,
  and the bump updates that script to `pilotproxy`.

- `pilot_proxy.coupling` holds the estimators behind the coupling rule, on plain arrays: the temporal factor
  (mean resultant length of the group phasors) and its floor, the phase test, day blocks, the pair coherence,
  the effective number of survey phases `N_eff` with its bootstrap range, the simulated quantile of the stacked
  power of random phases, and the redundant coupling `gamma_b`. They give the dissertation's records of these
  quantities to rounding. The tests use synthetic phases only.

- The second test holds the distance error at the acceptance criterion `zeta` of the power limits on every
  channel. The noise test allows `sqrt(1 + zeta^2) - 1` of growth, and the remainder test bounds
  `(1 + g)^2 + b_s^2` by `1 + zeta^2`, with `b_s` from the channel's bias at the limit as before. `second_test.json`
  (schema `pilotproxy-second-test-v5`) carries `criterion` on every channel and `bias_at_limit` on remainder
  channels only; `second_test_shelf` takes `criterion`, and `fixed_word.allowance` gives `A(zeta)` in the
  rationalised form on every channel (`SMALL_BIAS` is gone). The word table is `pilotproxy-fixed-word-v10`.
  The steady test and the mean bound set every word. Channel 16 is within budget, and channel 29's word is looser.

- The packaged channel table (`tolerance_table.json`) and the inputs in `projects/chime_atsc/fixed_word` are those
  of the dissertation on RFIsher 3.0.0, and both word tables are rebuilt from them. Every word of channels 14 to 36,
  measured and worst case, equals the dissertation's.

- `fixed_word.certify_word` refines the reference shelf as well as the inner maximum: every 0.002 widened sigmas
  within one sigma of each of its best grid candidates, down towards zero, the resolution of the dissertation's
  continuous check (Appendix C). Any reference shelf gives a valid bound and the grid's own candidates are still
  evaluated, so the certificate only tightens; with the grid's reference shelves alone it refused grid words by a
  few parts in a million. The stored words and tables are unchanged. The test of the successor now asks that it
  fail the grid bound, because the grid picks the word.

- Python 3.12 is the minimum (was 3.10), the same floor as Kotekan. CI tests 3.12, 3.13 and 3.14.

- `bind-fixed-words --qualify` also checks the report's epoch and receiver channels: `report_chime_fixed_words.py`
  writes the `--epoch` it is given into `report.json`, and bind refuses a report of another epoch, a report
  without one (older reports, with the command to write it), and a channel whose `freq_id` is not the bundle's
  `receiver_channel_id`.

- `fixed_word.certify_word` bounds the kept mean or mean square of a word over every shelf, not only the grid's:
  it refines each stationary point of the leakage with a bracketed root, adds the root tolerance times the largest
  slope, and counts a frame below the threshold shelf as kept. The grid proposes the word and the certificate
  decides it: `fixed_words` (and so `fixed-words` and `words_from_inputs`) refuses a word the certificate rejects,
  naming the channel, the test and the ratio, and searches for no other word. Every stored word in `words.json` and
  `words_worst_case.json` is certified (largest ratio 0.99999 of the allowed moment), so both tables regenerate
  unchanged, and its successor is not; a tolerance constructed at channel 14's word passes the grid and is refused.
  The docstrings of the module and of `kept_shelf_bound` no longer say every reference shelf lies above the
  threshold shelf.

- `bind-fixed-words --qualify` checks the report before it writes `mask_qualification`: it must be the
  `report.json` of `tools/report_chime_fixed_words.py` for the bound table (the report now records the table's
  `table_sha256`), with each bound channel once, at its bound word and over tested frames. A zero-byte report, an
  unrelated words file or the report of another table qualified every channel. The reviewer stays a field of its
  own, and the control is still bound with status `control` and no qualification.

- `analysis.replay_reference` reports `rows_without_statistic`, the count of all-ones pilot rows, in
  `reference.json` and its output. It keeps deciding such a row as any other: the file-fed replay's
  `DtvRelaySender` reads the same row and decides it so (kept at a word above 2^16), and the reference must match
  the replay (Kotekan's `DtvRfiMask` also takes only (0, all ones) as untested). Its gate bytes are unchanged; its
  totals (`rejected_frames`, `dtv_pairs`, `codes`) leave out the frames of a bin whose relayed pilot has no
  statistic, and the pairs holding one, with `frames_without_statistic` per bin beside them.

- `analysis.mask_onoff` takes a pilot row of all ones (no statistic, `records.missing`) as a frame without a row, as
  `analysis.gate_check` does: a mask-on bin whose pairs need it is uncovered, and each channel reports
  `missing_frames`. It decided such a row at the word (kept above 65536), so a skipped pair it held failed Row 4.
  A relayed channel whose pilot has no row with a statistic is reported NOT RUN with that reason and no Row 4 pass
  or fail value.

- Documentation: `cuda/pilotproxy_detector.h` allows a split at a ring-buffer wrap only for the row sums and the
  fine powers (split between streams), and says to stage the frame for `PilotProxy_Compute_FineStatV3_U64` and the
  fused entries; `PilotProxy_SetStream` is to be called before the first compute call. No code changes.

- `tools/build_fixed_word_inputs.py` refuses a record with a channel twice, a channel id that is not a plain integer
  or a duplicate JSON key (each collapsed to one row), inputs joined by channel that hold different DTV channels,
  and a record that cites another input (`sources`, `input_sha256`, `provenance.sha256`) at a SHA-256 other than
  the file read. `channel_table.power_scale` refuses a channel that appears twice in the table (it took the first,
  so the answer changed with the order). Rebuilt from the dissertation's records, the committed inputs are
  unchanged.

- `fixed-words` checks `budget.json` before it attaches an archive result: `within_budget` must be a JSON boolean
  (the string "false" approved channel 16 through `bool()`), `kappa` a fraction in [0, 1], `cost_years` finite and
  positive or null exactly at `kappa` 0, and `within_budget` must follow from the cost and the 5-year budget. The
  cost is attached only while the current inputs still give it, `(1 + g)^2 / kappa` with
  `g = G f_n P_s max(x_tol^2, M_2)` (the dissertation's `analytic_archive.py`); doubling channel 21's growth left its
  word and so its old cost. The stored costs agree to the last bit, so `words.json` is unchanged.

- `fixed_word.second_test_shelf` takes the rationalised roots, `b^2 / (sqrt(1 + b^2) + 1)` and
  `b^2 / (g + sqrt(g^2 + k b^2))`, at a bias at the limit under 0.01: at `b = 1e-8` the direct forms cancelled to a
  shelf of zero. Every stored bias is above 0.01 (the smallest is 0.036), so the stored words and tables are
  unchanged.

- `analysis.gate_check` counts a dtv_stat row of all ones (no statistic) as a missing frame: per pilot, `frames`
  and `flagged_frames` count the rows with a statistic and the new `missing_frames` the rows without one, and a
  mask-on bin whose pairs need such a row is uncovered. It counted them as kept frames, so `1 - flagged_frames /
  frames` read 1.67% for channel 18 and 50.71% for channel 29 in Run 3 (14 Dec 2026) where 0.00% and 49.86% hold.
  `analysis.shadow` takes such a pilot row as no row. Rerun on Run 3, the gate report differs only in those fields
  and the two shadow reports are unchanged.

- `pilot_proxy.analysis` reads the receiver record fields Kotekan adds with its relay review fixes: `shadow` keys
  frames by (run, epoch, seq), takes the decision lag from `t_decision` and counts decisions with `t_decision >
  t_deadline` as overdue; records without those fields are read as before. Records of several runs or epochs, or
  records with and without the run fields, of one coarse_freq list are counted as separate pipelines, and the
  report lists them in `separated_pipelines`.
- The mask schedule follows Kotekan's switch rule: from the first frame whose start time is at or after
  `valid_at_time_ns`, every post kept until it applies. `Schedule` and `load_schedule` apply this rule to every
  schedule, including the records of builds that round the switch frame down and hold one pending switch
  (chord-dtv-stack 302184dac and earlier). The two differ only when a switch time falls inside a frame's first FPGA
  tick or when posts overlap.
- `tools/pathfinder_mask_schedule.sh` reposts a switch that did not read back with the same `valid_at_time_ns`
  while that time is at least 1 s ahead, and otherwise posts the same state with a new time. It never posts the
  opposite state. The schedule CSV has a fourth column, `status`, and a row for every post that could have reached
  a node, one per valid time: `confirmed` when every node of `NODES` read it back, `unconfirmed` when choco took it
  for at least one target but the read-back did not succeed in time. A `SCHEDULE` that does not start with the
  four-column header stops the script before any switch (exit 2). `load_schedule` reads the column when present (a
  file without it reads as every row confirmed) and labels the samples from an unconfirmed row's time to the next
  confirmed row's time unresolved, or to the end of the data when no confirmed row follows.
- `pilot_proxy.relay.receiver` follows Kotekan's operator switch rule: a frame keeps the mode in effect at its
  start. A frame written while on waits for its decision or a rule after the switch goes off (it was given `OFF`),
  and packets accepted while off still decide the frames they name. `Receiver.set_mode(mode)` takes no `now`
  argument.

- The DTV mask relay (WVURAIL/dtv-relay at cd39fce, with its history) is part of the package: the relay reference is
  `pilot_proxy.relay` (`messages`, `receiver`, `node`, `preflight`, `rehearsal`) and the run analysis is
  `pilot_proxy.analysis` (`records`, `gate_check`, `shadow`, `replay_reference`, `mask_onoff`, `synthetic`). Their
  commands run as `python -m pilot_proxy.relay.preflight`, `python -m pilot_proxy.relay.rehearsal` and `python -m
  pilot_proxy.analysis.<tool>`; the latency bench is `tools/relay_latency/`, the tests `tests/relay` and
  `tests/analysis`, and the documents `docs/RELAY_DESIGN.md` and `docs/RELAY_INTEGRATION_GUIDE.md`. The analysis
  opens HDF5 files through `run_files`, whose dtv_stat reader it already used. A new `analysis` extra lists what the
  analysis reads with, and `msgpack` joins the `test` extra. No detector file changes.

- `cuda/fxfft_ref.c` refuses an input beyond the limit of its size (`FX_INPUT_ABS_MAX`, 2**21 at 128 down to 2**16
  at 2048), as the frozen `fxfft256_ref.c` does; it transformed them. The tests run the limit and the first value
  past it at every size.

- `target_layout` refuses a measured-pilot override that lands in another coarse channel than the nominal pilot's;
  the bank is read by the nominal pilot's coarse channel, so a -1 kHz override of CHORD channel 30 gave a bank that
  could not be read. Overrides inside the channel place the template as before.

- `detector_contract.weight_term_norms_sq` sign-extends both components from their own bits and refuses
  non-integer input; a uint8 view of the bank changed the channel-18 norm ratio. Signed input gives the same norms.
- `DetectorConfig.summed_terms` counts one term per input and detector row (`nfft / K` rows), not `K`; the two agree
  at the CHIME geometry (K = 128, nfft = 16384) and differ by two at the Pathfinder's (K = 64, nfft = 8192). A
  detector config whose nfft is not a whole number of windows is refused.

- `chime.baseband.read_raw` refuses a raw file whose slots hold samples outside its declared event window
  (basebandReadout writes only inside it); a window and slots that did not overlap passed. When a raw file is read
  with problems (cut short or still being written), `tools/chime_baseband_detect.py` also reads its archives and
  keeps the copy with more samples present, and says so; a short raw file hid a complete archive.

- `chime.raw_files.read_channel` refuses a frame that holds the requested freq_id in more than one column (it took
  the first), and the HDF5 reader reads a frame once the data row and every metadata field it uses hold it; a field
  extended before another gave arrays of unequal length.

- `masks_from_stat` and `keep_words` take recorded rows through the new `fine_decision.stat_rows`, which refuses a
  fraction, a negative value or a masked array instead of casting it (a cast turned -1 into `MISSING_ROW` and 1.5
  into 1), and decide a single `[n_peak, d_rho]` row as they decide it in a batch (NumPy 2.5 refused the 0-d row on
  the integer path). `kept_counts` refuses grid words outside `[1, NEVER - 1]`, so the `NEVER` sentinel is never
  counted as kept. Valid rows decide as before.

- `tools/supplement_fine_campaign_plan.py` refuses a supplementary cache whose payloads are not the record's waveforms
  (by digest) in the record's slot order (payload index = position) and at the record's input power, recomputed from
  the file: the plan keeps the record's input powers and the driver reads payloads by position. Its docstring and
  `levels_db_rule` state that a crossing on the 0.75 dB lattice matches a record grid's only when both hold the same
  neighbouring levels, and that the plan is read by the dissertation's channel-37 runner, not by
  `validate_fine_detector.py` or the reducer. `validate_fine_detector.payload_power` is the shared power function.

- `tools/prepare_fine_validation_cache.py` refuses a cached normalization gain whose seed or array file belongs to
  another channel; a channel-15 gain was accepted for channel 14 on resume.

- New acceptance test `tests/core/test_tone_through_public_adapter.py`: for each telescope receiver profile
  (CHIME, CHORD, CHORD Pathfinder), both weight banks and five channels, a tone at the pilot frequency passes
  through the exported bundle's adapter step (the time reversal it states) and the kernel. The target power must
  dominate, the detector must flag the frame at the word of the decision boundary, and the mirrored tone must not
  reach the target. Inverting the bundle's reversal flag fails all 30 cases.

- `PilotProxy_Create` and `PilotProxy_Create_Batch` refuse a frame of more than `INT_MAX` samples
  (`detector_rows_per_block` x window samples), and the CPU reference `pilotproxy_ref_row_sums_i32` leaves its
  output untouched for one. The kernels index a frame's samples with `int`, which went negative at 2 GiB. The
  current frame is 32 MiB; no valid output changes.

- `PilotProxyKernel.create_handle` and `create_batch_handle` return a handle that keeps its device input buffer
  until it is closed (a temporary array lost its last reference before the context was entered), is entered once,
  and is destroyed exactly once: `close()` is idempotent and a closed handle refuses to be entered.

- `pathfinder_baseband.replay` states in its summary the whole blocks (`whole_blocks`) and whether every one was
  compared (`complete`); `tools/pathfinder_baseband_replay.py` prints "compared N of M whole blocks" and
  `INCOMPLETE` when some were not. Its exit status still says only whether the compared blocks agreed.

- `tools/sweep_dtv_words.py` writes the words it added to the stepped grid (`grid_extra_words`) and the method of
  its keep-word quantiles (`keep_word_quantile_method`, numpy "higher"; the Pathfinder word rule uses "linear").

- `bind-pathfinder-words`:
  - refuses a rehearsal with a reviewer: a rehearsal was qualified for masking although its README forbids use;
  - refuses a word that is not the rule's word from the record's control quantile and mu0 (a doubled word,
    checked again at the doubled words, was bound);
  - needs the report to be a check of the record's own dtv_stat files (`tools/check_pathfinder_dtv_run.py --words`
    now writes their SHA-256 in `dtv_stat_sha256`) with a decided block (`valid_test_percent` above 0) for every
    pilot. The check of an unrelated record with one untested row per channel qualified three pilots;
  - cites in each channel's provenance its own good-input count files. Every channel cited the control's.
  `pathfinder-words` refuses a frame time in two runs or acquisitions (one acquisition under two labels counted
  every frame twice). `input_counts.read_good_inputs` refuses two counts at one time (the first file read won) and
  a frequency in two streams.

- `tools/pathfinder_mask_schedule.sh` switches nothing when its `SCHEDULE` cannot be written (exit 2). It printed
  the errors, switched the mask on and exited 0. A row that cannot be appended during the run stops the blocks,
  switches the mask and recording off and exits 1.

- `tools/pathfinder_preflight.py --relay` fails a relay stage without a `relay_bundle_hash`. Two stages without one
  compared equal as `None`.

- `tools/pathfinder_dtv_switch.py` reads back the mask's `valid_at_time_ns` as well as its state. A node that kept
  an earlier switch's time passed.

- `tools/compare_pathfinder_dtv_mask.py` fails a frequency with bins holding more blocks than they span (two
  acquisitions read together gave 199% coverage and passed) or a covered bin whose `frac_rfi` or
  `frac_dtv_mask_enabled` is not a finite fraction in [0, 1]. Without `--mask-control`, the bundle's control is
  decided from its `dtv_stat` rows and checked for the absence of masking (excised ignores the detector in both
  states); with it, as a pilot. `compare.json` records each frequency's `masking_expected`.

- `run_files.combine` groups windows by their attributes as well as their bound channels, and writes groups that
  would share a name (`[2531, -1]` and `[-1, 2531]`, or one layout at two cadences) to `<half>.part<n>`. One file
  replaced the other, and a combined file held the first window's `time_downsampling_fpga` for all. With verify,
  every file is reopened after the last write and each window's counter, time, source, attributes and rows are
  compared with its source, every source in exactly one file. `tools/combine_pathfinder_dtv_run.py` refuses two
  acquisitions of one name, which shared their `--out` directory.

- `pathfinder_baseband.load_bundle` (the offline detector of `tools/chime_baseband_detect.py` and
  `tools/pathfinder_baseband_replay.py`) needs one physical channel, one `receiver_channel_id`
  (`coarse_channel_index` + 1 on CHIME, + 0 on CHORD), a coarse channel that holds the channel's pilot and its own
  bank row (`weight_bank_offset_bytes` = `weight_bank_index` x `weight_bank_nbytes`) in each row. A repeated
  `receiver_channel_id` gave channel 14's weights and word to freq_id 614, and the report labelled the result
  channel 29.

- `tools/report_chime_fixed_words.py --baseband-report`:
  - each channel's run has `capture_weighted`, the kept fraction of the dissertation's Eq. 5.1 (the mean over
    captures of each capture's kept share, a frame without a decision counting as lost) with its cost and a ledger
    of captures and frames counted, lost and left out. The pooled `kappa` stays as the diagnostic;
  - pairs are formed within one capture (`event_id`). Two captures a day apart paired across a counter reset;
  - a block reported by two captures or at two times is refused (input order chose which night kept it), and so
    is a block whose `channel` is not the one whose pilot its freq_id holds;
  - an archive with two records of one channel is refused (the last one was used).
  `chime.raw_files.read_channel` refuses one fpga_seq_num at two times, as well as with two values.

- `tools/fxfft_report.py` also reports the statistic the detector decides on: twice the largest target power over
  the reference at zero-based rank 63 of the 128 even bins, fixed point against binary64 on the same projections
  (`v3_delta`). Its per-bin F2 ratio has another denominator.

- `tools/pathfinder_preflight.py` prints the relay receivers' timing options (`spare_frames`, `timeout_frames`,
  `link_down_frames`, `ahead_frames`, `alarm_s`, set by the Kotekan template variable `dtv_relay_timing`), or
  `timing default`.

- `tests/kernel/test_offline_tool_vs_kernel_gpu.py` (in `make test-gpu`) runs the same 2048-input CHIME blocks
  through the offline detector of `tools/chime_baseband_detect.py` and through the device kernel after the stage's
  packing, at the fixed words of channels 14, 29 and the channel 37 control, and requires the same
  `[n_peak, d_rho]` and decision for every block: noise, a pilot at several offsets and powers, a data shelf with
  and without the pilot, clipping and bad inputs.

- `tools/compare_pathfinder_dtv_mask.py` no longer passes when nothing was compared. A check with no bins to test
  is reported as `NOT RUN`, and a frequency passes only when all its checks ran and passed. A failed or unrun
  check, or a frequency it could not compare, gives a `FAIL:` line and exit status 1; when no check ran it prints
  `FAIL: nothing was compared` and exits 2. `compare.json` carries each frequency's `result` and the run's.

- `tools/chime_baseband_detect.py`, after a review of the reader against Kotekan's sources:
  - a capture run without `--bad-inputs` says in its problems that every input is summed and that the live
    detector, which zeroes the inputs `bufferBadInputs` flags, can decide otherwise. The list is in the capture's
    (F-engine) input order; Kotekan's `bad_inputs` list is in cylinder order;
  - a capture that is there as a raw file and as an archive is read once, from the raw file
    (`chime.baseband.prefer_raw`). Its blocks were counted twice;
  - a raw file of several slots that do not fit `--slot-samples` is refused. Two 256-sample slots read as one
    slot and "a file still being written";
  - the problem line of an archive's zero-filled samples says that the archiver also cuts as many from the end;
  - a file named on its own that is not `baseband_<event>_<freq_id>.data` or `.h5` is an error (it was passed
    over), and a file that cannot be read is listed with the error while the others are run (it stopped the run).
  `pathfinder_baseband.block_stat` takes the expected input count, and `replay` gives 128: a Pathfinder block of
  another count is refused again. The tests read the 96-byte header from a file built with literal offsets.

- `tools/chime_baseband_detect.py` runs the detector offline on CHIME baseband captures: the raw files of
  `BasebandWriter` (512-sample slots of 2048 inputs, as the CHIME baseband receiver writes them) or their
  `baseband_archiver.py` archives. Each whole 16384-sample block from a multiple of 16384 goes through the stage's
  packing and the CPU reference, and its `[n_peak, d_rho]` is decided at the channel's word. The report lists
  each block's pair, keep word, decision and UTC time, and the blocks the capture cuts.
  `pilot_proxy.chime.baseband` reads an archive's zero-filled samples as missing and returns each capture's
  `time0_fpga`, `time0_ctime` and problems. `pathfinder_baseband.load_bundle` takes the namespace and window,
  and `block_stat` takes the window and input count from the channel and the block.

- `bind-pathfinder-words` writes the bundle directory with mode 0755. It kept the 0700 of its temporary directory.

- `tools/check_pathfinder_dtv_run.py` takes the window times of the by-hour table from the `dtv_stat` files as
  well as the `dtv_mask` files, and reports the windows without a time, which the table leaves out
  (`windows_without_time`).

- `tools/compare_pathfinder_dtv_mask.py` reads past a window with no `coarse_freq` (the half of the band with no
  bound channel). It stopped there with a `KeyError`. It stops when a block is read twice with different rows, as
  two acquisitions on either side of an F-engine resync give; the first one read replaced the other.

- `bind-pathfinder-words` takes as `--report` the `check.json` of `tools/check_pathfinder_dtv_run.py --words
  words.json`. The new `--words` option decides each channel at its word of the record and writes the record's
  SHA-256 in the channel's row. The binder refused that list and accepted any JSON object, `{}` included. It
  refuses a report without the words digest, of other words, or without blocks for one of the four channels. An
  object with `words_sha256` and one check per acquisition is still read.

- `tools/report_chime_fixed_words.py` takes `kappa`, the cost and `within_budget` over the tested frames
  (`pathfinder_words.tested_mask`). A row the detector did not test counted as a kept frame, so a channel the
  detector never tested read `kappa` 1 and within budget. `report.json` and `nights.csv` carry `not_tested` and
  `no_decision` counts, the control's flagged fraction is over its tested frames, and the tool exits 1 when a
  channel has no tested frame.

- `tools/pathfinder_baseband_replay.py` checks the live detector against the raw voltages of a Pathfinder
  baseband dump (kotekan#1954): each whole detector block of the dump goes through the stage's packing, with the
  bad feed mask of the block, and its `[n_peak, d_rho]` must equal the recorded `dtv_stat` row. Blocks the dump
  cuts are dropped and listed. `pilot_proxy.pathfinder_baseband` reads the dump files, and
  `input_counts.read_bad_feed_masks` the mask of each block from the visibility files. The record
  `docs/evidence/pathfinder_baseband_gpu_2026-12-09` runs it on dumps and GPU `dtv_stat` from Kotekan.

- `tools/compare_pathfinder_dtv_mask.py` keeps only the compared frequencies' rows, as copies. On Run 2's dtv files
  the masks it reads peak at 1.3 GB, against over 19 GB before (stopped there), and are unchanged.

- `pilot-proxy pathfinder-words` and `bind-pathfinder-words` set the Pathfinder words from a detect-only record and bind them into a
  fresh export (`pilot_proxy.pathfinder_words`; `pilot_proxy.sun` is back). They replace the scripts that made
  `pathfinder-p1-sweep-75ba842d`, which they reproduce byte for byte. `run_files.pathfinder_pairs` is the reader of
  `tools/sweep_dtv_words.py`.

- `docs/evidence/core_timing_ab_laptop_2026-12-09` times kernel core 6.0.0 against 4.2.0 on the laptop RTX 5000
  Ada, idle, with the cores alternated frame by frame: the output is bit-identical, and 6.0.0's median time is 0.1 to
  1.0% lower in every form (one channel, 16 in sequence, 16 in one batch, 16 paced).

- `pilot_proxy.chime.raw_files` also reads the CHIME `dtv_mask` and `dtv_stat` files that `hdf5FileWrite` writes
  with per-frame metadata (WVURAIL/kotekan `dtv-chime-writer`), about 1.6 kB per frame instead of 298 kB. The
  `chime` extra needs `hdf5plugin`.

- Fine decision v3 only. Kernel core 6.0.0 removes `PilotProxy_Compute_FusedFineMask_U64`,
  `PilotProxy_Compute_FusedFineMaskWithSupport_U64`, `PilotProxy_Compute_FusedFineMaskV2_U64`,
  `PilotProxy_Compute_FusedFineMaskV2WithSupport_U64` and their `PilotProxy_Supports_FusedFineMask*` queries;
  `FineStatV3`, `FusedFine`, `FinePowers`, `RowSums` and `pilotproxy_decision.h` are unchanged. The v1 and v2
  decisions, `rank_scores.py`, `detectors/narrowband_marker/` and the bulk-mask helpers are removed.
  `validate-runtime-weight-bundle`, the capture replay and score profiles refuse another `decision_version`;
  `export-runtime-weight-bundle` and `make_capture_replay_example.py` have no decision-version option. Score
  profile schema v2 has no search geometry. The synthetic validation campaign scores the v3 statistic, with the
  802.22 point (Pfa 0.1, Pd 0.9) as its primary rule; its campaign, score, calibration, grid and report
  schemas move to v2.

- Removed code nothing uses: the testbench CFAR and rank references (`cfar_reference`, `rank_reference`,
  `rank_quadrature`, `binomial`, `docs/IDEAL_RANK_REFERENCES.md`), `figure_style` and `plot_style`, the GNU Radio
  and SDR reference tools, `measure_fine_gain.py` and `extract_baseband_channels.py`, with their tests. Listed in
  `tests/data/removed_paths.txt`.
- Fixed-word policy values of the dissertation proposal (4df11bc): budget `BUDGET_YEARS = 5` (also the `B` of
  the bound, so `kappa >= 1/5`), widening `WIDTH_FACTOR = 1.15` and coupling level `COUPLING_LEVEL = Phi(3)`.
  The phase call is pass/fail only (`s <= floor / 0.886`): the mixed and coherent classes, the 0.7 boundary and
  `noise_test_mixed` are gone, and a channel that fails takes the remainder test. Schemas: words v8, coupling
  and second-test inputs v3. Power limits are the searched limit or the shared tolerance if lower; the builder
  checks them against the proposal's `analytic/inputs/power_limits.json`. The packaged channel table is the
  shared-damping table (RFIsher 19b696e, RadioFisher 2788a21). Words regenerated; they match the proposal's
  `analytic/words.json` exactly, and 14, 21, 23, 25 and 29 are within budget.
- Fixed words use the survey coupling rule (dissertation-proposal 7ca69cc): a channel that passes the phase call
  has `f_c = ln(1/(1 - 0.999)) / 365` and `f_n = 1/365`, any other `f_c = 1`, `f_n = 1/365` and a remainder
  `f_s = 1 - 1/365`; the capture count enters only the call. New policy values `SURVEY_PHASES` and
  `COUPLING_LEVEL`. The worst case keeps the second test and is never looser than the rule. Inputs and words
  are regenerated from the complete-capture phase call; five channels are within budget (14, 16, 23, 25, 29).
- Fixed-word hardening (review of 2026-12-05). `bind-fixed-words` binds detect-only by default and writes
  `mask_qualification` only with `--qualify <report>`, the digest of the detect-only run's report. It refuses a
  table of another schema, edited after `fixed-words` (`table_sha256`), with rows short of the full record or
  a non-integer word, or whose word its recorded shelves do not set; another receiver profile, `mu_0` or
  summed-input count than the bundle's; a bundle without the control; a worst-case table unless
  `--allow-worst-case`; and a channel over budget or whose word keeps under 1/B of noise-only frames unless
  `--allow-over-budget`. The binding record is `pilotproxy-fixed-word-binding-v3` (v2 is still read).
  `fixed-words` (schema v7) checks every input schema, refuses duplicate channel keys, recomputes the phase
  call and the coupling rule (now in `fixed_word.py`, `coupling_rule`),
  bounds `r_c`, the null level and `b`, requires an integer input count no larger than the receiver's, names
  the channel of any refusal, hashes the packaged channel table and carries the receiver, each `mu_0` and the
  archive result (`receiver.json`, `budget.json`). The builder reads `b` and the test from the proposal's
  record, refuses channels it cannot fill, and lists the failed-call channels with a noise test.
  New exports and binds never write `power_limit_multiplier_q16`, which is documented as legacy.
- The remainder test's growth per unit power `G` comes from the forecast at the rule power
  `a_lim / (N - 1)` (dissertation-proposal `analytic/inputs/remainder_reference.json`), not at the
  measured-coupling power; `build_fixed_word_inputs.py` checks its `N` against the phase call. Channel 30's
  word moves from 65632 to 65630; the words equal the proposal's at 3f75ce7.
- Fixed words bound the mean square of the kept shelf for the second test: the word is the largest integer
  `u` whose mean bound is within the steady shelf `x_s` and whose mean-square bound
  (`kept_shelf_bound(power=2)`) is within `x_2^2`. Word tables are schema `pilotproxy-fixed-word-v6`:
  `kept_mean_square_bound`, `rms_bound_over_second`, `mean_square_reference_shelf` and `set_by` are added,
  and `reference_over_steady` replaces `reference_over_tolerated`. The inputs builder checks each phase call
  against the new threshold `s <= floor / 0.886` (`T_CALL`), which makes 15, 20 and 22 mixed. The CHIME words
  equal the dissertation proposal's analytic words.
- Fixed words use the coupling rule: from the phase call and capture count `N` over all captures
  (`coupling/phase_call.json`), a noise-like channel has `f_c = f_n = 1/N` and a mixed or coherent one
  `f_c = 1`, with `f_n = 1/N` and the remainder `f_s = 1 - 1/N`. `tools/build_fixed_word_inputs.py` writes
  coupling.json (schema `pilotproxy-coupling-v2`) and second_test.json from it and no longer reads the
  capture gamma, temporal factor, stack epochs or bootstrap. Removed: the 84% coupling bound
  (`coupling_upper_84`, `--coupling-field`, `words_upper_84.json`). `fixed-words --worst-case` writes the
  words at `f_c = 1` with the steady test alone (`words_worst_case.json`). Word tables are schema
  `pilotproxy-fixed-word-v5` (`worst_case` replaces `coupling_field`). The CHIME words equal the
  dissertation proposal's analytic words.
- Fixed words are the loosest words the guarantee allows: the largest integer `u` with
  `min over x_ref of [x_ref + B L(x_ref; u)] <= x_tol`, by bisection, on the shelf grid of the dissertation
  proposal. `DETECTION_PROBABILITY` and `MARGIN_DB` are removed, with `design_shelf` and `leakage`; the
  detection probability at `x_tol` is recorded as an outcome. Word tables are schema
  `pilotproxy-fixed-word-v4` (`reference_shelf`, `kept_shelf_bound`, `detection_probability_at_tolerated`).
  Fixed words need scipy (the `testbench` extra). The CHIME words rise by 0.48 to 0.54% and equal
  the proposal's analytic words.
- Fixed words widen the noise: `sigma` is `WIDTH_FACTOR = 1.25` times the white-input model in the word,
  in `P_keep` and the grid of the leakage bound, and in the modeled noise flag rate. Word tables record
  `width_factor`. The CHIME words fall by 0.74 to 0.84% and equal the dissertation proposal's analytic words.
- Fixed words bound the leakage of the kept frames: the word flags a pilot at the design shelf `x_d`, the
  root of `x_d + B L(x_d) = x_tol` with `L` the leakage bound and the observing budget `B = 10` years
  (`BUDGET_YEARS`), so every channel within budget keeps a mean shelf at or below `x_tol`. Word tables
  (schema `pilotproxy-fixed-word-v3`) record `design_shelf`, `leakage` and `kept_shelf_bound`; the CHIME
  words fall by at most 0.43% and equal the dissertation proposal's analytic words.
- Kernel core 5.0.0: frame powers removed. No compute entry point takes `d_power_out`, and the
  reduction kernel, `pilotproxy_ref_powers_from_fine_u64` and the frame-power overflow bound are gone.
  Every decision reads the fine powers only. The coarse ratio goes with them: `pilot-proxy detect`,
  `result_schema.py`, the coarse helpers of `dtv_units.py`, the frame-power references of
  `detector_reference.py` (replaced by `fine_powers_cpu_reference_packed`) and of `fine_reduction.py`.
  Detector contract revision 3 and detector-core profile revision 4 drop the coarse-ratio and
  positive-excess fields; bundles at contract revision 2, such as the Pathfinder bundles in Kotekan,
  are still read, and their `positive_excess_half_threshold_*` must still equal the weight norms.
  Capture replay reads voltage, mask and `dtv_stat` files and no longer `dtv_powers`.
- Removed the last calibration paths: capture replay no longer exports score populations
  (`population_CH*.json`), `fine_reduction.calibrate_cfar` and its constants are gone, and
  `runtime_calibration.py` is `score_profile.py`. The `calibration` extra is now `testbench`.
- Fixed words replace threshold calibration. `pilot-proxy fixed-words` writes each channel's word from the
  residual tolerance, the coupling and the detector geometry (`fixed_word.py`), with `r_c` and the null level
  from the channelizer model and the weights, and `bind-fixed-words` binds a word table into an exported
  bundle with the `mask_qualification` record Kotekan reads. Removed: `calibrate-bundle`, `test-bundle`,
  `qualify-bundle`, `plan-run`, `process-run`, `run-scores`, `compile-operating-policy`,
  `validate-operating-policy`, `characterize score-cache`, the default word (control quantile, false
  discovery rate, night), the threshold rule, the power-limit word and the fixed-word outcome, with their
  tools, tests and docs. Bundles already qualified, such as the Pathfinder's, still validate. The run readers
  of `run-spectrogram` and the input counts move to `run_readers.py`. Calibration on data is future work.
- The calibration products are no longer recorded or read. Kotekan's templates drop `dtv_calibration_mode`. A run
  records only `dtv_mask` and, with kotekan#1924, `dtv_stat`. Removed: `run-spectrogram`, `run_readers.py` (its path
  helpers move to `run_files.py`), `tools/analyze_dtv_run.py` and `tools/make_pathfinder_mock_run.py`.
  `check_pathfinder_dtv_run.py` no longer reads fine powers or fine support or plots spectrograms,
  `combine_pathfinder_dtv_run.py` combines `mask` and `stat` by default, and `pathfinder_preflight.py` checks for
  `mask` and `stat` only. Older runs that hold `dtv_powers`, `dtv_fine_support` and `dtv_fine_powers` still combine.
- Archive frame-power measurement removed: `characterize` (archive, histogram-frames, fine-histogram-frames),
  `chime-plot`, `validate-products`, the per-pilot product readers and contract, the archive health gate,
  the era and block code, `tools/audit_per_pilot.py` and the product docs. The detector, its synthetic
  validation, capture replay and the live-run checks stay.
- FDR default word follow-ups: with `--night`, a channel whose captures record no frame time uses all its frames
  (`frames_used` `all (no frame time)`, with a warning) instead of stopping the calibration; a channel with no night
  or no decided frames says so in `word_source`; saturated frames are left out of the control null and the channel's
  frames, as in the dissertation; a plan's `word_q16` is named in the report's `default_word_rule`;
  `tools/calibration_length.py` skips a part with too few control frames for the tail fit, and leaves the word
  `2^64 - 1` out of its correlation with the inputs. Plans from `plan-run` carry no passband factor, so `g = 1`.
- Handover docs: `docs/CALIBRATION_RUNBOOK.md`, the manual calibration from recording to post-deployment checks,
  and `docs/AUTOMATIC_RECALIBRATION.md`, the design of a running recalibration (not built).
- The v3 default word of `calibrate-bundle` is now the dissertation's false-discovery-rate word: the smallest
  score of the channel at which the share of control frames above `eta / lambda_c` over the share of the channel's
  frames above `eta` is at most 1% (`pi0 = 1`), with the control share empirical while 20 control frames exceed and a
  generalized Pareto tail beyond (`false_discovery.py`). A channel with no qualifying score, a channel without captures
  and the control get the word `2^64 - 1`, which masks nothing more (frames with `d_rho = 0` or a word above it are
  still rejected). The tail fit needs 20 control frames strictly above the 98th percentile (about 1000 with a
  decision). Applied to the archive score cache, the rule gives the dissertation's `default_words.json` words on all
  23 channels; the test checks the rule, not `calibrate-bundle` end to end.
  The earlier rule, the control's 1% word scaled by `lambda_c`, stays as `"default_word": {"rule":
  "control_quantile"}` (`--default-word-rule` of `plan-run`, `process-run` and `tools/calibration_length.py`), so the
  Pathfinder runs and earlier bundles are reproduced with it; a plan without the key now gets the new rule.
  `default_word.fdr_level` sets the rate. The pilot-seen gate and the control's false-alarm check still use the
  control's 1% word. The rule needs scipy (`pilot-proxy[calibration]`).
- `combine` groups a run's one-window files by their bound channels and leaves out a half whose labels are all
  negative. kotekan#1930 labels an unused fine-power row -2 where earlier builds wrote -1, so one acquisition can hold
  both. DD001 lists kotekan#1925 and #1930 as merged.
- New calibrations write fine decision v3, which Kotekan runs since kotekan#1924. `calibrate-bundle`, `plan-run` and
  `process-run` write v2 or v1 only when the plan or `--decision-version` names it. `export-runtime-weight-bundle`
  writes its pending profiles under the same version, with no search geometry for v3, and
  `export_runtime_weight_bundle` takes `decision_version`. A v3 profile needs a receiver channel-id namespace, so a
  bundle of `reference_800mhz_pfb`, which has none, must name v2 or v1. `process-run`'s `summary.md` names the
  decision version on its first line. The operating-policy example is a v1 bundle.
- Removed the September evidence packages `docs/evidence/ca_os_archive_bulk_2026-09-29` and
  `ch37_rank_injection_2026-09-30`, and their index `F1_INVENTORY.md`. They chose the bulk mask and the CFAR rank
  of fine decisions v1 and v2, which v3 does not use, and nothing reads them. Under frame-health gate v2 their bulk
  statistics move only in the last printed digit. Git history holds them, and RFIsher a281112 reproduces their
  ledgers.
- Kernel core 4.2.1: `kernel_accumulate_row_sums` is gone, and a single channel launches the batched row-sum
  kernel at batch 1. Output is unchanged (117 GPU tests and the CUDA test binary pass on an RTX 5000 Ada), and the
  times are within the run-to-run spread of 4.2.0. Kotekan vendors core 4.2.0 until its copy is updated.
- `tools/threshold_rule.py` requires `--table`, the RFIsher channel table of the telescope, so the CHIME table is no
  longer used when it is left out.
- The power-limit test divides the corrected estimate and its margin by the pilot passband factor `r_c`, as the
  dissertation's BAO test does. A power-limit plan (and the `--power-limit` file) must give `pilot_passband` for every
  channel, the control included; for CHIME it is `r_c` of the dissertation's `pilot_passband.json`. Without it the test
  read each ratio low by `r_c^2`. `limit_test` takes `pilot_passband`, and its `x` and `upper_shelf` are on the sky.
  The report and `bundle.decisions.json` record the factor.
- Removed the v6 archive pipeline (`src/pilot_proxy/archive/`, `products/acceptance.py`) and the commands
  `chime-survey`, `chime-inventory`, `chime-scan`, `chime-combine`, `audit-archive-health` and `products
  check-archive`, with the CANFAR scripts, `setup_env.sh`, `launch_gpu_session.py`, the archive freeze and monitor
  scripts, `tools/audit_local_archive_run.py`, the `archive` pip extra and its docs. The archive scans of record were
  made with an earlier release; tag `pre-purge-2026-11-23` holds the code, and every path is in
  `tests/data/removed_paths.txt`. The `archive-integration` CI job keeps its name and runs the current-identity
  checks.
- Removed the injection workflow: `inject-pilot-tone`, `analyze-injection-recovery`, `chime/injection.py`,
  `chime/injection_recovery.py` and `characterization/injection.py`.
- `archive_health.py` keeps only the v2 frame-health gate (`evaluate_frame_health`); the archive health audit is
  removed. `validate_identifier` moved to `pilot_proxy.config.instrument`, and `chime/baseband_format.py` reads the
  instrument from there. UG001 and DD001 no longer describe the removed commands, and their PDFs are rebuilt.
- The archive frame-health gate is `pilotproxy_archive_frame_health_gate_v2`. It adds the reason
  `fill_samples_above_one_percent`, which excludes a frame whose `fill_sample_count` is more than 1% of
  `railed_sample_total`, so a frame that only partly overlaps absent baseband is no longer counted as healthy. The
  rule applies to per-pilot v5/v6 products and refuses one that lacks the fill count; archived products store no fill
  count and are unaffected. The histogram and fine-histogram exporters refuse ledgers, preflights and coarse exports
  written under the v1 gate, which must be regenerated, and a partly filled valid frame makes the exact spectrum
  correction unavailable.
- `test-bundle` accepts a masked fraction when `|bias| <= std`, the criterion of the dissertation's BAO test. Frames are
  grouped by the UTC hour of their time. The bias is the test's mean masked fraction less the calibration's, both
  weighted by frames, and `std` is the standard deviation of the calibration's hourly fractions at the same word.
  The rule applies to each channel at the word the stage applies and to the control at the control word, over its
  night frames with the night option. With `std` 0 only a bias of 0 passes, and a calibration of fewer than two
  hours fails. Captures that record no frame time (`chord_baseband`) are binned by capture, and the report says so.
  `calibrate-bundle` records `masked_by_hour` for each channel and for the control, and `applied_masked_by_hour` at
  a BAO word. A report without them fails and asks for a recalibration. Both checks stay blocking. They used to be a
  binomial tail on the control and a bootstrap interval over captures, which treat the frames as independent; on
  Pathfinder Run 1 they failed every calibration length. `masked_interval` and `applied_masked_interval` are no
  longer written, and `knee_interval_q16` only for v1 and v2 channels. `PATHFINDER_RECALIBRATION.md` asks for
  whole sidereal days of calibration, since Taurus A transits once per sidereal day.
- `tests/core/test_default_word_pin.py` pins the v3 default words against the dissertation
  (`data/assembly/default_words.json` at 03ca6bb): the control's night and all-frame 99th percentiles and the 24
  default words, from the control's keep words of the v3 score cache (`tests/data/v3_control_ch37_keep_words.npz`,
  withheld from the code-only cut). `bundle_calibration.control_quantile_q16` is the quantile step that
  `calibrate-bundle` uses.

- Removed `runtime_candidate` (the archive operating-curve candidate builder), its tests and
  `docs/ARCHIVE_POLICY_CANDIDATE.md`; nothing called it. The operating-policy compiler no longer has archive-review
  branches (`review_only_candidate_freq_ids`, `candidate_configuration_complete`), and the bundle validator refuses
  `provenance.threshold_selection`, which only the candidate builder wrote.
- `calibrate-bundle` computes null scores for v1 and v2 only. With no control, the v3 first word is the quantile of
  the exact keep words of the simulated white-noise powers, as with a control (32 inputs: 122738 to 122739 Q16).
  `simulated_null_scores` is replaced by `simulated_powers`, and `null_scores` refuses v3.
- Fixes from the 2026-11-22 review:
  - CHORD and Pathfinder weights in raw input coordinates are the mirror of the post bank; they were the post bank,
    blind to an upright pilot. `pack_channelized_streams_for_detector` takes a required `time_reverse_windows` flag
    (the bundle's `time_reverse_detector_windows_before_kernel`) in place of `nyquist_zone`, so CHORD packing
    reverses in zone 1. CHIME banks and packing are unchanged.
  - The operating policy compiles a no-pilot channel at the word the stage applies (`reject_all` at the reject
    word 1, otherwise finite) and lists it under `no_pilot_freq_ids`, instead of recording it as unmasked; a pending
    no-pilot channel leaves the policy incomplete. `expected_masked_fraction` is removed.
  - `calibrate-bundle` leaves out RFI dishes whose `dish_label` is stored as bytes, and refuses a plan whose control
    channel is not also under `channels`, which gave a bundle without the channel-37 row.
  - Capture replay accepts bundles with the channel-37 control row and scores a bound control like a pilot.
  - Good-input counts drop the `-1` rows the writer fills for a mask frame that has not arrived.
  - Plans and score caches of a run with untimed windows follow recording order, not `fpga_seq_num`.
  - The era rule no longer opens an instrument-change boundary when the input map returns after a one-month
    excursion; `characterize archive` eras are named the monthly-state rule (`monthly-state-eras-v3`), not the
    dissertation's era rule.
  - `PRODUCT_SCHEMA.md` and `products/reader.py` name the writer of the v5 products of record (pilot-proxy
    2.0.0.dev0, core 2.3.0, in the private development repository), not the code on main.
  - `inject-pilot-tone` works in slabs of 8192 rows; peak memory was about 50 times the baseband dataset.
  - `analyze_dtv_run.py --ranges` has no default (the default file was deleted); `calibration_length.py` takes
    `--night`, as `process-run` does; `prepare_fine_validation_waveforms.py` runs the generator from the checkout
    and records each source's sha256.
  - Removed with no callers: `characterize spectrogram`, the anchor estimator, bootstrap and contrast writers in
    `anchors.py` (the marker bins and bulk mask stay), the residual health views, and `tools/fused_real_receipt.py`,
    whose input has had no producer since `d3a3749`.
  - Tests that could not fail now can, and a golden v3 bundle (`tests/data/v3_bundle_golden/`) pins the applied
    word and role of each channel.
- Removed code and data that neither the live system nor the dissertation uses. Every removed path is listed in
  `tests/data/removed_paths.txt`, and tag `pre-purge-2026-11-23` (63e72e8) holds them:
  - the LimeSDR/SDR bench: transfer sweep, live handoff, antenna controls, smoke and reference captures,
    distribution reference, OTA protocol, the SDR upgrade adapter and streaming model, and the vendored LimeSuite
    headers;
  - the synthetic SNR and estimator-transfer bench: commands `evaluate-snr`, `plot-results`, `summarize-results`,
    `quantize` and `bench`, the testbench harness, AWGN and quantize modules, `current_geometry_sensitivity.py`,
    `audit_settled_waveform.py`, `run_estimator_transfer.sh` and `examples/quickstart.sh`. `evaluate_snr.py` and
    `sensitivity_study.py` keep only what the pinned benchmark drivers import, whose bytes are unchanged;
  - the survey stress and durability tests, and the estimator-transfer freezer with its test;
  - the `chime-run` and `chime-inspect` commands, the batch runner and segmented input; `chime-scan --source
    local` covers staged directories. The analyzer's weight-manifest and reference-placement checks moved into
    `archive/detector.py`;
  - seven early `docs/evidence` studies (mask/residual frontier, M scaling, fine-gain Monte Carlo and its
    correction, SDR bench, and the first digital and OTA estimator-transfer freezes).
- `combine_pathfinder_dtv_run.py` combines an acquisition again when recv has added files since it was combined
  (windows written after a quiet gap in the same acquisition). `combine.json` now lists the files it combined
  (`sources`). If files it combined before are gone, combining again would drop their windows, so the tool refuses
  and exits 1. An acquisition combined by the older tool, whose `combine.json` has no file list, is skipped as
  before. A combined file is reopened after it is combined again in the same process.
- `pathfinder_dtv_switch.py` refuses to switch the mask on at a node whose DtvRfiMask bundle is detect-only (a
  calibrated channel with no `mask_qualification` record), before any POST: Kotekan stops on such an update. It
  reads the `pilot_profiles_path` in each node's `/config`, or a copy given with `--bundle-dir`. An
  `http.client` error no longer aborts the switch loop.
- `scripts/canfar`: `canfar_supervise.sh` ends at the run's terminal state as `scan_scope.json` records it (every
  unit completed or quarantined, none failed, capped or unprocessed), not on an "incomplete requested scope" line
  in the log tail, which is also printed when retryable units are left. `canfar_closeout.sh` checks each channel's
  scope the same way before it copies a product, and stops if a verification step fails.
- `tools/audit_per_pilot.py` maps channel 37 to freq_id 491 (the control) and takes `--bank` for products made
  with another weight bank, such as the control's `chime_dtv_weights_k128_r14_37.bin`.
- The archive tests place channel 15 at 476.171875 MHz, the centre of freq_id 829; 476.3125 MHz was off the CHIME
  grid. The annotation of `reference_800mhz_pfb.json` gives its ascending channel formula.
- `inject-pilot-tone` dithers the tone it adds: each component gets `floor(tone + U)`, with `U` uniform on [0, 1)
  from the seeded generator. Rounding the integer data plus the tone added `round(tone)`, so a tone below 0.5 LSB
  left the file unchanged and a larger one came out as a staircase (1.38, 1.54 and 0.64 times `a^2` at `a` = 0.6,
  0.8 and 1.5). Each manifest entry adds `realized_amplitude_lsb` and the added
  `dither_variance_lsb2_per_component` (at most 1/4). A zero-amplitude copy is still byte-identical.
- `tools/audit_local_archive_run.py` accepts the `storage_service` that `chime-scan` writes in each execution
  record (null, or the replica it used) and refuses any other extra key. Before, the closeout failed on every
  complete run.
- Every site that applies a fine_decision_v3 word uses the word the stage applies (`v3_word`): the power-limit
  word where calibration wrote one, and the default word otherwise. `compile-operating-policy` binds a v3 channel
  or control at that word, so a v3 control and a v3 channel with no power-limit word now compile. It used to
  require `power_limit_multiplier_q16` on every deployed v3 channel and on a v3 control. `run-spectrogram`,
  `run-scores` and the `process-run` summary keep v3 frames at that word and name it in `word_q16`,
  `current_threshold` and `masked_summary.csv`. The summary also gives that word's `eta` and `word_source`, and
  its scale is still that of the default word. `analyze_dtv_run.py` matches archive ranges at that word. For
  bundles with no power-limit word, and for v1 and v2 bundles, `run-spectrogram`, `run-scores`, `process-run` and
  `analyze_dtv_run.py` give the same outputs as before.
- A fine_decision_v3 channel with no passing BAO word, or with no captures, carries the reject word 1 as its
  `power_limit_multiplier_q16` (`REJECT_WORD_Q16`) instead of no power-limit word. DtvRfiMask and the relay apply
  that word, and it keeps only a frame with no target power, so they mask the channel whole without a permanent
  list, which the Pathfinder templates do not pass. Before, both decided such a channel at its default word.
- A channel whose calibration captures never showed its pilot gets the reason `pilot not seen in the calibration
  captures`. It used to get `pilot not seen`, the 2026-10-12 wording of the threshold rule's `DTV without a
  matching pilot`, so `compile-operating-policy` left it unmasked (`pass_all`); it is now `reject_all`.
- `test-bundle` finds shared test and calibration data by identity as well as by path. `calibrate-bundle` records
  `calibration_capture_ids` and the control's `capture_ids`: a recorded window by its time, sequence number and
  frequencies, any other capture by its size and the SHA-256 of its first and last MiB. A copy, a hard link, or the
  same windows read per window, combined or from a several-frame file no longer pass as new test data. A report
  without the identities is compared by path alone.
- `tools/calibration_length.py` gives the fine decision v3 words with no floor or anchor: each channel's default
  word and, with `--power-limit` (the `power_limit` threshold), its power-limit word. With `--power-limit` each
  part of a split needs the `min_captures` that a power-limit word must keep, 30 unless the power-limit plan sets
  another. The v3 default word needs no captures of the channel, and with no power limit the tool sets 30 for the
  masked fractions. The v1 and v2 output without `--power-limit` is unchanged.
- The Pathfinder run tools no longer pass a fine_decision_v3 run they could not read. `check_pathfinder_dtv_run.py`
  reports a v3 channel with no `dtv_stat` rows as an error (exit 1) instead of reading its all-zero `dtv_mask`
  rows as 0% masked, and counts its windows without `dtv_stat`. It and `compare_pathfinder_dtv_mask.py` refuse
  a directory with `dtv_stat` files when `--bundle-dir` is not given, and the check stops when two different
  windows share an `fpga_seq_num`, as acquisitions on either side of an F-engine resync do, instead of letting
  one replace the other. `compare_pathfinder_dtv_mask.py` compares the
  bundle's v3 channels by default, counts a block read from both a per-window and a combined file once, and exits 1
  when a check fails or a frequency could not be compared. `analyze_dtv_run.py` reads a not-evaluated v3 row
  `[0, 2^64 - 1]` as untested, not as a valid test, reports unequal frame counts instead of failing in a
  reshape, and takes `--domain` for a two-domain CHIME run, whose two streams it used to read as one.
  `pathfinder_preflight.py` requires `dtv_stat` to be sent, received and written when the detector writes it
  (kotekan#1924). The `test` extra installs `hdf5plugin`, so the run-tool tests no longer skip in CI.
- `replay-fine-capture` checks fine_decision_v3 captures against `dtv_stat`, listed in the plan's optional
  `raw_files.stat`; a v3 plan without it is refused. A v3 row's recorded pair must equal `fine_stat_v3` of the
  reference fine powers bit for bit, and its `dtv_mask` row must be 0, as the detector writes it. The decision at the
  applied word (`masks_from_stat` at `v3_word`, `d_rho = 0` masked) is exported as `expected_decision`, and
  `bundle_multiplier_q16` of a v3 row is that word. The replay used to compare the recorded mask with the v3
  decision at the default word, so every frame flagged at that word was a mismatch, a `d_rho = 0` frame was expected
  kept, and the pair was never read. The reader still takes only the pinned metadata ABI, which predates
  `dtv_stat`, and only `rawFileWrite` files with `chord_freq_id` bundles. CHORD writes `dtv_stat` with
  `hdf5FileWrite`, so the command cannot yet replay a recorded v3 capture.
- `test-bundle` checks each channel's masked fraction at the word the stage applies: for a v3 channel with a
  power-limit word, that word (`v3_word`), against the interval `calibrate-bundle` now also records at it
  (`applied_masked_interval`). It used to test the default word only, so a qualified BAO word had no
  out-of-sample test. A report without the interval fails the check and asks for a recalibration.
- Bundle validation refuses fine_decision_v3 rows when `receiver_channel_id_namespace` is null, as Kotekan does
  at startup (DtvRfiMask maps v3 words by receiver_channel_id).
- `calibrate-bundle` takes an optional night site, `"default_word": {"night": {"latitude_deg": ...,
  "longitude_deg_east": ...}}`, and then sets the control word over the control frames recorded with the Sun below
  the horizon there (`sun.py`), as CHIME's 21 cm analyses use the data. In the day the Sun is common to every input
  and raises the control's scores; on the CHIME archive the all-frame 99th percentile is 1.716 and the night one
  1.133. The power-limit corrections still read every control frame, the report's control record gives the site and
  the night frame count, and `test-bundle` counts the control's false alarms over its night frames. `plan-run` and
  `process-run` write the block with `--night LATITUDE LONGITUDE`. Frame times come from each `dtv_fine_powers`
  window and each `chime_baseband` capture (`time0_ctime`); `chord_baseband` captures record none and are refused.
- Removed files nothing used: the v1-geometry rescoring CLI `detectors/narrowband_marker/rescore.py` and its
  tests, `scripts/check_scan.py`, three SDR tools (`audit_sdr_streaming_throughput.py`,
  `benchmark_sdr_upgrade_streaming.py`, `plot_sdr_antenna_controls.py`) and the two standalone figure wrappers.
  `tests/data/removed_paths.txt` names the last commit that holds each.
- `bundle_calibration.null_level` is removed. `bundle_calibration.weight_norms` gives a channel's weight norms, and
  `detector_contract.null_power_ratio_from_weight_norms` their null level `mu_0`.
- The power-limit test of `calibrate-bundle` takes only the control frames that the decision decides (keep word
  below `MAX_SCORE`), and a word at which the control keeps no frame gets an infinite selection-shift error, so it
  cannot pass. Both match the dissertation, and neither changes an archive outcome.
  `power_limit_word.ratio_excess` forms the excess with the products' `pilot_excess_from_fine_powers` from the
  weight norms, so the two agree exactly and float fine powers are refused.
- A power-limit plan must give `curvature` for every calibrated channel and `margin` (0 where measured as none);
  `calibrate-bundle` and `plan-run` refuse a plan without them. Both used to default to zero, which on the archive
  would pass channels 21, 29 and 32 under the worst case. With the dissertation's offset differences and route
  term, the test reproduces the dissertation's worst-case test to 1e-13 (`docs/evidence/bao_word_crosscheck_2026-11-22`).
- `docs/evidence/v3_timing_laptop_2026-11-21` records the v3 core timing on the laptop RTX 5000 Ada (core 4.2.0,
  no correlator load), and the DD quotes it. The deployment GPUs are not yet timed under v3.
- `qualify-bundle` refuses a test report with no passing masked-fraction check of a calibrated channel, so a channel
  the test plan left out is not qualified untested.
- Under v3, the pilot-seen gate of `calibrate-bundle` counts the frames whose keep word passes the channel's default
  word, not the unscaled control word, so a channel with a scale above 1 no longer reads its noise as the pilot. A
  channel with no captures in a power-limit plan gets a `not useful` decision (`no captures`), so the operating
  policy masks it whole.
- The scale of the v3 default word is written `lambda_c` in the docs, as in the dissertation.
- The operating-policy compiler requires the consumer capability `dtv_stat_v3_v1` when the bundle holds a
  `fine_decision_v3` profile: the consumer reads `dtv_stat` and applies the v3 words (kotekan#1924). It used to
  ask only for the v1/v2 capabilities.
- `test-bundle` fails the masked-fraction check of a channel calibrated with no captures, with a message, in place
  of a KeyError on its missing `masked_interval`.
- The power-limit test of `calibrate-bundle` forms its excess as the frame-level ratio `e = F / mu_0 - 1`
  (`power_limit_word.ratio_excess`, the products' normalized pilot excess), with each channel and the control at
  the null level of its own weights, as the dissertation does. It used to divide by a median of the bin ratios,
  under v3 over the even bins farther than 96 fine bins from the pilot; `shelf_reference`, `SHELF_HALF_WIDTH` and
  `median_excess` are removed. The report gives `estimate`, `mu0` and the control's `control_mu0` with each test.
- Under v3, a channel that fails the power-limit test of `calibrate-bundle` carries no `power_limit_multiplier_q16`,
  so Kotekan and the relay decide it at its default word, and the operating policy masks it whole. It used to carry
  the unscaled control word, which they would have applied in place of the default word. The report gives
  `power_limit_word_q16: null` and the reason in `power_limit_word_source` (`none, power limit: <reason>`).
- `tools/prepare_fine_validation_cache.py --channels` builds the fine-validation cache of a channel outside the
  record campaign, such as the channel-37 control. Its case indices continue the record order (37 takes 644-671), so
  `validate_fine_detector.engine_for` loads them unchanged. `--path-map` relocates the recorded preparation paths,
  which stay checked by SHA256, and `--prior-preflight` names the reserved seed ledgers. The new
  `tools/supplement_fine_campaign_plan.py` derives a sealed campaign plan for such a cache from the record plan,
  with the record's protocol and the whole 0.75 dB level lattice in `levels_db`.
- Under v3, the power-limit test of `calibrate-bundle` reads the control at `floor(u / lambda_c)`, where `lambda_c` is the
  channel scale of the default word, so a control frame counts as kept at the channel word `u` when its keep word
  is at most `floor(u / lambda_c)` (`bundle_calibration.control_words_at`). The default word and the selection shift
  then map the control onto the channel the same way, as the dissertation's v3 rerun does. The null of the control
  (all its frames) is unchanged, and the report gives `control_word_scale` with the corrections.
- The v3 default word of `calibrate-bundle` is the control's word at `null_quantile` (99%), from its exact keep
  words, scaled to each channel's null level `mu_0,c g_c / (mu_0,37 g_37)` and rounded up to Q16, in place of the
  knee. `mu_0` comes from the stored weight norms (`bundle_calibration.weight_norms`), and the passband factor `g` from the
  optional plan block `"default_word": {"passband_factor": {channel: g}}` (1 where not given). A v3 channel with no
  captures gets the same word. The report gives `control_quantile_q16`, `reference_level` and each channel's `mu0`,
  `passband_factor` and `scale`. On the archive it reproduces the dissertation's v3 default words exactly. v1 and v2
  bundles keep the knee and floor.
- `combine_pathfinder_dtv_run.py` also combines `dtv_stat`, the `[n_peak, d_rho]` rows that a fine decision v3 run records,
  so a v3 run can be combined like the others.
- The Pathfinder tools read fine decision v3 runs. `fine_decision.masks_from_stat` turns recorded
  `[n_peak, d_rho]` rows into dtv_mask decisions at a word (exact at the keep boundary; unevaluated rows are kept,
  missing blocks are -1, `d_rho = 0` is rejected), and `run_files.v3_words` gives each v3 channel's N2 word. With
  `--bundle-dir`, `check_pathfinder_dtv_run.py`, `compare_pathfinder_dtv_mask.py` (with `--mask-control` for the
  control) and `analyze_dtv_run.py` decide the v3 channels from `dtv_stat`, whose dtv_mask rows hold 0.
- Kernel core 4.1.1 allocates the completion counter of `PilotProxy_Compute_FineStatV3_U64` in
  `PilotProxy_Create`, so that no compute entry allocates device memory.
- Fine decision v3 is added beside v1 and v2, as kernel core 4.1.0 and, with no anchor or search width, 4.2.0.
  The kernel writes the statistic `[n_peak, d_rho]` per frame in place of a mask: `n_peak` is the largest
  `2 S_t[b]` of all 256 fine bins, so the padded bins catch a pilot between two independent bins, and `d_rho` the
  median reference power `S_lo + S_up` of the 128 even bins (rank 63, zeros included), with no bulk mask or rank.
  A v3 bundle block carries no `anchor_bin` or `designated_half_width` (the validator refuses them), and the v3
  null gives one score per frame. The consumer applies its word with
  `pilotproxy_v3_keep` (`cuda/pilotproxy_decision.h`), which keeps a frame when
  `n_peak * 2**16 <= word * d_rho` in exact 128-bit products and returns 1 to keep and 0 to flag,
  as Kotekan's RFI mask does; `d_rho = 0` means no decision. The entry point is
  `PilotProxy_Compute_FineStatV3_U64`, and the Python reference is `fine_stat_v3`,
  `fine_keep_v3` and `fine_keep_word_v3`.
- Runtime bundles can carry fine decision v3. A `fine_decision_v3` block names no
  `bulk_mask_words_hex`, `cfar_rank` or `marker_guard_bins`, and the validator refuses them. It carries
  `cfar_multiplier_q16`, the default word, and may carry `power_limit_multiplier_q16`. `calibrate-bundle`
  writes v3 when the plan names it (`plan-run` and `process-run` take `--decision-version`): with the `power_limit` threshold the tested
  word becomes the power-limit word, and the default word is written beside it. `test-bundle`, the run
  scores, the spectrogram, the capture reference and replay and the operating policy read the v3 geometry
  with `calibration_geometry`, and the operating policy checks the power-limit word. New calibrations still
  write v2 until Kotekan runs v3.
- Runtime bundles carry fine decision v2. `calibrate-bundle` writes `fine_decision_v2` unless
  the plan names `decision_version`, and its words, floor and null scores follow that version.
  The bundle validator, `test-bundle`, the run scores, the capture reference and replay, and the
  operating policy read each channel's version. Bundles of `fine_decision_v1` stay valid.
- Fine decision v2 is added beside v1. It reads the largest target bin of the search
  against the median of the reference powers of the background bins,
  `2 S_t[b] * 2**16 > multiplier_q16 * den_r`. The Python reference is
  `fine_mask_decision_v2`, `fine_required_multiplier_q16_v2` and
  `required_multipliers_by_rank_v2`, the kernel entry points are
  `PilotProxy_Compute_FusedFineMaskV2_U64` and its `WithSupport` form, and
  `final_score_arrays` takes `decision_version=2`. Fine decision v1, the bundles and the
  detector contract are unchanged.
- `calibrate-bundle` (the plan key `threshold`), `plan-run` and `process-run` (`--threshold`) take a threshold choice. `knee` is
  the default. `power_limit` gives each channel the word that keeps the most frames
  under a checked residual power, the BAO acceptance test with the RFIsher table. It
  uses the same fine powers, measures the null and the selection shift on the control,
  and writes `bundle.decisions.json` for the operating-policy compiler.

## 1.1.0, November 13, 2026

The release was withdrawn on December 24, 2026. The version string dates from October 24.

- `plan-run` splits a detect-only run into a calibration plan and a test plan.
- `run-spectrogram` plots the fine powers of a detect-only run with and without the mask.
- `calibrate-bundle` accepts the control channel as a bound channel, so a run records
  it for the next calibration.
- `calibrate-bundle` and `test-bundle` read the `dtv_fine_powers` files of a detect-only
  run, so calibration no longer needs baseband voltages, and empty capture lists give a
  first bundle from the telescope parameters.
- `calibrate-bundle` sets each channel's word at the knee of its kept fraction, over
  the 65-bin search of record, with a floor from the control channel. Channels with
  no pilot or fewer than 30 captures take the floor. `test-bundle` compares each
  masked fraction with the calibration, and its plan takes `channels` in place of
  `strong` and `quiet`.
- Bundle manifests record profile file names, so a bundle holds no local paths.
- The CHIME era lists moved out of the repository. `projects/chime_atsc/eras/`
  holds empty stand-ins, and archive characterization needs the real lists copied in.
- `pilot-proxy calibrate-bundle` builds a detect-only commissioning bundle from
  captures, and `pilot-proxy test-bundle` checks a bundle on other captures.
  `docs/RUNNING_THE_DETECTOR.md` describes the capture, calibrate, test and deploy
  loop. `tools/extract_baseband_channels.py` and `tools/analyze_dtv_run.py` support it.
- **Breaking threshold-model change:** selection now maximizes retention under
  both an upper first-order bias criterion and a checked finite-power limit.
  It uses RFIsher schema-v3 tables and the declared model normalization
  `a = power_scale*x**2` in mK^2. This replaces the knee, stack-amplitude ratio,
  temporal-gain and recent-year selection rules. Observing-time cost is
  `1 / kappa`; the earlier duty factor and 20-year cutoff are removed.
- `tools/threshold_rule.py` requires `--power-limits`, a JSON mapping of channel
  numbers to checked positive additive powers in mK^2. It removes
  `--policy-budget`, `--finite-budget` and `--calendar-factor`, and writes
  `pilotproxy-power-decisions-v3`. Update readers for the new fields; the old
  knee, gain and recent-year diagnostics are absent. Channel 37 remains a
  background control and is excluded from operating-word selection.
- The Python threshold API requires `power_scale=` for `bias_over_sigma` and
  `decide`, and `power_limit=` for `decide`. The old strength/gain helpers and
  `decide_guarded` are removed. Score-cache construction now takes
  `--metadata`, `--output` and optional `--current-word`, and writes
  `pilotproxy-score-cache-v2`; it no longer derives a knee or accepts the
  earlier working/export manifests. Use the recorded source revision when
  reproducing the older model and its decisions.
- Remove obsolete confidence-band, capture-transfer, mask-frontier,
  transmitter-census and power-era study code. The commands
  `analyze-transmitter-census`, `characterize power-eras` and
  `characterize era-boundaries` are removed. Dated evidence and configured
  receiver-state intervals remain available.
- Fix numerical edge cases, input and schema validation, CLI failures,
  report publication and retry behavior. Add regression coverage for archive,
  receiver, runtime and statistical workflows. Inventory compatibility now
  uses explicit legacy cases and the retained v5 inventory, removing the
  obsolete July-inventory dependency. CUDA arithmetic and shipped weights
  are unchanged.
- Detector core 4.0.0 renames the native interface: the Python class to
  `PilotProxyKernel`, the C API to `PilotProxy_*`, macros to `PILOTPROXY_*`,
  the native library to `libpilotproxy.so`, and source files to
  `pilotproxy_detector.*` / `pilotproxy_reference.*`. Consumers must be
  rebuilt, since the earlier names are not aliases. Arithmetic and product
  schema v6 are unchanged. `docs/TERMINOLOGY.md` maps the names.
- `STACK_AMPLITUDE_RATIO*`, `temporal_gain` and `minimum_family_gain` replace
  `COHERENT_FRACTION*`, `coherent_gain` and `admissible_min_gain`. The third
  argument of `strength` is `stack_amplitude_ratio`, including keyword calls.
- Injection-recovery and result-summary schema v2 use `power_ratio` and
  `power_ratio_histogram_png`. Existing reports and weight bytes are unchanged.
- The threshold rule defaults to the paper's ideal calendar year, `1 / kappa`.
  To reproduce the duty-based times and decisions of the frozen records, pass
  `calendar_factor=LEGACY_CALENDAR_FACTOR` (CLI: `--calendar-factor
  6.574444324363269`). The paper's outcomes and words are the same under the
  ideal-year convention. Saved records are not rewritten.
- `--policy-budget` accepts the combined nominal-strength caps, and
  `--finite-budget` is an alias. Empty recent-year support rejects the
  candidate instead of raising an indexing error. Invalid budgets and time
  factors are refused.
- The CHIME receiver profile states its channelizer response as
  `sinc_hamming`: CHIME's F-engine is a 4-tap, 2048-point PFB with a
  sinc-Hamming window (Amiri et al. 2024, arXiv:2408.00172). The CHORD
  profiles keep `implementation_specific`.
- `channelizer.frequency_axis.nyquist_zone` replaces `spectral_sense`. The
  channel-internal spectrum is mirrored when the zone is even: CHIME samples
  400-800 MHz at 800 MS/s in zone 2 (mirrored), CHORD samples in zone 1, and
  the reference testbench mixes its band down to zone 1. The detector weight
  coordinate is `post_nyquist_zone_normalization` (input
  `post_nyquist_zone_normalized`), and `--nyquist-zone` replaces
  `--spectral-sense` in `evaluate-snr`, `quantize` and the study tools. In
  Python, `ReceiverProfile.nyquist_zone`, the `nyquist_zone=` keywords and
  `apply_nyquist_zone_to_detector_matrix` replace the `spectral_sense` forms.
- Older profiles, weight manifests, runtime bundles, products and command
  lines that use `spectral_sense` or the `post_spectral_sense_*` names are
  still read, and a manifest's receiver-profile digest of the old
  serialization still binds its profile. Nothing writes the old names.
  Runtime bundles keep every key Kotekan reads.
- The archive and validation studies share one exact sorted-rank scoring
  routine, and JSON validation and capture-file hashing share helpers. The
  independent counting reference and the CUDA arithmetic are unchanged.
  Invalid UTF-8 JSON is reported as a validation error.
- The capture-ratio study driver moves to
  `tools/archive/derive_stack_amplitude_ratio.py`.
- The shipped weight manifests are regenerated, and both weight banks are
  byte-identical. The manuals use the current detector terminology and show
  the implemented Kotekan mask path, and the documentation describes the
  current code. Incremental builds track the CUDA twiddle header. No result
  changes.
- Provenance records name the rewritten RFIsher and RadioFisher commits. No
  result changes.

## 1.0.0, October 22, 2026

Initial public release: detector core 3.0.0 and per-pilot product schema v6. The release was
withdrawn on December 24, 2026.

- Frame powers are the all-bin sums of the exact fine powers,
  `P_r = sum_f S_r[f]`, with `S_r` the uint64 output of the frozen
  `fxfft256_v1` summed over streams. The coarse ratio `F = 2 P_0 / (P_1 + P_2)`
  and the fine statistic come from one spectrum. Detector contract revision 2
  (`pilotproxy_detector_contract_v2`) states this as
  `coarse_power_definition = sum_of_fxfft256_fine_powers`.
- The kernel has no row-domain power branch. The fused entries'
  `d_power_out` carries the fine-power sums, and the staged path sums the
  fine-power entry on the host. Both equal
  `fxfft.fine_power_fx(rows).sum(axis=-1)` exactly. `PilotProxyKernel` refuses a
  library of another core major before binding any entry.
- Per-pilot products (`pilotproxy_per_pilot_product_v6`) keep the exact fine
  terms `fine_power_u64` (`[N, 3, 256]` uint64) with the unsummed
  `p_ref_lower_u64` / `p_ref_upper_u64`, the per-frame PSD
  `psd_frame_db_i16`, and per-frame `railed_sample_count` and
  `fill_sample_count` against `railed_sample_total = 2 * nfft * streams`.
  Fine products are mandatory for every in-band pilot. The writer, the
  validator, `products/reader.py` and `tools/audit_per_pilot.py` enforce
  `p_r[:, 0] == fine_power_u64[:, r, :].sum(axis=1)` exactly.
- Readers open v5 (contract revision 1) and v6 (contract revision 2) products.
  A v5 view replaces the stored row-domain columns by `coarse_columns_from_fine`
  and says so in `frame_power_definition`. The threshold rule and the
  archive-health gate read the excess and ratios through
  `product_contract.frame_powers_from_fine`, `pilot_excess_from_fine_powers`
  and `coarse_columns_from_fine`. Earlier product schemas are refused.
- CHIME run outputs of detector contract revision 1 are validated as records.
  The CHIME plots and `injection_recovery` refuse them, and runtime weight
  bundles must carry contract revision 2.
- `chime-run` stores `fine_power_u64` and the reference split in
  `chime_detector_outputs.npz`, and refuses a detector result whose powers are
  not the all-bin sums of its fine powers.
- Schema tokens are `pilotproxy_result_schema_v2`,
  `pilotproxy_detector_core_profile_v3` and
  `pilotproxy_snr_validation_report_v2`.
- `characterize era-boundaries --line-identity` also cuts an era where the
  pilot line's identity changes: a steady line that jumps by more than the
  marker half-width in one month, or a steady line that becomes unsteady,
  backed by a level step larger than any step the same line makes on that
  channel. Drift of one bin per month never cuts.
