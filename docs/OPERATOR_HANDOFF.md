# DTV detector operator handoff

The purpose of this procedure is to commission the DTV detector on one receiver, from the build to the masked 10-second visibility product. On CHIME each channel's threshold is a fixed word computed from the instrument, the forecast and the coupling ([FIXED_WORD.md](FIXED_WORD.md)). The Pathfinder's words come from a detect-only record ([RUNNING_THE_DETECTOR.md](RUNNING_THE_DETECTOR.md#chord-pathfinder)).

On Kotekan `develop`, the detector runs in every Pathfinder X-engine node (`config/chord/pathfinder.j2`, which includes `config/chord/dtv.j2`), and the recv node writes its products (`config/chord/recv.j2`). REST switches turn the mask (`/dtv_mask_enabled`) and the recording (`/dtv_write_enabled`) on and off until the next restart. `DtvRfiMask` decides each channel from the detector's statistic at the channel's word, and folds that decision and the permanent-mask (reject-all) limit into the RFI mask that the correlators and their valid-sample counts read. This handoff describes fine decision v3 (kotekan#1924), the version that `bind-fixed-words` writes. PilotProxy reads only `fine_decision_v3` bundles. On the CHIME upgrade, the detector runs detect only. Writing the words, binding the bundle and recording a run are in [RUNNING_THE_DETECTOR.md](RUNNING_THE_DETECTOR.md). This handoff covers acceptance and release.

A release requires a bundle bound with `bind-fixed-words`, or `bind-pathfinder-words` on the Pathfinder (or an existing qualified bundle), a verified telescope configuration, an acceptance record, and a site restart and rollback procedure. An exported bundle marked `pending_campaign` and a receiver profile marked `example_requires_data_product_verification` do not meet these requirements. Development bundles are kept apart from accepted releases.

## 1. Build and check the implementation

Use the accepted Kotekan revision recorded in the release manifest. Build with `USE_CUDA=ON` and `WITH_TESTS=ON` on a supported CUDA device. Follow the checkout's `docs/sphinx/compiling/general.rst`, `README.md`, and `docs/sphinx/dev/dev_pilotproxy_testing.rst`. Record the complete build options, compiler/CUDA versions, binary hash, and `external/pilotproxy/VENDOR.json`.

From that checkout, in a Python environment that holds PilotProxy at the commit named in `external/pilotproxy/VENDOR.json` (`dev_pilotproxy_testing.rst` gives the `pip install` command), run the CI entry point with the absolute build-directory path:

```sh
bash tests/ci-scripts/pilotproxy/run_pilotproxy_tests.sh "$KOTEKAN_BUILD"
```

First, set `KOTEKAN_BUILD` to the test build directory of the release manifest. The script checks the vendored files and the installed PilotProxy revision against `VENDOR.json`, and exports development bundles for CHORD and CHIME. The integration tests are run with timeouts and an ephemeral loopback REST port, and the generated files are then removed. The script sets no word for the telescope. Preserve its log and the list of any skipped tests. The sustained-workload command and the required environment variables are given in the validation instructions above. Run the Pathfinder geometry on the intended hardware before acceptance.

## 2. Freeze the telescope and threshold

The release must name the actual receiver, the frequency assignment of each node and GPU, the rendered configuration, and the data population. The Pathfinder example uses 8192 channelized samples per block at 195312.5 samples/s (41.94304 ms), 64-sample detector windows, 128 windows per stream, and 128 input slots. The CHIME upgrade uses a different profile, and its constants must never be copied into the Pathfinder configuration. Verify the real sample encoding, frequency axis, stream order, and preprocessing against captured telescope data.

Record which slots are live, missing, flagged, or connected to RFI antennas, and which are actually summed by the detector. On CHORD, the detector packs every input flagged by `bufferBadInputs`, any RFI antenna among them, as zero, and on CHIME it does the same since kotekan#1880. A configured slot is not necessarily a live independent input, so the release population must be confirmed from current telemetry. The [receiver profile](../configs/receiver_profiles/chord_pathfinder_dtv_fengine.json) and [stream map](../configs/stream_maps/chord_pathfinder_dish_pol_example.json) are examples until that verification is complete.

Freeze these bundle fields for every bound detector row of CH14 to CH36. CH37 is bound with the status `control`. Its decisions are recorded, and it is never masked unless Kotekan's `mask_control` is set.

| Item | Required record |
|---|---|
| Receiver binding | Physical channel, receiver frequency ID, weights and preprocessing |
| Fine score | `decision_version` `fine_decision_v3` |
| Word | Exact integer `cfar_multiplier_q16` of each bound channel: on CHIME from the word table of `pilotproxy fixed-words`, on the Pathfinder from the `words.json` of `pilotproxy pathfinder-words` |
| Control word | Exact integer `cfar_multiplier_q16` of CH37: on CHIME given with `--control-word-q16`, on the Pathfinder from the same `words.json` |
| Provenance | On CHIME the `fixed_word` record, with the word table's SHA-256 and digest. On the Pathfinder `source_product_sha256`, with the SHA-256 of `words.json`, of the report of its check and of any input-count files. On both, for a bundle that masks, the `mask_qualification` record with the SHA-256 of the report and the reviewer |
| Validity | Summed inputs and applicable receiver/input conditions |

The detector takes the largest target power `n_peak` over all 256 fine bins and the median reference power `d_rho` of the 128 even bins, and publishes the pair in `dtv_stat`. A consumer keeps a frame when `n_peak * 2^16 <= word * d_rho` (`pilotproxy_v3_keep`), so a frame at equality is kept. It uses `power_limit_multiplier_q16` where the bundle carries one, and `cfar_multiplier_q16` otherwise. A bundle from `bind-fixed-words` carries only `cfar_multiplier_q16`. A row with `d_rho = 0` has no decision and is masked.

The bundle fixes no search geometry. A pilot anywhere in the channel is searched, and the fine profile holds only the words. A CHIME word is computed from the forecast, the coupling and the receiver. A Pathfinder word is computed from the channel-37 control in a detect-only record of the Pathfinder. Neither transfers to another telescope.

On CHIME, freeze the word table and the channels to bind before the detect-only run, and never change a word on the results of a run. On the Pathfinder, the words are set from a detect-only record by the rule of `pathfinder-words`, and are frozen before the acceptance run. CH37 is a control channel, and a null on CH37 does not show a null on every channel. Synthetic qualification must stay labeled as synthetic. Account for temporal dependence before binomial confidence bounds are used on telescope observations.

`pilotproxy export-runtime-weight-bundle` exports the channels to mask and the control, and `pilotproxy bind-fixed-words` binds the words detect-only (Steps 2 and 3 of [RUNNING_THE_DETECTOR.md](RUNNING_THE_DETECTOR.md)). After the detect-only run, the same words are bound again with `--qualify` and that run's report, which writes the `mask_qualification` record Kotekan requires before it masks. On the Pathfinder, `pilotproxy bind-pathfinder-words` binds the words of the record. Without `--reviewer` the bundle is detect-only, and with it the command writes the `mask_qualification` record.

Bind only channels that carry a word. A bound channel whose profile is still `pending_campaign` stops the whole kotekan instance at its first voltage frame on any node where that channel binds, and on the Pathfinder this stops the correlators of that node as well. A channel with no word can be handled in two ways. It can be dropped from the exported bundle, so that it stays unbound and its `dtv_stat` row holds `[0, 2^64 - 1]`, which every word keeps. It can also be listed in the `permanent_mask_freq_ids` of the detector and `DtvRfiMask`, so that the detector does not evaluate it and the applied mask rejects it outright. That list may name only receiver IDs present on the node, and the Pathfinder template does not set it yet.

The word table gives a word for every channel. It does not say whether a channel is useful at its word, that is how many frames it keeps and at what observing cost. The reviewer chooses the channels to bind, and is named in each bound channel's `mask_qualification`. The record for CHIME is the archive result of the words ([FIXED_WORD.md](FIXED_WORD.md), Archive result): 6 channels pass within the 5-year budget on the whole archive: 14, 16, 21, 23, 25 and 29. On the last 12 months the six stay within it as single frames, channel 14 at 4.92 years, close to the limit, as the faint DTV level rose. That result is for single frames; a run that needs both frames of a pair keeps fewer. The control, CH37, is bound at 76862. Channels not bound are left out of the bundle and are not masked. No forecast applies to the Pathfinder. Its words come from a detect-only record, with `pathfinder-words` and `bind-pathfinder-words` ([RUNNING_THE_DETECTOR.md](RUNNING_THE_DETECTOR.md#chord-pathfinder)).

## 3. Validate the release bundle and configure the fine path

In the matching PilotProxy environment, validate the release bundle:

```sh
pilotproxy validate-runtime-weight-bundle --bundle-dir "$DTV_RELEASE_BUNDLE"
```

Set `DTV_RELEASE_BUNDLE` to the immutable bundle directory recorded in the manifest. Preserve the result and the hashes of all bundle files. Each requested profile must have `fine_calibration.status: calibrated` with its accepted constants and provenance. Schema validation checks the form of the words and says nothing about their quality. Integration-test bundles marked `calibrated` are synthetic fixtures and must never become release bundles.

On the Pathfinder, the release bundle is installed through a Kotekan pull request and named with the render variable `dtv_runtime_bundle_dir`. Its default on `develop` is the detect-only `pathfinder-commissioning-e2e90219`. `/dtv_mask_enabled` and `/dtv_write_enabled` start off at every start. On the live Pathfinder, choco holds both and switches them (`choco set`). Elsewhere, `tools/pathfinder_dtv_switch.py` switches them on a list of nodes at one shared time. It refuses to switch the mask on where a node's bundle is detect-only, since Kotekan stops on that update. The detector runs whenever the bundle loads. On CHORD, the detector command uses `detector_window_samples: 64` and the pipeline `num_times: 8192`. On CHIME, these are 128 and 16384. The stage derives the detector block size from the selected core, and each GPU frame must contain exactly one block.

A bound channel needs a word (section 2). Inspect the startup binding records, where each expected pilot must be bound with the correct receiver ID. On a node with no bound pilots, a zero mask means that the detector is disabled, and it says nothing about the data being clean.

The F-engine template (`config/fengine/include/dtv_chord.j2`) is a test configuration. Its keys and streams differ from the Pathfinder graph, and it must never be pasted into a live configuration.

## 4. Accept shadow operation, then applied operation

Before acquisition, the site owners must freeze the acceptance limits and the responsible reviewer in the release manifest. Begin with recorded masks and the mask off. On the Pathfinder, n2k reads the merged mask of `DtvRfiMask` in this mode too, so it waits for the detector even while the mask is off. On CHIME, n2k does not read the detector outputs. The detector, however, still holds voltage-ring frames while it processes them, so a slow detector can back-pressure the voltage producer and delay n2k. Record-only operation therefore does not guarantee independent progress. Keep the binary, bundle, input population, and configuration fixed during the segment. Record the frame and timestamp coverage, packet loss, GPU cadence and headroom, binding state, mask fractions, and synchronized samples of the voltage, mask and `dtv_stat` products. Recompute the sampled decisions from the saved voltages with the exact bundle, and require exact agreement of the masks and, for v3 channels, the `dtv_stat` pairs. On the Pathfinder, take a triggered baseband dump (kotekan#1954) and compare the `dtv_stat` pairs with `tools/pathfinder_baseband_replay.py` ([RUNNING_THE_DETECTOR.md](RUNNING_THE_DETECTOR.md#baseband-check-on-the-pathfinder)). Confirm the pilot location, the reference occupancy, and the masked fraction of each channel at its word.

The shipped templates record `dtv_mask` and `dtv_stat`. On the Pathfinder both are sent in every mode. The recv node writes files of 448 frames for each sent product, about 20 minutes of all 16 halves, under `/mnt/cs00/data/dtv/acq_<start time>/`. A frame is one NUMA half's window of about 43 s (kotekan#1925). `dtv_stat` is uint64 with the pair `[n_peak, d_rho]` per frequency, and a row the detector does not evaluate holds `[0, 2^64 - 1]`, which every word keeps. `dtv_mask` is int8 per frequency, and the row of a v3 channel stays 0, since `DtvRfiMask` decides it from `dtv_stat`. On CHORD the stage also writes `dtv_fine_support` (int32, 2 per frequency) for `DtvRfiMask`, which holds `(-1, -1)` for every channel. On `develop` the Pathfinder and CHIME templates record it, the frame powers and the fine powers only with `dtv_calibration_mode`, which is off by default and which kotekan#1995 removes (kotekan#2048 for the CHIME template). With fixed words the live checks need only the pair and the visibilities, and capture replay checks the kernel against the CPU reference bit for bit. The 24-hour Pathfinder run of 24 to 25 November 2026 also holds `dtv_powers`, `dtv_fine_support` and `dtv_fine_powers` files. A frame with `d_rho = 0` has no decision and is masked, so a masked frame must be read together with its `dtv_stat` row before it is counted as a detection. Logs and packet-loss monitoring are needed as well, but they cannot replace this check.

`DtvRfiMask` folds the detector decision into the aligned RFImask frame. It reads `stat_buf` and applies `pilotproxy_v3_keep` at the channel's `cfar_multiplier_q16`, or at `power_limit_multiplier_q16` where the bundle carries one. The bundle needs `stat_buf`. The control is not masked by default. Rendering with `dtv_mask_control: true` masks it like a bound channel, in the detector and in `DtvRfiMask`. `permanent_mask_freq_ids` (the reject-all limit) clears a frequency regardless of the detector score, and `require_fine_freq_ids` names the frequencies that must carry an evaluated fine decision. Both the correlation and the valid-sample counts must consume its output. On the Pathfinder, `pathfinder.j2` gives the merged mask to every correlator and to `RfiMaskSum`, and `N2Accumulate` records the share of each visibility frame with the mask on as `frac_dtv_mask_enabled`. The decision covers only the DTV test, and input health, packet completeness, and physical calibration need evidence of their own.

Applied release requires a validated way to mark or exclude every invalid detector decision. On the Pathfinder, `DtvRfiMask` masks a frame with `d_rho = 0`. That path must be shown on recorded data. Sampling and logs cannot show that coverage. An unresolved invalid-support path blocks applied release even when sampled replay passes, although shadow commissioning can still measure the gap.

Use `pilotproxy replay-fine-capture --plan capture_plan.json --output-dir new_replay` and `pilotproxy validate-fine-capture-replay --replay-dir new_replay` for the capture-specific fine path. The [capture replay guide](CAPTURE_FINE_REPLAY.md) supplies the pinned native format, contracts, failure interpretation, and a reproducible synthetic example. The replay preserves invalid decisions. It checks the masks and every `dtv_stat` row exactly. It cannot yet read a capture recorded by a current Kotekan build (see the guide). Kotekan's `tests/verify_pilotproxy_pipeline.py` checks the fine masks and exact coarse powers of the stage on a small synthetic fixture. Actual telescope replay with a verified receiver state is still a release requirement, since the synthetic examples test only the plumbing of the commands.

Apply masking only after the shadow acceptance is signed and the site-approved configuration shows that both the correlation and the valid-sample counts consume the same `DtvRfiMask` output. On the Pathfinder, this is `/dtv_mask_enabled`, and its `frac_dtv_mask_enabled` in the visibility files shows when it was on. Validate the block alignment and the resulting masked and unmasked 10-second visibility and count products. Save this acceptance apart from the word table. The acceptance leaves the word of each channel unchanged.

## 5. Stop, rebind, or roll back

Stop acceptance on an unexpected binding or path, a replay mismatch, frame misalignment, inadequate processing headroom, unexplained loss, an invalid-decision problem, or a failed operating bound. Also stop using the old words after a change of an input of the word table, of the receiver or the input population, or after reference contamination. Keep the evidence. A word adjusted on the results of a run can never count as a pass.

Use the approved procedure of the site to restore the previous binary, configuration, and bundle, with DTV application disabled. A bundle change requires a restart and a new recorded run, since a live bundle swap is not supported. Kotekan's `README.md` documents `sudo systemctl stop kotekan` and `sudo systemctl start kotekan` for an installed `kotekan` service, but the actual telescope service unit and the authorized restart window must be recorded before release. These entries must come from the site and never from the development checkout.

A new word table creates a new versioned bundle and repeats the detect-only run and the replay. The release package must name the responsible operator, maintainer, escalation contact, exact service and configuration paths, stop, restore, and start commands, and the rollback bundle. Until those site-specific entries are populated, the release is not ready for deployment.

## Minimal telescope data request

Provide synchronized native voltage samples and detector outputs for CH14 to CH36 and CH37, with contiguous blocks preserved and any sampling or decimation recorded. The request covers:

- the raw packing convention and the dimensions `[time, frequency, polarization, dish]`
- `coarse_freq`, `fpga_seq_num`, the sample interval, and the UTC mapping
- frame and ring offsets
- input identities and their live, missing, flagged, or RFI-antenna status
- packet-loss counts and the gain and quantization configuration
- binary, configuration, and bundle hashes, and the binding logs
- masks, `dtv_stat`, and GPU timing

On-signal epochs are needed for detection checks. For applied acceptance, also keep the matching 10-second visibilities, valid-sample counts and weights, and flags. This handoff needs no data downstream of that product.

## Release sidecar

Ship a small human-readable manifest next to the bundle. It contains:

- the release ID, date, and owners
- the source, binary, vendor, and bundle hashes
- the receiver profile and input population
- the rendered configuration and startup bindings
- the word table, its inputs, and its SHA-256
- the per-channel words, the channels bound, the reviewer, and limitations
- the test, replay, soak, and 10-second acceptance evidence
- the logging and data locations
- the verified site restart and rollback procedure

Run results are kept in fields of their own, apart from the word table. Store an example of a successful run and an example of a failed or invalid-frame run, so that the next operator knows what each looks like.

The implementation is in `src/pilotproxy/runtime_bundle.py`, `src/pilotproxy/fine_decision.py`, `src/pilotproxy/fixed_word.py` and `src/pilotproxy/fixed_word_bundle.py` of this repository, and in `lib/cuda/cudaPilotProxyDetector.cpp`, `lib/stages/DtvRfiMask.cpp`, `config/chord/dtv.j2`, `config/chord/recv.j2`, `config/chime/dtv.j2` and `tests/test_pilotproxy_integration.py` of Kotekan. Record the reviewed revisions and the evidence paths in the release manifest, since a path alone does not pin a version.
