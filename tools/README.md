# Tools

Run a command with --help first. generate_fxfft_goldens.py, fxfft_report.py, relay_latency/latency.py and
pathfinder_mask_schedule.sh have no --help and start at once. The header of each of these files says what it
does. Store new outputs separately from existing data.

### Pathfinder N2 extracts

With the `n2` extra installed, run either command on one completed Pathfinder
`hdf5N2Write` file. Choose a new output path (on Unix, use a filesystem supporting hard links).
An existing output or a missing required count field stops the command.

```sh
python tools/extract_pathfinder_n2.py counts vis_001.h5 derived/counts_001.h5
python tools/extract_pathfinder_n2.py autos vis_001.h5 derived/autos_001.npz
```

The count file keeps the frequency map, clock, flags for frame inclusion,
tick counts and available mask fractions for `analysis.records.load_n2` with
`power=False`. The NPZ keeps real autocorrelations by bin, input and time,
input flags, frequency and input IDs, timing and counts. It selects the
bins present from two below to thirty above each Run 3 pilot (2531, 2715,
2869, 3115). Supply one or more `--pilot ID` arguments to replace this list.
These are reduced products. Preserve the original for other analyses.

### Offline Pathfinder v3 diagnostics

Use `pilotproxy.analysis.pathfinder` on arrays from a completed acquisition.
For example, given the acquisition directory, channel, applied Q16 word and
observatory coordinates, get the masked share for each dated UTC hour and
for solar day and night.

```python
from pilotproxy.analysis.pathfinder import mask_rates
from pilotproxy.run_files import pathfinder_pairs

rows, times = pathfinder_pairs(directory, [channel])[channel]
report = mask_rates(rows, times, word_q16, latitude_deg=latitude,
                    longitude_deg_east=longitude)
```

The hourly keys count hours since the Unix epoch. This follows the
`DtvRfiMask` convention that untested blocks are kept. Missing and untimed
blocks have separate counts. For calibration data, match a `dtv_stat`
window to its `dtv_fine_powers` window by acquisition, channel and
`fpga_seq_num`. Pass the two arrays from `run_files.read_rows` to
`compare_stat_window(stat, fine_powers)` in the same analysis module.
It checks each comparable block against the exact CPU reference. Inspect
coverage and missing counts alongside differences. No comparisons means
the window is inconclusive.

### Other tools

- build_fixed_word_inputs.py: the inputs of `pilotproxy fixed-words` (coupling, second test, power limits,
  pilot passband factor, null level and the rest) from the records of the dissertation.
- Detector validation: prepare_fine_validation_waveforms.py,
  run_fine_validation_campaign.py, reduce_fine_validation.py.
- Estimator checks: validate_fine_detector.py, generate_settled_atsc.py.
- Pathfinder runs: pathfinder_dtv_switch.py (mask and recording switches over REST),
  check_pathfinder_dtv_run.py (per-channel windows, gaps, missing blocks and masked percent, by hour too, from the recv files),
  combine_pathfinder_dtv_run.py (an acquisition's per-window recv files as one file per half and product, mask and stat by default),
  compare_pathfinder_dtv_mask.py (visibilities with the mask on against off, in a run that switches it),
  pathfinder_preflight.py (read-only check of the nodes before a run: the detector runs, and mask and stat are sent and written; with --gate, --bundle, --relay and --relay-hash also the DTV gate, the runtime bundle and the relay stages),
  pathfinder_mask_schedule.sh (the mask switched in blocks through choco, each switch read back from the nodes;
  every post that could have reached a node goes to the schedule CSV as confirmed or unconfirmed, and no
  opposite state is posted to undo a switch),
  pathfinder_input_counts.py (good inputs the detector summed, from the visibility files' bad feed mask).
  pathfinder_baseband_replay.py (each whole detector block of a triggered baseband dump through the stage's
  packing and the CPU reference, compared bit for bit with the dtv_stat Kotekan recorded).
  With a fine_decision_v3 bundle (--bundle-dir), check_pathfinder_dtv_run.py and compare_pathfinder_dtv_mask.py
  decide the v3 channels from their dtv_stat rows at the word N2 applies. check_pathfinder_dtv_run.py exits 2
  (FAIL: nothing was compared) when no channel has a window, and 1 (FAIL:) when a channel has no window or no
  present block.
- Detect-only runs: sweep_dtv_words.py (each frame's keep word ceil(2^16 n / d), and the kept fraction at every
  word per channel and UTC hour, from Pathfinder recv files or CHIME raw files),
  report_chime_fixed_words.py (CHIME: kept fraction, cost and even-odd pairs of each bound word per night, and the
  control's flagged fraction at each word beside its model noise flag rate, from dtv_stat files or from
  chime_baseband_detect.py reports). The CHIME raw files are read by
  pilotproxy.chime.raw_files, and baseband captures cut into detector frames by pilotproxy.chime.baseband.
  chime_baseband_detect.py (CHIME: each whole detector block of a baseband capture, raw or archived, through
  the stage's packing and the CPU reference, decided at the bundle's fixed words; offline, nothing to compare).
- Detector validation, further: prepare_fine_validation_cache.py (phase-preserving fixtures through the reference
  PFB), supplement_fine_campaign_plan.py (a sealed campaign plan for a supplementary channel),
  report_fine_null_validation.py (independent H0 outcomes), report_fine_sensitivity.py (frozen H1 cohorts),
  audit_fine_native_coordinates.py (inverted native coordinates against a frozen plan),
  framing_audit.py (baseband framing of the weight ROM).
- DTV mask relay: relay_latency/ (one-way latency of the relay packet on one host, in C and in Python;
  `python tools/relay_latency/latency.py OUT_DIR`). The relay and the run analysis are `pilotproxy.relay` and
  `pilotproxy.analysis` (README.md).
- Fixed-point FFT: emit_fxfft_tables.py (twiddles as C literals), generate_fxfft_goldens.py (golden vectors),
  fxfft_report.py (quantization error against float64).
- Repository and examples: generate_doc_specs.py (TeX macros for the formal documents),
  make_capture_replay_example.py (synthetic fixtures for rehearsals).
