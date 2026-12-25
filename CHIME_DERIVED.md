# CHIME-derived material

This repository is public. Results derived from CHIME data (the CHIME/FRB baseband archive, the
2026 matched baseband capture, and the products and releases built from them) need CHIME
collaboration clearance under its publication policy before their release. This page lists the
records that are kept out of the repository until then, and the CHIME-derived values that are
still in it.

All but two are aggregates. The keep words of channel 37 are one number per frame, sorted and
without times, and the CHIME receiver profile names one archive event. None holds voltages,
visibilities, gain values or a listing of archive events. Material that is not CHIME data (the
designed weight banks, RFIsher's forecast tolerance table) is not listed, except the record
folders, so that each one is accounted for.

## Kept out of this repository

These records were taken out of the tree on 2026-12-24. No code or test reads them. The WVU RAIL
group keeps them in its OneDrive library, in `RFIM/Datasets/pilotproxy-chime-records-2026-12-24`,
under the same paths.

The releases 1.0.0 and 1.1.0, which held most of these records, are withdrawn with their tags. The
history and the other tags are unchanged. They still hold these records and other CHIME-derived
material that was taken out earlier, and none of it has been cleared. The README of the library
folder lists it.

| Path | What it holds |
|---|---|
| `docs/evidence/youden_j_2026-09-07/` | Coarse-versus-fine ROC and Youden J on the released per-pilot products |
| `data/provenance/combine_subset_20260714/` | Stack-subset decision record: the count of archive events per freq_id presence signature and the selected 16-channel block |
| `data/provenance/dissertation_summary_v1.json` | Curated per-channel and per-epoch values of the archive trawl, 12 August 2026 |
| `data/provenance/dissertation_summary_v2.json` | The same, 18 August 2026 |
| `data/provenance/dissertation_summary_v3.json` | The same, 19 August 2026 |
| `tests/data/threshold_decisions_2026-10-12.json` | Threshold decisions per channel, a record of the archive-selected words, which the fixed words replaced |
| `tests/data/v3_control_ch37_keep_words.npz` | The v3 keep word of each frame of the archive control, channel 37, sorted, in a night and a day list without times. A record of the removed default (control-quantile) word |

New CHIME-derived records go to the library too, not into this repository, until CHIME has
cleared them. The same holds for a new CHIME-derived number in a document, the code or a test,
unless the code needs it. Then name it below. `tests/core/test_chime_derived.py` fails if one of
these records comes back or if this page does not name an entry of a record folder. It does not find
numbers. When CHIME clears something, note the date and what it covers here.

## Still in this repository

These values need the same clearance, and CHIME has not given it yet. They are here because the
code, its tests or its documents use them.

### Fixed words and their inputs

These files hold values for each channel. The word tables cannot be recomputed without the first
four, and the last two are the tables themselves:

| File | What it holds |
|---|---|
| `projects/chime_atsc/fixed_word/coupling.json` | The phase test of each channel on baseband captures: the temporal factor, its floor and the number of captures |
| `projects/chime_atsc/fixed_word/second_test.json` | Which second test each channel takes, noise or remainder. That follows from the phase test |
| `projects/chime_atsc/fixed_word/pilot_passband.json` | The pilot passband factor of each channel, which uses the frequency of the pilot line in the archive spectra and the noise gain of the recorded channel-37 spectrum |
| `projects/chime_atsc/fixed_word/budget.json` | The archive result of each word: the kept fraction and the observing cost |
| `projects/chime_atsc/fixed_word/words.json` | The words, with the coupling that follows from the phase test, the passband factor and the cost of `budget.json` |
| `projects/chime_atsc/fixed_word/words_worst_case.json` | The words at the worst-case coupling, with the passband factor and the choice of second test |

The other files of `projects/chime_atsc/fixed_word/` come from the forecast, the weights and the
channelizer model. `src/pilotproxy/fixed_word.py` holds one more input, the measured noise width
behind `WIDTH_FACTOR`. The bundle `tests/data/chime_fixed_word_5a180a8b/` carries earlier words.
`tests/core/test_fixed_word.py` pins words, takes passband factors as sample inputs and quotes one
observing cost in a comment. Other tests use words as sample numbers.

### Documents

- `docs/FIXED_WORD.md`: the phase test and the other inputs above, the words, and the outcome of
  their archive check.
- `docs/DESIGN_DECISIONS.md`: the coarse operating points on the archive, and the outcome of the
  archive check of the fixed words.
- `docs/PilotProxy_DD001_Design_Document.tex` and its PDF: the coarse operating points, the 0.29%
  bulk tail, the pilot offset of channel 32 on the reserved captures, the measured noise widening,
  and the outcome of the frame check on one archive event and of the parity census over the 23
  channels.
- `docs/PilotProxy_UG001_User_Guide.tex` and its PDF: the measured noise widening.
- `docs/TERMINOLOGY.md`: the range of the detection probability at the words.
- `docs/OPERATOR_HANDOFF.md` and `docs/RUNNING_THE_DETECTOR.md`: the channels within the observing
  budget and the control's word. `docs/OPERATOR_HANDOFF.md` also gives one observing cost.
- `CHANGELOG.md`: words, channels within the budget, the control's percentiles and other archive
  results in the notes.
- `docs/RELAY_INTEGRATION_GUIDE.md`: the live hosts of the present CHIME correlator in September
  2026. This is operating information, not a result.

### Code, configuration and tests

- `tests/core/test_predicted_designation.py`: the measured pilot positions of six channels.
  `src/pilotproxy/detector_geometry.py` says how close they lie to the prediction.
- `tools/generate_fxfft_goldens.py`, `tools/fxfft_report.py` and `tests/data/fxfft256_golden_v1.npz`:
  three measured pilot offsets, used as tones in synthetic data.
- `tools/report_chime_fixed_words.py` and `tools/sweep_dtv_words.py`: lists of channels within the
  observing budget (five of the six in `tools/sweep_dtv_words.py`).
- `configs/receiver_profiles/chime_dtv_fengine.json` and
  `weights/chime_dtv_weights_k128.bin.manifest.json`: the spread of the measured pilots, and the one
  archive event that the frame check used. `weights/README.md` gives the outcome of that
  check and of the parity census.
- `tests/characterization/test_transmitter_off.py` and `tests/config/test_profile_literals.py`:
  dates on which transmitters went on or off. These tests skip here, because the era lists are
  stand-ins.

## Not CHIME data

These records hold no CHIME-derived values. Every entry of `docs/evidence/`, `data/` and
`tests/data/` is named on this page, and a test checks it.

| Path | What it holds |
|---|---|
| `docs/evidence/core_timing_ab_laptop_2026-12-09/`, `docs/evidence/v3_timing_laptop_2026-11-21/` | Run times on a laptop |
| `docs/evidence/pathfinder_baseband_gpu_2026-12-09/`, `tests/data/pathfinder_dump_slot_metadata.bin`, `tests/data/chime_dtv_hdf5/` | Checks and files that Kotekan wrote from generated voltages |
| `data/census/` | Television stations from public station and licence records, with field strengths from a RabbitEars study for 42 of them |
| `data/provenance/parity_gpu_20260715seed/`, `data/provenance/t2_convention_20260718/` | The detector and the signal generator on simulated signals |
| `tests/data/pathfinder_p1_sweep_bundle/` | A bundle with words set on the CHORD Pathfinder |
| `tests/data/removed_paths.txt` | Names of files that were removed or renamed |

## Era lists

The era lists give the months in which the transmitter of each channel was on or off, read from the
CHIME archive. They are kept out for the same reason, in the same library folder, under
earlier/projects/chime_atsc/eras. The two files the project profile reads,
`projects/chime_atsc/eras/author_eras_2026-09-23.json` and
`projects/chime_atsc/eras/transmitter_off.json`, are empty stand-ins. Tests of era values skip with
the message "withheld from the code-only cut", which means this repository without the records and
the lists. The detector, bundle export and the fixed words do not use the lists. The archive scans
that read them were made with an earlier release (tag `pre-purge-2026-11-23`). To repeat one, copy
the real lists over the stand-ins.
