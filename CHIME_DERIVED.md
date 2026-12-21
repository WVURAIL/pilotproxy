# CHIME-derived material

Some files in this repository hold results derived from CHIME data: the CHIME/FRB
baseband archive, the 2026 matched baseband capture, and the products and releases
built from them. They are aggregates only. No file here holds voltages, visibilities,
gain values or a listing of archive events. They are kept because the dissertation and
its papers reproduce from them.

Their public release needs CHIME collaboration clearance under its publication policy.
Until that clearance is given, a public copy of this repository must be the code-only
cut described at the end of this page. Material that is not CHIME data (the designed weight
banks, RFIsher's forecast tolerance table) is not listed, except evidence folders, which are
listed under Not CHIME data so that each one is accounted for.

## Data files

| Path | What it holds |
|---|---|
| `docs/evidence/youden_j_2026-09-07/` (2 files) | Coarse-versus-fine ROC and Youden J on the released per-pilot products: channel 35 off-era frames as the null, channels 34 to 36 from 2025 as the signal |
| `data/provenance/combine_subset_20260714/` (3 files) | Stack-subset decision record: the count of archive events per freq_id presence signature (190 signatures with counts, no event numbers) and the selected 16-channel block |
| `data/provenance/dissertation_summary_v1.json`, `_v2.json`, `_v3.json` | Curated per-channel and per-epoch values of the archive trawl (mask fractions, retained frames, status) |
| `tests/data/threshold_decisions_2026-10-12.json` | Threshold decisions per channel: deployed word or reason not deployed, shelf, exclusions and historical conversion inputs; a record of the archive-selected words, which the fixed words replaced. No test reads it |
| `tests/data/v3_control_ch37_keep_words.npz` | The v3 keep words of the archive control, channel 37, sorted and split into night and day frames, with no frame times; a record of the removed default (control-quantile) word. No test reads it |

## Inline quotes

These files are code or documentation, but they quote CHIME-derived numbers inline.
They stay in both cuts. Review them before any public release:

- The archived inventory records: archive accounting (units, events,
  exclusions, frame counts).
- `docs/DESIGN_DECISIONS.md`: archive measurements behind design choices (for example
  the coarse operating points and the 0.29% bulk tail), and the outcome of the archive
  check of the fixed words.
- `docs/PilotProxy_DD001_Design_Document.tex` and its PDF: the coarse operating points and
  receiver operating characteristic measured on the archive.
- `docs/FIXED_WORD.md`: the words, which use the measured coupling and passband factor, and the
  outcome of the archive check of the fixed words.
- `CHANGELOG.md`: archive results quoted in release notes (for example the control's
  99th percentiles 1.716 all-frame and 1.133 at night).
- Test goldens written inline: verified off dates
  (test_transmitter_off.py) and era literals (tests/config/test_profile_literals.py).
  Tests that need the withheld files skip in the code-only cut, but their source
  still holds these values.

## Fixed-word inputs

`projects/chime_atsc/fixed_word/` holds the inputs and the tables of the fixed words. These files carry
CHIME-derived aggregates, one value per channel:

| Path | What it holds |
|---|---|
| `coupling.json` | The phase test of each channel on baseband captures: the temporal factor, its floor and the number of captures |
| `pilot_passband.json` | The pilot passband factor of each channel, which uses the frequency of the pilot line in the archive spectra and the noise gain of the recorded channel-37 spectrum |
| `budget.json` | The archive result of each word: the kept fraction and the observing cost |
| `words.json`, `words_worst_case.json` | The word tables, which carry the coupling that follows from the phase test, the passband factor and, in `words.json`, the cost of `budget.json` |

They stay in both cuts, because the fixed words cannot be recomputed without them. The code-only cut therefore
still holds CHIME-derived values. Review these files before any public release. The fixtures and bundles
under `tests/data` that carry the words are in the same position.

## Not CHIME data

These evidence folders hold no CHIME-derived values and stay in the code-only cut. Every
entry of `docs/evidence/` is listed either here or under Code-only cut, and a test checks it.

```
docs/evidence/core_timing_ab_laptop_2026-12-09/
docs/evidence/pathfinder_baseband_gpu_2026-12-09/
docs/evidence/v3_timing_laptop_2026-11-21/
```

## Era lists

The era lists are held by the WVU RAIL group and are not in this tree. The two files the
project profile reads, `projects/chime_atsc/eras/author_eras_2026-09-23.json` and
`transmitter_off.json`, are empty stand-ins, so tests of era values skip. The detector,
bundle export and the fixed words do not use them. The archive scans that read them were made
with an earlier release (tag `pre-purge-2026-11-23`); to repeat one, copy the real lists over
the stand-ins.

## Code-only cut

`python tools/make_code_only_cut.py OUTPUT_DIR` (or `make code-only-cut OUT=OUTPUT_DIR`)
copies the tree without the paths below. The project profile needs an era list, so the
cut keeps the empty stand-ins for `author_eras_2026-09-23.json` and `transmitter_off.json`
(no dated channel, no off interval). Tests that read a withheld file skip with the reason
"withheld from the code-only cut".

```
docs/evidence/youden_j_2026-09-07/
data/provenance/combine_subset_20260714/
data/provenance/dissertation_summary_v1.json
data/provenance/dissertation_summary_v2.json
data/provenance/dissertation_summary_v3.json
tests/data/threshold_decisions_2026-10-12.json
tests/data/v3_control_ch37_keep_words.npz
```
