# Test coverage

A release requires the CPU release checks and the GPU checks:

```sh
make release-check PYTHON=python3
make test-gpu PYTHON=python3 NVCC=/path/to/nvcc DETECTOR_WINDOW_SAMPLES=128
```

The GPU gate fails when a GPU test skips because of a missing device, library,
dependency, or compiler. By default, the library is built for K=128, and the
matrix also builds K=64 in temporary directories. These builds do not replace a
pinned campaign library, and no library is installed in the user cache.

GNU Radio uses its own Python environment on some hosts:

```sh
PILOT_PROXY_GNURADIO_PYTHON=/usr/bin/python3 \
  python3 -m pytest tests/testbench/test_generate_atsc_signal.py -q
```

In the transmitter test, the emitted pilot frequency is measured and checked
against the requested RF offset, independently of the generated metadata. When a
GNU Radio
interpreter is configured explicitly, an import or execution error in it fails
the tests.

## Component map

Paths below are relative to `tests/`. Related tests in each directory also
exercise CLI routing, invalid inputs, and schema compatibility.

| Component | Principal testbenches | Acceptance checks |
| --- | --- | --- |
| CUDA C ABI and CPU reference | `../cuda/tests/`, `core/test_kernel_wrapper.py` | Public C header, exact powers and projections, batches, threshold equality, overflow reporting, error propagation |
| CUDA implementations and Python binding | `kernel/test_kernel_matrix_gpu.py` | K=64/128; scalar and DP4A; shared/global/constant weights; 32/64/128 threads; restricted grids; independent integer row products and powers; fixed FFT; masks; reused buffers and live handles |
| Fixed-point fine FFT | `core/test_fxfft*.py`, `kernel/test_fxfft256_gpu.py`, `kernel/test_fine_powers_gpu.py` | Frozen tables, C/Python/device parity, rounding, bounds, batch and non-block-multiple stream counts |
| Fused fine accumulation | `kernel/test_fused_fine_gpu.py` and the matched-filter row projection test beside it | Fused fine powers bit-equal to the composed path and the fxfft reference chain, single block and batch, the production form without the tap, an impulse frame exact without a reference, row projections equal to the NumPy reference |
| Fine decision v3 statistic and keep (`fine_stat_v3`, `fine_keep_v3`, `masks_from_stat`) | `core/test_fine_decision_even_median.py`, `core/test_run_stat.py`, `kernel/test_fine_stat_gpu.py`, `../cuda/tests/test_pilotproxy_reference.cpp` | Even-bin median reference and all-bin peak against an oracle, outliers in fewer than half the even bins, no decision at `d_rho = 0`, keep-word change points, agreement with v2 over the even bins, recorded rows decided exactly at the keep boundary, unevaluated and missing rows, the device statistic equal to the reference with the same decision at every keep boundary, the C keep `pilotproxy_v3_keep` against 128-bit products |
| Wide device arithmetic | `kernel/test_kernel_matrix_gpu.py` | 10000 seeded boundary/random cases per build against Python arbitrary-precision 128/192-bit products |
| Weights, receiver profiles, and runtime bundles | `core/test_detector_weights.py`, `core/test_runtime_bundle.py`, `core/test_profile_contract_strict.py`, `core/test_chord_profiles.py` | Checksums, exact integer fields, offsets, channel bindings, calibration provenance, coordinate systems, CHIME/CHORD/Pathfinder geometry |
| Fixed words and their binding (`fixed_word.py`, `fixed-words`, `bind-fixed-words`) | `core/test_fixed_word.py`, `core/test_fixed_word_bundle.py` | The shelf limit of channel 32, the coupling raising the tolerated shelf by its root, the fine-bin excess against the detection benchmark, the worst scalloping, the noise and remainder shelves in closed form, a word inside the noise at full coupling, refused inputs, a bound bundle that validates with the record Kotekan reads, refused tables, channels and arguments, the validator's fixed-word record, and a refusal of `fixed-words` or `bind-fixed-words` through the CLI as a `FAIL:` line |
| Pathfinder words and their binding (`pathfinder_words.py`, `sun.py`, `pathfinder-words`, `bind-pathfinder-words`) | `core/test_pathfinder_words.py` | The night mask at DRAO, the numpy-linear 0.99 quantile over tested night frames, the mu0 scaling rounded up (the P1 words from q = 94866), a small record end to end, the digest name, `mask_qualification` only with a reviewer, and the report: the `check.json` of `check_pathfinder_dtv_run.py --words` accepted; one without the words digest, of other words, or without blocks for a pilot refused. |
| Run files and their readers (`run_files.py`) | `core/test_run_files.py`, `core/test_run_stat.py` | Combined windows and several-frame files read as their sources, F-engine restarts, idle halves, open and partly written files, recording order, the v3 words `DtvRfiMask` applies; `check_pathfinder_dtv_run.py` exit 2 when it compared nothing and 1 for a channel with no window or no present block; `compare_pathfinder_dtv_mask.py` against a synthetic switched run: PASS only when every check ran and passed, exit 1 for a failed or unrun check, 2 when no check ran |
| CHIME dtv_mask and dtv_stat files (`chime/raw_files.py`) | `chime/test_chime_raw_files.py` | Synthetic raw files and four HDF5 files written by Kotekan (`data/chime_dtv_hdf5`), read to their recorded pairs |
| Word sweeps and the CHIME fixed-word report (`word_sweep.py`, `tools/sweep_dtv_words.py`, `tools/report_chime_fixed_words.py`) | `core/test_word_sweep.py`, `core/test_report_chime_fixed_words.py` | Keep words and kept fractions of recorded v3 pairs, the sweep tool, untested rows not counted as kept, exit 1 when a channel has no tested frame, even-odd pairs, the report of chime_baseband_detect.py output (also `chime/test_chime_baseband_detect.py`) |
| Pathfinder operations tools (`tools/pathfinder_dtv_switch.py`, `tools/pathfinder_preflight.py`, `tools/pathfinder_mask_schedule.sh`) | `core/test_pathfinder_dtv_switch.py`, `core/test_pathfinder_preflight.py`, `core/test_pathfinder_mask_schedule.py` | Against stand-in Kotekan nodes and choco on loopback addresses: a detect-only bundle refused before any POST, the preflight requiring dtv_stat where the detector writes it, every mask switch sent to the named nodes and read back, a repost keeping its time while it is at least 1 s ahead, a read-back that fails after the time passed recorded as unconfirmed and posted again with a new time (never the opposite state; the stand-in nodes move a past time to the next whole 5 s as Kotekan does, and each node's switch history agrees with the schedule's labels), a failing first mask off that never posts mask on, a switch that never arrives failing the run with its unconfirmed rows |
| Capture replay (`capture_reference.py`, `capture_replay.py`, `replay-fine-capture`) | `core/test_capture_reference.py`, `core/test_capture_replay.py`, `core/test_capture_replay_cli_workflow.py` | The replay against an independent scalar oracle at K = 64 and 128, altered inputs refused, CLI exit status for a valid replay, a mismatch and a refusal |
| Pathfinder baseband check (`pathfinder_baseband.py`, `tools/pathfinder_baseband_replay.py`) | `core/test_pathfinder_baseband.py`, `core/test_input_counts.py` | Dump slots as Kotekan writes them, a round trip from voltages through the dump to the CPU reference, blocks the dump cuts or misses, the bad feed mask of each block from the visibility files, and caught faults: the dump a sample or a block off, a wrong mask, real and imaginary swapped |
| Physical RF placement | `core/test_chord_tone_injection.py`, `core/test_atsc_channels.py`, `core/test_predicted_designation.py` | Independently synthesized pilot/reference tones across channels 14–36, Nyquist zone, edge and DC placement |
| Packing, stream layouts, and quantization | `core/test_frame_geometry_adapter.py`, `core/test_packing_contract.py`, `core/test_quantization_roundtrip.py`, `core/test_integration_contract.py` | Feed/channel/window order, overlapping batches, diagnostic layouts, per-stream scales, signed nibble limits, invalid numeric inputs |
| PFB and receiver channelizer | `core/test_reference_pfb.py`, `core/test_reference_pfb_gpu.py` | Response, channel ordering, time and phase conventions, CPU/GPU agreement |
| Fine reductions and units | `core/test_dtv_units.py`, `core/test_fine_reduction.py` | Fine-bin width and spreading loss, Parseval and energy of the fine reduction, the padded bin of a tone, the retired frame-power names |
| Fine-detector validation testbench (`testbench/`, `characterization/`, the `tools/` fine-validation set) | `testbench/test_fine_validation_*.py`, `testbench/test_*fine*.py`, `characterization/test_*.py` | Null thresholds and confidence limits against independent identities, campaign drivers and reducers that fail closed on bad inputs, hashing of outputs; the CUDA engine of `testbench/test_fine_validation_gpu.py` equal to NumPy (in the GPU gate) |
| ATSC generation | `testbench/test_generate_atsc_signal.py`, `testbench/test_audit_atsc_signal.py` | Waveform quality checks; real GNU Radio requires its interpreter |
| CHIME baseband detector (`chime/baseband.py`, `chime/baseband_detect.py`, `tools/chime_baseband_detect.py`) | `chime/test_chime_baseband_detect.py`, `chime/test_chime_baseband.py`, `kernel/test_offline_tool_vs_kernel_gpu.py` | In the GPU gate, the tool's `detect` and the device kernel (`PilotProxy_Compute_FineStatV3_U64` after the stage's packing) give the same `[n_peak, d_rho]` and decision, bit for bit, at the fixed words of channels 14, 29 and the channel 37 control on 2048-input blocks of noise, a pilot at several offsets and powers, a data shelf with and without the pilot, clipping and bad inputs. Raw files and archives as Kotekan and `baseband_archiver.py` write them at 512 x 2048, round trip with lost slots and zero-filled gaps, the pair and decision of each whole block against the CPU reference under the CHIME fixed-word bundle, bad inputs, block grid, unbound and short captures, a capture given twice, unreadable and misnamed files, another slot size. The header is read from a file built with literal offsets copied from Kotekan's `BasebandMetadataFormat`. Read against Kotekan's sources, and not tested against a real capture: the header, the slot shape and `valid_to`, the file names, the archive's attributes and zero fill, 0x88 for lost samples, the 3 x 16384 alignment, the keep rule, the bundle's bytes. Only self-consistent, the test and the code sharing the assumption: the archive writer of the tests (not `baseband_archiver.py`, and without its cut at the end), the nibble order, the pilot's side of the channel, and that the receiver runs the Kotekan master config |
| CHIME readers and adapters | `chime/test_chime_frame_adapter.py`, `chime/test_quantization_validation.py` | Native offset-binary bytes, partial frames, metadata, bounded reading, malformed files |
| Provenance, schemas, and atomic I/O | `core/test_provenance.py`, `core/test_atomic_io.py`, `core/test_json_utils.py` | exact types, provenance, interrupted writes and validation failures |
| CLI, environment, packaging, and GPU test gate | `test_cli*.py`, `core/test_secondary_python.py`, `core/test_gpu_test_gate.py`, `../.github/workflows/tests.yml` | Argument routing, interrupt-handler restoration, dependency failures, isolated installs/resources and refusal of skipped hardware gates |

The kernel matrix has 128 padded stream slots, with 16 or 32 active inputs and
the remaining slots filled with zeros. This layout matches the padded Pathfinder
buffer of 64 dishes in two polarizations. The tests do not assert which inputs
are active on the instrument.

## Limits and remaining work

A passing test suite confirms only the contracts it tests. Line coverage alone
cannot confirm physical sensitivity, whether a word suits its channel, or concurrency safety.
The hardware gate must also run
on the deployment GPU. Compute Sanitizer and a sustained shadow run of the full
pipeline remain as further hardware checks.

Tests that require external artifacts skip when their inputs are absent, and a
skipped test validates nothing about those artifacts. The archive survey, scan
and combine suites were removed with the archive pipeline (tag
`pre-purge-2026-11-23`).
