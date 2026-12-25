# PilotProxy

PilotProxy detects the narrow pilot of ATSC 1.0 digital television (DTV), whose
excess power traces the broadband DTV shelf. It provides the fixed-point GPU
detector, the fixed words that set each channel's threshold from the instrument
and the forecast, and the runtime-bundle compiler used by the DTV papers.

The [first-run walkthrough](docs/FIRST_RUN.md) describes how to install the
code and run its tests without telescope access. It is
followed by the [pipeline guide](docs/START_HERE.md). The equations, their code
locations, and their verification tests are listed in
[the paper/code map](docs/PAPER_CODE_MAP.md), and the
[terminology reference](docs/TERMINOLOGY.md) defines the measured power ratios,
the rank-based detection score, and the conditional forecast quantities.

## Workflows

| Goal | Entry point |
|---|---|
| Get a first result in a clean environment | [First-run walkthrough](docs/FIRST_RUN.md) |
| Understand or reproduce the paper calculations | [Pipeline guide](docs/START_HERE.md), [paper/code map](docs/PAPER_CODE_MAP.md) |
| Install, build CUDA, or run a synthetic bench | [Installation and usage](docs/USAGE.md) |
| Set the words and run the detector on a telescope | [Fixed words](docs/FIXED_WORD.md), [running the detector](docs/RUNNING_THE_DETECTOR.md), [user guide](docs/pdf/PilotProxy_UG001_User_Guide.pdf) |
| Commission the kotekan integration | [Operator handoff](docs/OPERATOR_HANDOFF.md) |
| Relay a pilot's decision to its sister bins | [DTV mask relay](#dtv-mask-relay), [relay design](docs/RELAY_DESIGN.md), [integration guide](docs/RELAY_INTEGRATION_GUIDE.md) |
| Check a relay or mask run | [Run analysis](#run-analysis) |
| Read the detector's design and its decisions | [Design document](docs/pdf/PilotProxy_DD001_Design_Document.pdf), [design decisions](docs/DESIGN_DECISIONS.md) |
| Find an analysis or development utility | [Tools catalog](tools/README.md) |

Access to the CHIME archive requires collaboration credentials. This source
tree is [WVURAIL/pilotproxy](https://github.com/WVURAIL/pilotproxy), and its
access and data boundaries are recorded in [CHIME_DERIVED.md](CHIME_DERIVED.md).
[PROVENANCE.md](PROVENANCE.md) records the snapshot this repository starts from.

## Installation and checks

Use a virtual environment with Python 3.12 or newer, then run from the checkout:

```sh
python -m pip install -e ".[test]"
pilotproxy --help
make test-python
```

The package was named `pilot-proxy` (import `pilot_proxy`). Until the 1.0
release, `import pilot_proxy` and the `pilot-proxy` command still work, with a
deprecation warning on the import ([CHANGELOG](CHANGELOG.md)).

The Python tests do not require archive access. GPU checks run when their
prerequisites are present. A CUDA host can build and run the detector with:

```sh
make build-kernel DETECTOR_WINDOW_SAMPLES=128
make test-gpu DETECTOR_WINDOW_SAMPLES=128
```

The detector window is 128 samples for CHIME and 64 for CHORD. Each stream
contains 128 windows per detector block. Receiver geometry, packing, and sample
order are specified by a receiver profile. The library name carries none of them.

```python
from pilotproxy.kernel import PilotProxyKernel

kernel = PilotProxyKernel()
print(kernel.specs.as_descriptive_dict())
print(kernel.version.as_string())
```

`PilotProxyKernel` binds the `PilotProxy_*` C API of detector core 6 in
`libpilotproxy.so`. The library and its callers must be rebuilt together. The names
of earlier cores are mapped in
[the terminology reference](docs/TERMINOLOGY.md#native-names-before-core-4).

## Repository layout

| Location | Purpose |
|---|---|
| `cuda/` | Fixed-point detector, C ABI, CPU reference, native tests |
| `src/pilotproxy/` | Supported package, CLI, run-file readers, fixed words and the coupling estimators (`coupling.py`) |
| `src/pilotproxy/relay/`, `src/pilotproxy/analysis/` | Reference of the DTV mask relay, and the analysis of relay and mask runs |
| `configs/`, `weights/` | Receiver profiles, layouts and shipped packed weights |
| `projects/chime_atsc/` | Frequency plan, detector settings, and the fixed words with their inputs |
| `tests/` | Numerical contracts, product integrity, and runtime interface tests |
| `scripts/` | CI and release checks |
| `tools/` | Explicit analysis, validation and maintenance commands |
| `docs/` | Contracts and operating guides |
| `docs/evidence/` | Frozen receipts and provenance records |

The detector package imports no development tool, and the frozen records are
kept apart from the guides. Generated data, figures and shared libraries are
written to output and build directories. `make docs` builds the user guide and
design document into `docs/out`; the committed copies are in `docs/pdf`.

## DTV mask relay

`pilotproxy.relay` is the reference of the relay that carries one keep bit per
frame from the pipeline holding a DTV pilot to every pipeline holding bins of
the same channel, by UDP multicast or a unicast fan-out list. The
`DtvRelaySender` and `DtvRelayReceiver` stages of kotekan#1995, which is not
merged yet, implement it. `messages` holds
the 32-byte packet, the pilot's decision and the channel roles from the bundle,
`receiver` the queue and its release rules, and `node` a simulated pipeline. It
needs only the standard library.

```sh
python -m pilotproxy.relay.preflight pilot_profiles.json frequency_lists.json   # before a run
python -m pilotproxy.relay.rehearsal --list                                      # multi-process rehearsal
python tools/relay_latency/latency.py OUT_DIR                                     # one-way packet latency
```

`preflight` exits 1 when a check fails and 2 when the inputs cannot be read.
`rehearsal` exits 1 when a run is incomplete, and then writes
`summary.incomplete.json` in place of `summary.json`. The multicast tests skip
without loopback multicast. No packet is authenticated: the relay assumes a
closed X-engine network. The [design](docs/RELAY_DESIGN.md) gives the build plan
and parameters, and the [integration guide](docs/RELAY_INTEGRATION_GUIDE.md) the
contract.

## Run analysis

`pilotproxy.analysis` checks a relay or mask run from its records: `gate_check`
(the N2 tick counts against the gate), `shadow` (the receivers' records against
the pilots' decisions), `replay_reference` (the run replayed through the
reference receiver) and `mask_onoff` (mask on against mask off). `records`
documents and reads the inputs: dtv_stat files (through `pilotproxy.run_files`)
or `.npz`, N2 files (hdf5N2Write, and CHIME's archive and raw vis files), the
receiver records of `DtvRelayReceiver`, the mask schedule and metrics. The
tools need the `analysis` extra.

```sh
python -m pilotproxy.analysis.gate_check --help
```

A tool exits 0 only when every check was made and passed, 1 when a check fails,
and 2 when a check had nothing to compare (`NOT RUN`); `shadow` and
`replay_reference --n2` also report an incomplete comparison as `NOT RUN`. A
check the file format cannot give (CHIME's files keep no DTV counts) is
reported `SKIP` and does not change the status.

## Scientific and compatibility boundaries

The decision reads the exact fixed-point fine spectrum. The kernel forms no
frame powers or coarse ratio. The CHIME archive scans of record were made with an earlier
release; the tag `pre-purge-2026-11-23` holds the survey, scan and combine code.

Each CHIME channel's word is fixed by the residual power the forecast tolerates,
the coupling rule and the detector geometry (docs/FIXED_WORD.md). It is not
calibrated on captures or on a run. The Pathfinder's words come from the
channel-37 control in a detect-only run (docs/RUNNING_THE_DETECTOR.md). The RFIsher schema-v3 response table gives the
power scale that turns a shelf into additive covariance units.

## Maintainer checks

```sh
make lint
make test-python
make docs-specs-check
```

On a CUDA host, `make test-gpu` is also run. [Test coverage](docs/TEST_COVERAGE.md)
describes the wider release checks. Frozen inputs and records stay unchanged when
the source changes, and new runs record their own source and build identities.
Dated evidence is never regenerated to make a refactor pass.

## Citation

Use [CITATION.cff](CITATION.cff), the version from `pilotproxy --version`, and
the actual source and build identities of a run. See [CHANGELOG.md](CHANGELOG.md)
for interface changes.

### Figure colors

Plots and diagrams use the WVU colors from the
[Beamer theme](https://github.com/WVURAIL/wvu-beamer-theme), with a standalone
copy in `src/pilotproxy/wvu_palette.py`. The copy is updated with the template's
`tools/export_plot_palette.py`. Blue marks measurements, and old gold marks model
curves and small labels. Further series use the WVU accent colors with distinct
markers or line styles where needed. Grayscale masks keep their binary meaning.
Journal requirements take precedence over this palette, which changes no
numerical calculation or frozen record.
