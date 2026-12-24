# Provenance

This repository, WVURAIL/pilotproxy, starts from one snapshot commit. Its first
(root) commit is the tree of the private development repository at commit
`76b5ecf4937bb89a340ac8dc31a2ebb71ff41c26`, and the next change on main ports that
repository's commit `d59baa24d7e8c3083569ce17e3de4fa612dba222` (coherence gain as the
lag sum at 33 frames, 40.00 for every band, and the tolerance table on
inter-cylinder baselines). From there, all work is in this repository.

The private development repository holds the full development history and is the
record of provenance. Its history is kept as a git bundle in the WVU RAIL lab
archive. Commits cited in this tree as `<path>@<commit>` (in
`tests/data/removed_paths.txt` and in the frozen records), and the provenance stamps
of products made before the snapshot, refer to that repository unless the commit is
in this one. Readers who need them, such as the dissertation committee, can be given
access on request.

`GIT_ALTERNATE_OBJECT_DIRECTORIES` can expose preserved object directories to the
source-hash and cited-path checks without importing private refs into this
repository.

Inventory compatibility uses explicit legacy rows and the retained v5 inventory
(`PILOT_PROXY_ARCHIVE_BUNDLE`). The latter constructs legacy cases from retained
rows and checks recovered filenames against the recorded names. Collection-path
tests use the same inventory to check bare, prefixed, and mixed replica paths.
The retired July inventories are no longer test dependencies; their historical
row and event counts are outside these checks.

## What differs from the snapshot

- A manuscript draft, its working notes and an archive listing were not meant for
  release and are not in this history.
- Real CHIME/FRB event numbers used as examples in tests, docs and one docstring are
  replaced with made-up ones of the same length and order. One real number is left, in the
  CHIME receiver profile and the weight manifest that repeats it.
- Workstation paths in docs and tests are environment variables
  (such as `PILOT_PROXY_ARCHIVE_BUNDLE`) or examples; the
  tests that need those inputs skip without them.
- Package versions in this repository start at 1.0.0, and products stamp the
  repository `WVURAIL/pilotproxy`. Detector core and schema versions continue the
  development repository's.
- Records derived from CHIME data are kept out of the current tree until CHIME clears
  their release. The history and the tags still hold them.
  [CHIME_DERIVED.md](CHIME_DERIVED.md) lists them, and the CHIME-derived values that
  remain.

## The packaged channel table

`src/pilotproxy/characterization/data/tolerance_table.json` was written by RFIsher
before its 1.0.0 release. Its provenance block names that development version (3.0.0,
commit `143bed0`) and a fork of RadioFisher (`WVURAIL/RadioFisher` 1.2.0). Neither is
part of a public history now: RFIsher's public history starts at 1.0.0, with the
earlier history kept privately, and the fork's repository was removed after RFIsher
took in its forecast code. RFIsher 1.0.1
(commit [`7285a45`](https://github.com/WVURAIL/RFIsher/commit/7285a45d1d71c34224f3d0bb63111dd2966cd562)) writes the
same table: every input and every channel value is identical, and only the run times
and the provenance block differ. The file is kept byte for byte because the word
tables record its SHA-256 and each bundle records the digest of its word table.

## Records keep their paths

Frozen records (`docs/evidence/` and `data/provenance/`) keep the absolute paths of the
workstation that wrote them. They are records and are not edited. The code never
reads those paths.
