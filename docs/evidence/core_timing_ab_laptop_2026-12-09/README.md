# Kernel core 6.0.0 against core 4.2.0 on the laptop RTX 5000 Ada, 2026-12-09

This record times `PilotProxy_Compute_FineStatV3_U64` of core 4.2.0 against core 6.0.0.
- Core 4.2.0 is from tree eb6be8b, the tree timed on the L40S on 22 Nov. It is called with the frame-power output, as
  it was there.
- Core 6.0.0 is from tree 306873e.
- Both were built with `make -C cuda SM=89` and nvcc 13.3.
- The geometry and inputs are those of `v3_timing_laptop_2026-11-21/v3_timing.py`: K = 128, 2048 inputs, 128 windows
  per 41.94 ms frame, 16 channels.
- Host: the RTX 5000 Ada laptop GPU under WSL2. There was no correlator load, so every time here is idle.
- The two cores' fine powers and statistic are bit-identical (`summary.json`, `digest`).

**Main comparison.** `interleaved.py` loads both cores in one process and alternates them A, B, A, B frame by
frame. Times are in ms.

| Form | 4.2.0 median | p99 | max | 6.0.0 median | p99 | max | 6.0.0/4.2.0 median | 95% CI |
|---|---|---|---|---|---|---|---|---|
| one channel | 0.833 | 1.486 | 14.47 | 0.825 | 1.207 | 19.58 | 0.990 | 0.987–0.993 |
| 16 in sequence | 11.777 | 12.630 | 21.63 | 11.671 | 12.462 | 18.74 | 0.991 | 0.990–0.992 |
| 16 in one batch | 8.475 | 9.130 | 12.26 | 8.465 | 9.024 | 12.17 | 0.999 | 0.998–1.000 |
| 16 in sequence, paced | 15.849 | 26.249 | 34.30 | 15.702 | 24.694 | 45.03 | 0.991 | 0.988–0.993 |

- Idle forms: 2000 calls per core.
- Paced: one core per frame for 180 s, 2146 frames per core. One frame was late, the 6.0.0 frame of 45.0 ms.

**A/B blocks.** `run_ab.sh` and `core_timing.py` run one core per process and alternate A, B. Idle: 8 blocks per core.
Paced: 6 blocks of 30 s per core. The ratio of 6.0.0 to 4.2.0, as median / p99 / max:
- one channel: 0.986 / 0.905 / 1.291
- 16 in sequence: 0.993 / 1.005 / 2.079
- 16 in one batch: 1.000 / 1.008 / 3.667
- 16 in sequence, paced: 1.046 / 0.973 / 1.003

The block ratios drift with the laptop's thermal state. The GPU reported SW Thermal Slowdown throughout. Other jobs
held the host load at 3–14.

**The maxima.**
- They come from host events and land on either core. A one-channel call has a median of 0.83 ms but a maximum of
  14–20 ms.
- The two large 6.0.0 block maxima, 34 and 49 ms, fall in two blocks where several forms spiked within the same few
  hundred calls.
- The slow tail is thinner for 6.0.0. Interleaved paced frames over 25 ms: 49 for 4.2.0 against 16 for 6.0.0.

Absolute times here are about twice those of `v3_timing_laptop_2026-11-21` because of the throttling. Only the ratios
carry over.

**Result.** Core 6.0.0 is no slower than 4.2.0. It does the same work without the frame-power reduction.

## Reproduce

Build `cuda/` in two worktrees, one at eb6be8b and one at the later tree, then run:

    A=<4.2.0 worktree> B=<6.0.0 worktree> ./run_ab.sh
    mkdir -p interleaved && python interleaved.py idle <A> <B> interleaved/idle.json 2000
    python interleaved.py paced <A> <B> interleaved/paced.json 180
    python analyze.py

The raw per-block times (about 1.4 MB) are not in the repository.
