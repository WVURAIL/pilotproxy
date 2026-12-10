# Pathfinder baseband dumps against the GPU detector, 2026-12-09

This record runs `tools/pathfinder_baseband_replay.py` on baseband dumps and GPU `dtv_stat` that Kotekan wrote.
Every whole block of the dump matches the GPU's `[n_peak, d_rho]` bit for bit.

**Build.** Kotekan `pilotproxy-core6` c769e513b (kotekan#2004, core 6.0.0) with `ar/chord_baseband_dump` 8aa92575c
(kotekan#1954) merged in locally. The merge was clean. It was built in the `kotekan-2404:pins` container with
`-DUSE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DUSE_HDF5=ON` and run on the laptop RTX 5000 Ada.

**Pipeline** (`pathfinder_baseband_gpu.yaml`). One node half with four frequencies, the bound channels of the P1
sweep bundle `pathfinder-p1-sweep-75ba842d`:
- testDataGen makes random `int4x2_swapped_withoffset` voltages `[8192, 4, 2, 64]` at real time, 140 frames.
- The GPU detector runs as `config/chord/dtv.j2` runs it, with the bad feed mask from `bufferBadInputs`: inputs
  3, 12, 46, 64, 99 and 127 are bad, so 122 inputs are summed.
- `dtv_stat` goes through `NDArrayTimeConcat`, here 8 blocks a window, and `hdf5FileWrite` with per-frame metadata,
  as recv writes it.
- `basebandReadout` and `BasebandWriter` make the dumps as `pathfinder.j2` and `recv_baseband.j2` do: slots of 4096
  samples and `max_dump_samples` 292969.

`run.sh` posts one dump at DM 0 from fpga_seq_num 30 * 8192 + 3000 for 292969 samples. The window starts and ends
inside a detector block. Run it as:

```bash
docker run --rm --gpus all --ulimit memlock=-1:-1 --cap-add=SYS_NICE --cap-add=IPC_LOCK --user $(id -u):$(id -g) \
  -v <dirs> kotekan-2404:pins run.sh <build>/kotekan/kotekan <bundle> <work>
PYTHONPATH=src python check.py <work> <bundle> summary.json
```

**Results** (`summary.json`):
- Four dump files of 72 slots each, samples [248760, 541729).
- Replay with the run's mask: 140 blocks compared (35 per channel), 140 matched, exit 0. It dropped 8 partial
  blocks, at seq 245760 (5192 samples in the dump) and 540672 (1057 samples), for each channel.
- Faults: with every input summed, with the dump one sample late, and with real and imaginary parts swapped, all 140
  blocks mismatch and the tool exits 1.
- The dump samples equal the generated voltages (rawFileWrite of `host_voltage_buffer`) at the same seq.
- The CPU reference on the generated voltages, with the bad inputs zeroed, equals the GPU's `dtv_stat` on all 544
  recorded blocks (136 per channel).
- The test writer `tests/support/pathfinder_dump.py` writes Kotekan's dump files byte for byte, apart from the
  clock times in the slot metadata. `tests/data/pathfinder_dump_slot_metadata.bin` holds the 72 slot headers of
  `baseband_1_2869.data` from this run.

The data (726 MB) is not kept.
