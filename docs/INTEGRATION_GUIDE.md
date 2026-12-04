# Relaying a DTV pilot decision across X-engine nodes

**An integration guide for the CHIME and CHORD system architects.** Draft of 2026-09-25, revised
after two architecture reviews and a figure review.
Code references are `file:line` in kotekan at commit `c1daaf73` (the pushed head of the PR 1677
branch), from before the detector reached the Pathfinder X-engine. The status (Section 1) is revised
against kotekan `develop` at `7d31da23` (2026-11-12). On 2026-11-21 the messages, codes and
receiver decision were revised for PilotProxy fine decision v3 (kotekan#1924): the relay carries the
detector's statistic `[n_peak, d_rho]`, and each receiver decides it at its own word. On 2026-11-23
the silence threshold, check 6 at `M > 1`, retired sessions and the code of `d_rho = 0` were revised,
and the broker took the epoch as a deployment input and a capture clock that bounds `S`.
Items marked *Inference* were read from code but not run; items marked *assumed* have no source.

## Summary

**The problem.** Once per 41.94 ms frame, the PilotProxy detector measures the statistic
`[n_peak, d_rho]` of a DTV channel's pilot bin, and a consumer decides from it whether the pilot is
present. A DTV allocation touches 16 or 17 CHIME bins or 31 or 32 Pathfinder bins, and the F-engine
corner turn scatters them across X-engine nodes: on the Pathfinder every pilot has 15 siblings, on the
CHIME upgrade 0 to 15. Only the node holding the pilot can decide, so today the pilot bin is masked and
the rest of the allocation is not. Masking the whole allocation needs each statistic relayed to the
nodes that hold the other bins.

**The contract in five points** (Section 3).
- **Identity.** A decision names its frame by the FPGA sequence of the frame's first sample,
  qualified by the F-engine epoch, and its channel by `physical_channel`. It applies to that one
  frame on every node and never to another.
- **Messages.** Each pilot publishes one `DECISION` every `M` frames with the `M` pairs
  `[n_peak, d_rho]` of its detector and a repeat of the previous batch, so the next message
  recovers one lost message.
  The message is also the pilot's liveness signal. Every node registers its frequency list, and a
  pilot that falls silent is reported with `ABSENT`.
- **Clocking.** On every node one receiver, clocked by that node's capture and never by message
  arrival, writes exactly one decision frame per local frame. The detector, the capture and, under
  the recommended option, the GPU never wait on the network.
- **Deadline.** A frame with no decision `D` frames after it completes is invalid for that
  channel, with a reason code and an event. A missing decision never becomes a silent keep or mask,
  and invalid samples are counted apart from RFI and DTV in the data product itself.
- **Mask.** Each receiver decides a tested pair at the word of its channel, from the bundle. A
  reject removes every sample of every local bin of the channel for that frame, and a keep leaves
  the existing RFI mask as it is. A frame with no tested record is rejected by default. Channels
  outside the declared relayed set are untouched.

**Recommendation** (Section 4). Apply the mask at accumulation, option (B): a new DTV input to
`N2Accumulate`, on both instruments, with `D = 20` frames (0.84 s) and a correlation buffer
`C = 24` frames deep. The hold then sits after the GPU, so a relay fault never stalls correlation.
On the Pathfinder this needs no new memory. On the CHIME upgrade the accumulator's inputs need
their own depth parameter, deepened from 4 to 24 frames (about 5 GiB). Carry the messages through
a broker over UDP with a hot standby, with `M = 1`.

**Status.** The relay is not implemented in kotekan; a prototype is in `relay/`. The detector runs in
every Pathfinder X-engine node, where only the pilot bin is masked. Under fine decision v3 it makes no
decision itself and publishes the statistic that the relay carries (Section 1). It runs detect only on the CHIME upgrade. Its first Pathfinder run was in November 2026.

**What must be measured first** (Section 6). Each item needs the production X-engine at full load,
which the collaborations operate:
- the relay latency `L`, its spread `J`, and the skew between nodes;
- the correlation-buffer occupancy in normal operation;
- the host-buffer headroom before capture loss. On the Pathfinder this needs a packet-drop metric
  that does not exist yet.

`D` is then set from a soak test.

## 1. Purpose and status

This guide describes how the pilot decision can reach every frequency bin of its DTV channel,
across the X-engine nodes that hold them. It separates what the design fixes (Section 3, the
contract) from what is left to the architects (Section 4), and states what must be measured
before deployment.

**What exists** on kotekan `develop`:
- `cudaPilotProxyDetector` in every Pathfinder X-engine node (`config/chord/dtv.j2`, included by
  `config/chord/pathfinder.j2`). It decides only bound pilot bins, and halves with no bound pilot
  emit zero masks and powers.
- `DtvRfiMask`, which folds the decision into the RFI mask that every correlator and `RfiMaskSum`
  read, and clears every time bit of a rejected or invalid *local* frequency.
- A per-frame validity output, `dtv_fine_support` = `(rank_valid, n_bulk)`, with `(-1, -1)` for
  an unevaluated frame, under fine decisions v1 and v2.
- Under fine decision v3 (kotekan#1924, open on 2026-11-21), the statistic `dtv_stat`, uint64
  `[1, F, 2]`, one row `[n_peak, d_rho]` per local frequency and frame, with `(0, 2^64 - 1)` for a
  row the detector did not test. The detector then makes no decision: it leaves `dtv_mask` at 0
  and `dtv_fine_support` at `(-1, -1)`, and each consumer applies its own word with
  `pilotproxy_v3_keep` (PilotProxy `cuda/pilotproxy_decision.h`). `dtv_stat` is the relay's only
  input (Section 3.2), and its untested row is the source of `UNTESTED` (Section 3.7).
- The binding a publisher needs: the `coarse_freq` attribute of the `dtv_fine_powers` product names
  the bound channel of each row, and the startup log names each bound pilot.
- A REST switch, `/dtv_mask_enabled`, applied from a given time, and `frac_dtv_mask_enabled` in
  the visibility files, the share of each frame with the mask on.
- The recv node writes the detector products, one file per NUMA half and window of about 43 s.
- A detector for the CHIME upgrade geometry (`config/chime/dtv.j2`, 16384 samples, K = 128),
  detect only, with no visibility or weight consumer.

**What does not exist.**
- The cross-node relay, so the sibling bins of a pilot stay unmasked.
- A count of the samples the DTV mask removed apart from other RFI in the N2 metadata and vis
  files (Section 3.9). Only `n_rfi_fpga_ticks` of the combined mask is recorded.
- A metric for Pathfinder packet drops when the capture has no prefetched frame (a TODO at
  `lib/dpdk/crs16BoardCaptureWorker.hpp:406` on `develop`).
- A masked deployment. The detector has run with the mask and recording switched on one Pathfinder
  node. Each CHIME word is fixed from the instrument and the forecast (PilotProxy
  `docs/FIXED_WORD.md`), and runs with them start detect-only.

"Node" below means one GPU pipeline: its own capture, voltage ring, correlators, accumulator and
decision frames. A Pathfinder host runs two, one per NUMA half, in one process; the CHIME upgrade
config runs one per host. The node whose detector decides channel `c` is `c`'s **pilot node**;
every other node holding bins of `c` is a **sibling** for `c`. On the Pathfinder every node is a
sibling for most channels.

## 2. The problem

A DTV allocation is 6 MHz: 15 or 16 CHIME bins at 390.625 kHz, 30 or 31 Pathfinder bins at
195.3125 kHz, counted by bin center. With the bin at each edge, which straddles two channels, it touches
16 or 17 and 31 or 32 (membership rule in Section 3.1). The F-engine corner turn scatters an allocation's
bins over many nodes, and only one node holds the pilot.

- **CHORD Pathfinder.** 8 hosts, 2 pipelines each, 384 local frequencies per pipeline
  (`chord_pathfinder.j2:9`). Frequencies are placed as `freq_id = min + index*128 + stream_id`
  (`lib/utils/CHORDTelescope.cpp:627-636`). The capture writes local bin `stream_id/16 + 8*bin`
  (`crs16BoardCaptureWorker.hpp:459`) and keeps one receipt bit per `stream_id/16` (`:434`), so
  each pipeline holds one stream from every block of 16 consecutive stream IDs. Checked for
  channels 14 to 36 with `min_science_freq_id` 1536: every channel, including the seven with 30
  bins by center (15, 18, 22, 26, 29, 33, 36), contains a full aligned block of 16 stream IDs, so
  every channel reaches all 16 pipelines. **A pilot has 15 siblings**, one of them the other NUMA half
  of its own host. Every pipeline holds bins of every bound channel (up to 23).
- **CHIME upgraded X-engine** (the engine the 41.94 ms detector frame targets). 16 local
  frequencies per pipeline, 1024 global (`chime_upgrade_n2.j2:33-37`), one GPU used
  (`:8-9`); *Inference*: 64 hosts as configured. The frequency map comes from coco at run time
  (`:76-79`) and is not in the repository. A channel lands on 1 or 2 pipelines under a contiguous
  map and on up to 16 under a strided one.
- **CHIME present engine, for illustration only.** It integrates 12,288 samples, not aligned with
  the detector frame, so it cannot carry the mask. Its live map (Sept 2026, 159 hosts of 4 bins,
  from `coco baseband-status`) shows the scatter. Hosts per channel, 14 to 36:
  15, 13, 11, 4, 4, 12, 14, 12, 9, 13, 0, 13, 10, 16, 9, 11, 1, 12, 15, 14, 12, 15, 13.
  A fully live channel spans 9 to 16 hosts (channel 27: 16 bins on 16 hosts; 28: 15 on 9).
  The pilots of channels 19, 20, 24, 30, 31 and 34 sit on no live host.

## 3. Fixed by the design: the contract

Everything in this section is fixed. Values the architects set are named parameters, each with
the constraint it must meet (Section 3.10). "The relay layer" means whatever carries messages
between nodes: a broker, or multicast groups with absence detection in each receiver (Section
4.1). Each rule has one owner. The **receiver** on each node owns acceptance (3.4) and resolution
(3.5) under either relay layer, so the contract holds for both. The **relay layer** owns only
forwarding, its map and `ABSENT`; under multicast the receivers take over `ABSENT` too.

### 3.1 Identifiers

- **Frame.** A frame is named by the FPGA sequence number `s` of its first sample, always a
  multiple of the frame length `N_f`: 16384 samples at 2.56 us on the CHIME upgrade
  (`chime_upgrade_n2.j2:39-41`) and 8192 at 5.12 us on the Pathfinder (`chord_pathfinder.j2:31`),
  so `T_f = 41.94304 ms` on both. Boundaries are cluster-wide: on the Pathfinder
  `start_seq = future_seq - (future_seq % time_samples_per_frame)`
  (`crs16BoardCaptureWorker.hpp:308-309`); on the CHIME upgrade `alignment: samples_per_data_set`
  (`chime_upgrade_n2.j2:202`) gives one shared edge for every port
  (`lib/dpdk/iceBoardHandler.hpp:28,84-117`). First frames need not agree: the two Pathfinder
  halves "can start frames apart" (`chord_pathfinder.j2:269-274`). A decision applies to exactly
  one frame; partial overlap is rejected.
- **Epoch.** `chordMetadata` carries only `fpga_seq_num`, so the design fixes the epoch as the GPS
  time, in integer nanoseconds, of FPGA sequence 0: `Telescope::to_time_ns(0)`, which both
  telescopes take from the F-engine controller's `/get-frame0-time` endpoint
  (`CHORDTelescope.cpp:246`, `lib/utils/CHIMETelescope.cpp:43`). Every node reads it at startup
  from the same controller, so no agreement step is needed. The relay requires `require_gps: true`
  on every node; the CHORD default is false (`CHORDTelescope.cpp:241`). An F-engine resync changes
  the epoch and is handled as a restart of every node (Section 3.8).
- **Channel.** `c = physical_channel`, the ATSC channel number, 14 to 37, with 37 the control
  (`cudaPilotProxyDetector.cpp:174-176`). It is **not** `chord_channel_id`, which is the pilot bin's
  `coarse_freq` ID (`:184-186,577`, "Match the chordMetadata coarse_freq namespace").
- **Membership.** A bin spans its spacing `w` about its center `nu`, and it belongs to every
  channel `c` whose interval `[lo_c, lo_c + 6 MHz)` overlaps `(nu - w/2, nu + w/2)`, with
  `lo_c = 470 + 6(c - 14) MHz`. Centers: `nu = 800 - 0.390625 f` MHz for CHIME freq_id `f` (0 to
  1023), with `w = 0.390625` MHz; `nu = 0.1953125 k` MHz for Pathfinder `coarse_freq` `k`, with
  `w = 0.1953125` MHz. A bin that straddles an edge belongs to both channels: 23 bins on each
  instrument, one per edge between channels 14 and 37, among them CHIME freq_id 768, whose center is
  the 500 MHz edge of channels 18 and 19. No channel edge falls on a bin edge on either instrument,
  so the rule is exact in rational arithmetic. A pilot lies 0.31 MHz above its channel's lower edge.
  On the Pathfinder its bin never straddles. On CHIME, whose bins are twice as wide, the pilot bins of
  channels 15, 18, 26, 29 and 32 (freq_id 829, 783, 660, 614 and 568) also overlap the channel below,
  so each belongs to both channels and is kept only if both keep it. Each receiver computes
  membership from its own `coarse_freq` list; the relay layer uses the same rule on the registered
  lists.
- **Relayed set.** The channels that are relayed are an explicit deployment input, the same on
  every node, and every `DECISION` and `REGISTER` carries it as a bitmask. A channel outside the set
  is `NOT_RELAYED`: its bins keep the existing RFI mask and any static frequency excision,
  unchanged. A channel whose pilot is on no node is left out of the set; it is never inferred
  from silence. Before a run, a preflight check of the bundle and `P` against every node's
  `coarse_freq` list names each relayed channel whose pilot bin no node holds, and the operators
  take it out of the bundle (`NOT_RELAYED`) or put its pilot in `P` (`MASKED`). During a run the
  relay layer alarms on a relayed channel that no live registration publishes, without changing
  any code.
- **Permanent list.** `P` is a deployment input, the same list of `coarse_freq` IDs on every node.
  A bin in `P` is `MASKED` and rejected on every node, whatever its channel. A channel whose pilot
  bin is in `P` is **masked outright**: the detector does not evaluate it, it is left out of the
  relayed set, and every bin of it is `MASKED` and rejected at once, with no publisher expected and
  no relay alarm. This is how operators mask a channel whose fixed word they do not bind, and a
  `pending_campaign` channel must be handled this way, as the detector requires. The detector stops when
  `permanent_mask_freq_ids` names a bin it does not hold (`cudaPilotProxyDetector.cpp:953-956` at
  the #1924 head cbe3e5144), so each node's list is `P` restricted to its own bins, and the receiver
  refuses to start when the two disagree.
- **Pilot binding.** A node publishes channel `c` when the bundle profile of `c` has status
  `calibrated`, its `receiver_channel_id` is one of the node's `coarse_freq` and is not in `P`, and
  `c` is relayed. This is the detector's binding at its first frame (`:951-981`), so the publisher
  reads the `dtv_stat` row at that local index. The control channel 37 is bound but not relayed.
- **Publisher.** A deployment-assigned node ID, unique per pipeline and never 0 (`ABSENT` uses 0
  for "none"), plus a session: a nonzero random 32-bit value drawn when the process starts.
  Counters restart with each session, so a restart reads as a new session, not as a replay or a
  loss.
- **Bundle hash.** The first 8 bytes, read big-endian, of SHA-256 over `pilot_profiles.json`
  followed by `weights.bin`, exactly as installed in the runtime bundle directory the detector
  reads (`dtv_chord.j2:56-57`). Every node receives the expected value as a deployment input
  (`relay_bundle_hash`), whether or not it runs a detector, so a DISABLED detector and a node with
  no detector still have a value to compare. A pilot node hashes its own bundle at startup and does
  not publish if the result differs.
- **Changing the relayed set or the bundle.** Both change only by a cluster-wide restart, like an
  epoch change, with every node and relay instance given the new inputs together. There is no
  rolling change: while nodes disagree, their messages fail acceptance and the affected frames
  resolve `ID_MISMATCH`, never `VALID`.

### 3.2 Messages and the reference encoding

Three message types. The `DECISION` message is also the publisher's liveness signal: a pilot node
sends one every `M` frames for each channel it binds, whatever the pairs, even when every pair is
untested. There is no separate heartbeat.

**Reference encoding, version 2.** Version 1 carried decision and validity bits from `dtv_mask`
and `dtv_fine_support`, which fine decision v3 no longer fills, and is withdrawn.
- Integers are big-endian (network byte order). Types are as listed; every counter is unsigned and
  wraps modulo 2^32.
- A pair is the detector's `dtv_stat` row `[n_peak, d_rho]`, two uint64, copied unchanged. Pair
  `i` refers to frame `s + i N_f` (for the previous batch, `s - M N_f + i N_f`). An untested frame
  carries `(0, 2^64 - 1)`, which from a publisher means a fault (Section 3.7). Reserved bytes are 0.
- In the first `DECISION` of a session, `P = 0` and no previous pairs follow, which claims nothing.
  A publisher sends the previous batch only when it sent the batch just before, `s - M N_f`, in the
  same session; after a gap in its publishing, `P = 0`, so a pair never reaches another frame.
- One message per UDP datagram. The relay layer forwards each message verbatim: it never
  re-encodes, merges or splits them.
- The architects may replace this encoding, but only with one published, versioned schema per
  instrument that every node uses.

Header, every type (8 B):

| offset | size | field |
|---|---|---|
| 0 | 2 | magic `0x4D52` |
| 2 | 1 | version = 2 |
| 3 | 1 | type: 1 `DECISION`, 2 `ABSENT`, 3 `REGISTER` |
| 4 | 2 | instrument: 1 CHIME upgrade, 2 CHORD Pathfinder |
| 6 | 2 | length of the whole message in bytes, uint16 |

`DECISION`, pilot to relay layer to siblings (56 + 16(M + P) B; 88 B at `M = 1`):

| offset | size | field |
|---|---|---|
| 8 | 8 | epoch, int64 ns |
| 16 | 8 | `s`, uint64, the first frame of the batch, `s mod N_f = 0` |
| 24 | 4 | `N_f`, uint32 |
| 28 | 2 | `c` (`physical_channel`), uint16 |
| 30 | 1 | `M`, uint8, 1 to 32 |
| 31 | 1 | `P`, uint8, the number of previous-batch pairs: 0 or `M` |
| 32 | 8 | bundle hash |
| 40 | 4 | relayed set, bit `c - 14` |
| 44 | 4 | publisher node ID, uint32, nonzero |
| 48 | 4 | session, uint32, nonzero |
| 52 | 4 | counter, uint32, per (node, session, `c`), +1 per message |
| 56 | 16 M | the batch's pairs, `n_peak` then `d_rho`, uint64 each |
| 56 + 16 M | 16 P | the previous batch's pairs |

`ABSENT`, relay layer to siblings (48 B): no decision for `c` covers the frames from `s_from` on.

| offset | size | field |
|---|---|---|
| 8 | 8 | epoch, int64 |
| 16 | 8 | `s_from`, uint64, the first frame with no decision |
| 24 | 4 | `N_f`, uint32 |
| 28 | 2 | `c`, uint16 |
| 30 | 2 | reserved |
| 32 | 4 | node ID of the silent publisher of `c` (0 if none has registered `c`) |
| 36 | 4 | its session (0 if none) |
| 40 | 4 | relay instance ID, uint32, nonzero |
| 44 | 4 | relay counter, uint32, +1 per `ABSENT` from that instance |

`REGISTER`, every node to every relay instance (46 + 2n B; 814 B on the Pathfinder, 78 B on the
CHIME upgrade), sent at startup and every `R_ref` frames. The relay layer passes each one that
lists a published channel on to every node (Section 3.4):

| offset | size | field |
|---|---|---|
| 8 | 8 | epoch, int64 |
| 16 | 4 | `N_f`, uint32 |
| 20 | 4 | node ID |
| 24 | 4 | session |
| 28 | 4 | relayed set |
| 32 | 4 | published channels, bit `c - 14` (the channels this node's detector binds) |
| 36 | 8 | bundle hash |
| 44 | 2 | `n`, uint16, the number of local frequencies |
| 46 | 2n | the node's `coarse_freq` list, uint16 each, in local order |

### 3.3 Clocks

- **Capture clock.** Frame `s` is *complete* on a node when a per-frame signal that lies upstream
  of the hold, and never waits on it, has seen `s`. Every receiver count is in frames of this
  clock: the deadline `D`, the store horizon, the fast-fail count, and the registration refresh
  and expiry. The signal must keep advancing while frames are held. A clock downstream of the hold
  must never count `D`: under option (A), `rfi_buf`, which `DtvRfiMask` reads at `:69`, stops once
  the ring is full, so a writer clocked by it could never reach a deadline beyond the ring depth.
  The precedent for such a tap is `bufferBadInputs`, which takes its frame clock from
  `metadata_source: host_voltage_buffer_N` (`chord_pathfinder.j2:974,980`).
  - *Pathfinder.* The capture writes `network_input_buffer_N` (`chord_pathfinder.j2:851-875`), and
    `TransposeBasebandArray` moves each frame to `host_voltage_buffer_N` (`:914-946`). Both are 24
    frames deep (`host_side_buffer_depth`, `:72-74`). A tap on `host_voltage_buffer_N` keeps
    advancing until that buffer is full, and `network_input_buffer_N` gives 24 more frames before
    capture loss. Under (B), with `D ≤ C - 3`, the hold never reaches either buffer.
  - *CHIME upgrade.* The capture writes 16 per-frequency buffers `host_voltage_buffer_0` to `_15`,
    which `zeroSamples` then finishes in place (`chime_upgrade_n2.j2:150-162,269-276`). A frame is
    complete when all 16 hold it.
- **Relay clock.** The relay layer's frame clock is `S`, the largest `s` among the `DECISION`
  messages it has accepted in the current epoch, from all publishers. It measures silence against
  `S` (Section 3.5). If every publisher is silent, or only one channel is relayed, `S` stops and no
  `ABSENT` is sent; the receivers' fast-fail through `K` still ends the hold. Under multicast each
  receiver uses its own capture clock in this role.
  A broker bounds `S` by a capture clock of its own, the frames of `T_f` its monotonic clock has
  counted since `S` last moved, counted 1% fast. It refuses a `DECISION` whose `s` lies more than
  `F + D` frames past `S` and those frames. A receiver's store horizon lies `F` frames past its
  capture clock, and `S` lies up to `D - 1` frames behind capture while the publisher that leads
  it is late (Section 7 case 16). One far-future `s` would otherwise stop `S`, and with it
  `ABSENT` and the broker's registration expiry, for the rest of the epoch. A bound of `F + D`
  frames past `S` alone would refuse every publisher that resumes after `S` has stalled. The first
  `DECISION` a relay instance hears after it starts is not bounded; a far-future first `s` still
  stops `S` until the instance restarts. The broker's monotonic clock, not wall time, decides only
  whether a `DECISION` far past `S` is forwarded.
- **Wall-clock time.** No frame's code depends on wall-clock time. It stamps logs and may drive
  alarms.

### 3.4 Acceptance

A message is **accepted** only if it passes every check below; otherwise it is **rejected**. Each
receiver applies every check itself, under a broker or multicast. A broker applies the same rules
to decide what to forward, but no receiver relies on that.

1. **Format.** Magic, version, type, instrument and length are known and consistent.
2. **Epoch and period.** The epoch and `N_f` equal the node's own.
3. **Deployment inputs.** For a `DECISION` or `REGISTER`, which carry them, the relayed set and
   the bundle hash equal the node's deployment inputs.
4. **Channel.** For a `DECISION` or `ABSENT`, `c` is in the relayed set. One for a channel with no
   local bins is dropped without an event.
5. **Publisher.** For a `DECISION`, the node ID and session are `c`'s current publisher (below).
   For an `ABSENT`, the relay instance is the one allowed to send it (Section 4.1).
6. **Frame.** `s mod N_f = 0`, and for a `DECISION`, at least one frame of the batch is inside the
   store horizon (Section 3.5). Each frame of an accepted batch is then taken on its own: it is
   stored if it is inside the horizon, and otherwise dropped with an event, as late once its
   deadline has passed.

A message failing checks 1, 2 or 6 names no stored frame and is only logged. A well-formed
`DECISION` inside the horizon that fails check 3 or 5 is recorded against its frames as a
rejected message, which is used only to choose `ID_MISMATCH` at resolution. The exception is a
`DECISION` from a retired session (below), which is only logged.

**Publisher binding.**
- **Registrations.** Every receiver receives the `REGISTER` of every node that publishes a channel.
  The broker forwards them; under multicast they go to one cluster-wide group. The receiver keeps
  the unexpired ones: each expires `R_exp` frames of the receiver's capture clock after its last
  refresh. A `REGISTER` that fails checks 1 to 3 is refused, logged and alarmed, by the relay layer
  and by every receiver.
- **Current publisher.** `c`'s current publisher is the (node ID, session) of the one unexpired
  registration that lists `c` among its published channels. If none does, or registrations from
  more than one node do, `c` has no current publisher. Every `DECISION` for `c` is then rejected,
  and the receiver alarms. Neither claimant of a duplicate is ever preferred, so every receiver
  decides the same way whatever the arrival order. The conflict clears when one registration
  expires or is replaced.
- **Sessions.** A `REGISTER` from a node with a new session replaces that node's registration at
  once, and the old session is *retired*. Any later message from a retired session is rejected as
  an event only, never recorded against its frames, however long it was delayed, and a receiver
  never returns to a retired session. Each receiver remembers a few retired sessions per node.
- **Receiver start.** A receiver starts with no registrations. Until it has heard the `REGISTER`
  of `c`'s publisher, at most `R_ref` frames (about 1 s), `c`'s frames resolve `ID_MISMATCH`.

### 3.5 Receiver rules

- **One writer per node.** Exactly one frame-clocked writer produces a node's decision frame, on
  the pilot node too: there the detector's decisions reach it through a local feed, so the pilot
  node's bins of `c` are treated exactly as on a sibling. The writer emits exactly one decision
  frame per local frame and never blocks on the network. It stamps each frame with the local
  frame's sequence, frequency list and period, taken from the capture tap. Under (B), the decision
  frame is the DTV input of `N2Accumulate`, which stops with a fatal error unless every input
  matches the correlation frame in `fpga_seq_num`, `coarse_freq` and `time_downsampling_fpga`
  (`lib/stages/N2Accumulate.cpp:435-521`) and the frames are consecutive (`:531-536`). Under (A),
  it is `DtvRfiMask`'s `dtv_buf`, which stops on any gap or change (`DtvRfiMask.cpp:96-97`).
- **Copy and release.** The publisher and the local feed copy each detector output frame into the
  store and release it at once. Nothing may hold a `host_dtv_stat_buffer` frame, which is
  `host_side_buffer_depth` = 24 frames deep on the Pathfinder (`config/chord/dtv.j2:34-40` at the #1924 head
  cbe3e5144), while it waits on the network. Otherwise a
  detector can block on another node's pilot, and a two-node cycle closes.
- **No deadlock** (*Inference*, not yet run). With copy and release, the detector sits upstream of
  the hold under both options, and under (B) so do the capture and the correlators. So the oldest
  held frame anywhere in the cluster has already had its decisions computed and published, and no
  two nodes can wait on each other. Test case 15 in Section 7 runs it.
- **Store.** Decisions are stored by `(c, s)` and used only for the local frame with that `s`,
  never for another. With `s_cap` the latest complete local frame, the store accepts
  `s_cap - D N_f < s ≤ s_cap + F N_f`.
- **Resolution.** `(c, s)` is resolved at the earliest of three moments:
  - an accepted decision for `(c, s)` is in the store;
  - `c` is in fast-fail and `s` is complete;
  - `D` frames after `s` completes.

  Its code is assigned then, from what the store holds, in this order:
  1. an accepted decision (`VALID`; `UNTESTED` for the untested pair; `NO_DECISION` for a pair with
     `d_rho = 0`);
  2. `ABSENT` recorded for the frame (`PILOT_ABSENT`);
  3. a rejected message for the frame (`ID_MISMATCH`);
  4. nothing (`RELAY_MISSING`).

  Only one decision per `(c, s)` is used: the first accepted. A resolved `(c, s)` is final, and a
  later message for it is logged as late and discarded.
- **Decision.** At resolution the receiver sets the keep bit of each local bin of `c`,

  `g = not(id in P) and (K if the code is VALID, 0 if NO_DECISION, else k_Pi)`,

  where `K = 1` when `pilotproxy_v3_keep(n_peak, d_rho, u)` returns 1, and 0 when it returns 0. It
  returns -1 for `d_rho = 0`: the pair has no decision, and the code is `NO_DECISION`. `u` is the
  word of channel `c` in the node's bundle, the N2 word: `power_limit_multiplier_q16` where
  an older bundle carries one, else `cfar_multiplier_q16`, as `DtvRfiMask` takes it. The bundle hash
  (Section 3.1) makes `u` the same on every node. `id` is the bin's `coarse_freq`, `P` the
  permanent list (Section 3.1) and `k_Pi` the missing-record policy, a deployment input that defaults to 0, which rejects. The untested pair
  counts as missing, since the pilot node did not test that frame. A bundle with a bound
  channel of fine decision v1 or v2 is refused at startup: its detector publishes no pair. This is
  the receiver of Appendix G of the dissertation. A bin that straddles two channels takes the
  records of both, and its keep bit is the AND of the two, each with its own policy. Its code is that
  of the first channel that rejects it, or of the lower channel when both keep.
- **Release.** Frame `s`'s decision frame is emitted when every relayed channel with local bins is
  resolved for `s`. Bins outside the relayed set are `NOT_RELAYED` at once.
- **Fast-fail.** Each channel is either holding or in fast-fail.
  - *Entry.* A receiver puts `c` in fast-fail after `K` consecutive frames of `c` resolved without
    an accepted decision, or on an accepted `ABSENT` for `c`.
  - *In fast-fail,* frames do not wait for `c`: `(c, s)` resolves when `s` completes, from what the
    store holds.
  - *Exit.* `c` returns to holding on an accepted `DECISION` for `c` with a frame at or after `s_ff`
    inside the store horizon, where `s_ff` is the first frame of `c` resolved in fast-fail, or on the
    first accepted `DECISION` of a new session. That frame is usually resolved already; it is then
    logged as late and changes nothing, but the frames after it wait again. A decision whose frames
    inside the horizon are all older never ends fast-fail.

  This limits a persistent outage to `K` held frames instead of a lag of `D` frames that lasts as
  long as the outage.
- **`ABSENT` at the relay layer.** Silence is counted **per publisher**. The relay layer sends
  `ABSENT(c, s_from)` once it has received no message at all from `c`'s current publisher while
  `S` advanced `A` frames. `s_from` is the frame after the last batch it accepted from that
  publisher. It repeats `ABSENT` every `M` frames of `S` while the silence lasts. A pilot that is
  alive but running behind still sends, so it is never reported absent: its frames resolve `VALID`
  late while its lag is under `D`, and by the deadline and fast-fail beyond that. A relay instance
  counts silence only from when it started or became active, so at cold start it sends no `ABSENT`
  for a pilot it has not yet had time to hear. Under multicast each receiver applies the same rule
  on its own capture clock and records the `ABSENT` itself.
- **`ABSENT` at the receiver.** A receiver records `ABSENT(c, s_from)` for every `s ≥ s_from`. It is
  cleared only by an accepted `DECISION` for `c` with a frame at or after `s_from` inside the store
  horizon, or by the first accepted `DECISION` of a new session. A decision for `(c, s)` that
  arrives before `(c, s)` is resolved takes precedence over `ABSENT` for that frame. Once `ABSENT`
  has put `c` in fast-fail, the first decision after the silence ends both, and the frames after it
  wait again.

### 3.6 Deadline and late decisions

The deadline is `D` frames of the capture clock after frame `s` completes. If channel `c` has no
decision for `s` by then:
- the local bins of `c` in frame `s` are **invalid**, and an event `(c, s, lateness, code)` is
  logged;
- an invalid frame is never kept silently and never counted as a detector mask;
- a decision that arrives after the deadline is logged and discarded.

The thesis's single-node rule ("everything for frame n is done before frame n+1 is ready",
ch10:331) still binds the pilot's detector: it decides frame `n` before frame `n+1` is ready, so its
own bins and its published decision are never late on its account. The relay deliberately extends
the deadline to `D` frames for bins that wait on another node's pilot.

Whether invalid data are retained, quarantined or stop the run is downstream policy. The design's
default, and the policy fixed for the tests of Section 7, is to exclude them: the frame's
visibility and counts at the bin are removed, as for a mask, and the samples are counted under
their own code, separately from both RFI and DTV (Section 3.9). The policy bit `k_Pi` of Section
3.5 sets it on each node: 0 excludes them, and 1 retains them under their code, so a kept invalid
frame is still counted apart and is never a silent keep.

### 3.7 Codes

`VALID` is the only code under which the word decides. Under `NO_DECISION` the keep bit is 0,
and under every other relayed code it is `k_Pi`. A bin in `P`, or in a channel masked outright, is
coded `MASKED` instead (Section 3.1). Every code is
assigned by the receiver at resolution. No code may be encoded as a decision value: at the #1924 head cbe3e5144 a `dtv_buf`
byte of 1 masks and any byte other than 0 or 1 stops `DtvRfiMask` with a fatal error
(`DtvRfiMask.cpp:342-343`), and the 1-bit RFI mask cannot say "invalid".

| code | value | assigned when, at resolution |
|---|---|---|
| (never written) | 0 | reserved; the consumer stops with a fatal error if it reads 0 |
| `NOT_RELAYED` | 1 | the bin is in no channel of the relayed set (assigned at once) |
| `VALID` | 2 | an accepted decision with a tested pair |
| `UNTESTED` | 3 | an accepted decision with the untested pair `(0, 2^64 - 1)` |
| `PILOT_ABSENT` | 4 | no decision, and `ABSENT` recorded for the frame |
| `ID_MISMATCH` | 5 | no decision, no `ABSENT`, and a rejected message for the frame |
| `RELAY_MISSING` | 6 | nothing for the frame |
| `MASKED` | 7 | the bin is in `P`, or its channel's pilot bin is (assigned at once, always with the reject bit) |
| `NO_DECISION` | 8 | an accepted decision whose pair has `d_rho = 0` (always with the reject bit) |

**The untested pair** `(0, 2^64 - 1)` has two contexts. In Kotekan the detector writes it to every
`dtv_stat` row of each frame and then overwrites only the rows of its bound channels
(`cudaPilotProxyDetector.cpp:628-632,1107-1112,1182-1186` at the #1924 head cbe3e5144). A row with
no bound channel, where no detector runs, keeps it, and `DtvRfiMask` keeps a row that holds it
(`DtvRfiMask.cpp:141-143,346-358`). A relayed pilot always evaluates its bound row: the detector's
own switch `enabled_updatable_config`, which writes the untested pair to every row while off
(`cudaPilotProxyDetector.cpp:667-670,1138-1139`), is set in neither `config/chord/dtv.j2` nor
`config/chime/dtv.j2`. An untested pair from a publisher therefore means a fault. It is coded
`UNTESTED` and decided by `k_Pi`, which rejects by default.

**Reference layout of the (B) DTV input element**, one uint8 per (sub-integration, local bin):
bits 0 to 3 hold the code value above, and bit 7 is the reject decision, set when `g = 0` under
any code but `NOT_RELAYED`. Bits 4 to 6 are 0. The consumer zeroes the bin when bit 7 is set. `N2Accumulate` stops with a fatal error on any other value. The architects may
choose other values, within the rule that no code is a decision value.

### 3.8 Failure modes and declared responses

| failure | response |
|---|---|
| relay layer down, or a receiver's network thread hung (persistent outage) | frames resolve `RELAY_MISSING` at `D`. After `K` of them the channel enters fast-fail and the pipeline returns to its normal pace, releasing frames at completion as `RELAY_MISSING` until messages resume. Alarm after `Q` frames. Each channel's bins on its own pilot node are unaffected (local feed) |
| relay failover | at most one relay instance sends `ABSENT` at a time; receivers deduplicate by `(c, s)`; the standby holds the map because every node registers with every instance (Section 4.1) |
| pilot node down | the relay layer sends `ABSENT(c, s_from)` once no message from `c`'s publisher has arrived while `S` advanced `A` frames, and repeats it every `M` frames; receivers enter fast-fail. If no other publisher is live, `S` stops and no `ABSENT` comes; the receivers enter fast-fail after `K` frames resolved at `D` |
| pilot alive but running behind | no `ABSENT`, since it still sends. With a lag under `D`, its frames resolve `VALID` after a longer hold (under (B), off the GPU path). With a lag beyond `D`, frames resolve `RELAY_MISSING` at `D` and the channel enters fast-fail after `K`. Its decisions then fall outside the store horizon and are events only. Holding resumes on the first accepted decision for a frame at or after `s_ff` once the lag is back under `D` |
| pilot did not test its bound row, a fault (Section 3.7) | `DECISION` with the untested pair: `UNTESTED`, decided by `k_Pi` |
| one lost message | the per-(node, session, `c`) counter shows the gap; the repeat in the next message recovers it |
| two consecutive lost messages | the frame they both carried is lost. At `M = 1`, losing the messages for `s` and `s + N_f` leaves `s` with no decision (message `s + 2N_f` repeats only `s + N_f`), so `s` resolves `RELAY_MISSING` at `D`; nothing resends. Slack up to `D` absorbs a delayed message, not a lost one |
| duplicate message | idempotent: the first accepted decision for `(c, s)` is used |
| two nodes publish one channel | every receiver, and the broker, refuses both, so the channel's frames resolve `ID_MISMATCH`, with an alarm. The conflict clears when one registration expires or is replaced |
| node restart (every restart is a pilot restart) | Pathfinder: both halves run in one process (`accum_0`, `accum_1`: `chord_pathfinder.j2:1502,1512`), and on average about three of the 23 pilots sit on each host; the capture resumes at an aligned sequence about 30 s ahead (`crs16BoardCaptureWorker.hpp:308-309`). CHIME upgrade: ports start at one shared edge after `alignment_startup_delay: 20.0` s (`chime_upgrade_n2.j2:197`, `iceBoardHandler.hpp:84-117`). The restarted node clears its store and re-registers with a new session, which retires the old one on every receiver. Its siblings are in fast-fail for its channels meanwhile, and the first accepted `DECISION` of the new session returns them to holding |
| frequency map change mid-run | the detector stops with a fatal error on a `coarse_freq` change (`cudaPilotProxyDetector.cpp:644-647`), as does `N2Accumulate` (`N2Accumulate.cpp:517-521`; under (A), `DtvRfiMask.cpp:96-97`), and the Pathfinder capture flags unexpected stream IDs (`crs16BoardCaptureWorker.hpp:317-320`). The affected nodes restart and re-register. A registration expires after `R_exp` frames without a refresh |
| host wall-clock step | no effect: no frame's code depends on wall-clock time, and events are stamped with `(c, s)` |
| F-engine resync | cluster-wide. It breaks the sequence continuity that `N2Accumulate` requires (`:531-536`; under (A), also `DtvRfiMask.cpp:96-97`), so every node restarts and reads the new epoch. Messages of the old epoch are rejected as events and never mark a frame |
| relayed set or bundle changed | a cluster-wide restart (Section 3.1). A node left on the old inputs fails acceptance: `ID_MISMATCH` and an alarm, never `VALID` |
| epoch, period, hash, relayed-set or publisher mismatch | an event; the frames resolve from whatever else arrives; a persistent mismatch ends in `ID_MISMATCH` at `D`, then fast-fail and an alarm |
| receiver writer fails | stop the pipeline with an error, never stall it. `N2Accumulate` waits on each input with no timeout (`N2Accumulate.cpp:370-421`), as `DtvRfiMask` does under (A) (`DtvRfiMask.cpp:72`). So a watchdog must stop the pipeline if the decision frame for `s` has not been emitted within `D + 2` frames of `s`'s completion on the capture clock |
| metadata mismatch into the consumer | fatal, as today (`N2Accumulate.cpp:435-536`; under (A), `DtvRfiMask.cpp:82-97`). The writer copies local metadata from the capture tap, so this is a receiver bug |

### 3.9 What "mask" means, and where it is counted

For a local bin `f` of channel `c` in frame `s` with `VALID` and reject, every sample of `f` in that
frame is removed: 8192 on the Pathfinder, 16384 on the CHIME upgrade. The visibility and the valid
count then carry nothing from that frame at `f`. A keep leaves the existing RFI mask unchanged. The
mask covers every local bin of `c` on every node. A `NOT_RELAYED` bin is bit-identical to a run
without the relay. A `NO_DECISION` frame is removed in the same way, but it is not a DTV detection:
its samples are counted with the invalid codes.

- **Under (B),** `N2Accumulate` zeroes that frame's visibility and counts at `f` before
  accumulating. Under `variance_mode: EvenOddPosDef` (the Pathfinder, `chord_pathfinder.j2:1497`,
  and PR 1677) this gives it exactly what a frame fully masked at the correlator would give, by
  construction: the accumulator already lets a frame with zero valid samples contribute nothing to
  the mean or to the variance pairs (`N2Accumulate.cpp:696-698`), and its partner still adds its
  mean.
- **Under `variance_mode: CHIMEv1`** (the CHIME upgrade N2 config, `chime_upgrade_n2.j2:1062`) it
  does not. That mode accumulates `|C_odd - C_even|^2` on the raw sums (`N2Accumulate.cpp:997-1001`)
  and subtracts a bias `|V|^2 * sum (n_odd - n_even)^2` at output (`N2Accumulate.cpp:1251-1262`).
  Zeroing one frame of a pair puts the other frame's whole sum, signal included, into the variance,
  and the bias subtraction removes that signal only on average, so the weight comes out noisy and
  often negative. Simulated at the upgrade's geometry (autocorrelation, 238 frames of 16384 samples;
  `output/kotekan-1676-review-2026-09-25/check_halfpair_weight_sim.log`): one half-masked pair in
  the accumulation gives a median weight 0.65 of the true weight with 18% of weights negative; five
  give 0.29 and 34%; twenty give 0.12 and 41%. `EvenOddPosDef` stays at a median of 1.00 to 1.01
  with none negative in every case.

  **Rule.** Under `CHIMEv1`, a DTV reject of either frame of an even/odd pair drops the whole pair
  at `f`, as the second-stage frame mask already does (`N2Accumulate.cpp:679-683`), and books both
  frames' valid samples to `n_dtv_fpga_ticks`, not to RFI. The other route is to move the CHIME
  upgrade to `EvenOddPosDef`, which is the CHIME team's call; until then the pair drop is the
  contract. Under (A) the same holds: a `DtvRfiMask` clear of one frame feeds the CHIMEv1 variance
  the same half-masked pair, so (A) on CHIME needs the pair drop too.
- **Under (A),** `DtvRfiMask` clears every time bit of `f` in the correlator's RFI mask for that
  frame.

**Accounting.** Both options must give the same counts, as follows.
- **RFI counts stay SK-only.** `n_rfi_fpga_ticks` keeps counting the SK mask only. Under (A) this
  means `RfiMaskSum` must read the SK mask, not the combined one, on both instruments. The only
  config that wires (A) today does the opposite: with `dtv_apply_mask` set, `RfiMaskSum` reads
  `host_dtv_RFImask_buffer` (`n2k_chord.j2:4,144-147`), so DTV-cleared samples would enter
  `_n_rfi_samples_in_vis` as RFI (`N2Accumulate.cpp:686`). The CHIME `RfiMaskSum` is at
  `chime_upgrade_n2.j2:1022-1025`. Under (B), `RfiMaskSum` is untouched.
- **Two new counters per frequency.** `n_dtv_fpga_ticks` counts `VALID` rejects, and invalid
  samples, `NO_DECISION` among them, are counted by code. Each adds the samples the frame would
  otherwise have contributed at `f`, that is, its valid count before the DTV step. Under (B) that count is at hand: it is the
  counts frame, read before zeroing. Under (A) the counts correlator has already seen the combined
  mask, so the adapter would have to count what it clears per (frame, `f`) and pass that count on.
- **`n_rfi_only_fpga_ticks`** is derived today as `ticks - valid - pl`
  (`N2Accumulate.cpp:1159-1160`). Unchanged, it would absorb every DTV and invalid sample under
  either option, so it must subtract both new counters.
- **Where the counts land.** The counters are carried as follows, and each step belongs to its
  owner:
  - per frequency in the N2 frame metadata, beside `n_rfi_fpga_ticks` and `n_pl_fpga_ticks`
    (`lib/utils/N2FrameView.hpp:79-85`);
  - through `N2Metadata`'s serialized format across `bufferSend` (`lib/metadata/N2Metadata.cpp:22-35,
    64-69`), a format change that both ends must take together;
  - into the vis files that `hdf5N2Write` writes on the recv node, beside `rfi_fpga_count`
    (`lib/stages/hdf5N2Write.cpp:563-585`).

  Metrics alone do not meet the contract. A data product that cannot tell an invalid frame from a
  masked one breaks "never counted as a detector mask" at the boundary where it matters. The
  recv-node writer and the archive belong to other teams, so the names and layout are theirs, but
  the counts must reach the file.
- **Under (B), the `/dtv_mask_enabled` path stays off.** The correlators read the SK mask
  (`rfi_RFImask`), and `DtvRfiMask` is not wired. Otherwise the pilot bin is masked twice, at the
  correlator and at accumulation, and booked as RFI. The pilot node's own bins of `c`, the pilot bin
  included, get their decision through the local feed into the DTV input.

### 3.10 Parameters and their constraints

With `skew + L + J ≤ T_f` (Section 4.3), a decision arrives within `M` frames of its frame's
completion, and its repeat within `2M`.

| parameter | meaning | constraint | recommended |
|---|---|---|---|
| `M` | frames per message | 1 to 32; `q + 2M ≤ D` to survive one lost message (Section 4.3) | 1 |
| `D` | deadline, capture-clock frames | `q + ceil(λ1/T_f) ≤ D` (Section 4.3); under (B), `D + 2 ≤ C - 1` (Section 4.4) | 20 |
| `C` | (B): depth of the correlation buffer and of every `N2Accumulate` input | `C ≥ D + 3` | 24 |
| `F` | store horizon ahead of the capture clock | `F ≥ 1` | 2 |
| `A` | silence threshold, relay-clock frames | `3M < A ≤ D - 2`, so that two consecutive lost messages never read as silence (Section 7 case 2) and `ABSENT` arrives before the first uncovered frame reaches `D`. When another publisher's next message reaches the relay layer first, two lost messages leave a publisher unheard while `S` advances `3M` frames | 10 |
| `K` | frames without a decision before fast-fail | `K ≥ 2` | 3 |
| `Q` | frames of a non-`VALID` code before an alarm | `Q ≥ K` | 24 (1 s) |
| `R_ref`, `R_exp` | registration refresh and expiry, frames of the counting node's clock (`S` at the relay layer, the capture clock at a receiver) | `R_exp ≥ 3 R_ref` | 24 and 120 |

## 4. Architects' choices

### 4.1 The relay layer: broker or multicast

Under either choice, each receiver applies the acceptance rules itself (Section 3.4).
- **Broker.** It holds the map channel to nodes, built from each node's `REGISTER`, so neither the
  coco map nor the F-engine routing needs a static copy. It forwards each `DECISION` verbatim to
  the nodes that hold bins of `c`, passes every publishing `REGISTER` on to every node, and sends
  `ABSENT`. It is stateless apart from the registrations, `S` and the time `S` last moved, so a
  standby can run hot, and it gives one place to log. Its cost is one extra hop. It takes the epoch
  as a deployment input, the value the nodes read from the controller, so an instance restarted on
  a resync before the old nodes stop refuses them and serves the new epoch.
- **Multicast.** One group per channel for `DECISION`, and one cluster-wide group for `REGISTER`.
  It removes the hop and the single point, but needs switch support, and each receiver must then
  detect a silent pilot itself, counting `A` on its own capture clock. On the Pathfinder every
  pipeline holds every channel, so one group reaching all 16 pipelines serves every channel.

**Precedents.** `rfiBroadcast` sends UDP to an external broker (`lib/stages/rfiBroadcast.hpp:3`).
No cross-host input into `N2Accumulate` exists today. The bad-feed mask it consumes is generated
locally on each half by `bufferBadInputs` (`chord_pathfinder.j2:967-981`); only an archival copy
crosses hosts, to the recv node, through `bufferSend` with `drop_frames: true` (`:1575-1599`). The
relay's DTV input would be the first cross-host input, though its writer is local, clocked like
`bufferBadInputs`.

**Failover**, within the rule of Section 3.8:
- **Dual publish.** Pilots send each `DECISION`, and every node sends its `REGISTER`, to both
  instances. Both forward, and receivers deduplicate. Only the instance named primary in the
  deployment input sends `ABSENT`. The broker fan-out doubles to about 16,400 messages/s.
- **Address takeover.** One instance is active. The switch must complete in fewer than
  `D - M - 1` frames (18 at `M = 1`, `D = 20`), or every sibling of every channel gets a burst of
  `RELAY_MISSING` and enters fast-fail. The standby can meet that only if it already holds the
  map, so every node must send `REGISTER` to both instances' own addresses. A fresh instance would
  otherwise wait up to `R_ref` = 24 frames for the registrations.
- **Cold start.** A newly active instance starts `S` at the first `DECISION` it accepts and counts
  silence from then (Section 3.5), so it sends no `ABSENT` for a pilot it has not yet had time to
  hear.

*Recommendation:* a broker over UDP with a hot standby by dual publish; the repeated batch covers
single losses without TCP retransmission delays.

### 4.2 Where the mask is applied

Both options act before visibility accumulation and give the same sums and counts if built as in
Section 3.9. Neither exists today.

**(B) Accumulation: recommended.** The design fixes the following.
- **Input.** A new input `in_dtv_buf` to `N2Accumulate`, consumed 1:1 with the correlation frames
  like the RFI frame mask (`N2Accumulate.cpp:122,257-259`).
- **Type.** uint8 `[Tc, F]`, with dimension scalings `[sub_integration_ntime, 1]`.
  `Tc = samples_per_data_set / sub_integration_ntime` is 1 on both instruments
  (`chord_pathfinder.j2:31,36`; `chime_upgrade_n2.j2:39,850`). Each element is laid out as in
  Section 3.7.
- **Metadata.** `fpga_seq_num`, `coarse_freq` and `time_downsampling_fpga` equal those of the
  correlation frame, and the period equals `sub_integration_ntime`. These are checked like the
  other five streams (`:435-521`), and frames must be consecutive (`:531-536`).
- **Action** per (frame, `f`), from bit 7 of the code (Section 3.7):
  - bit 7 clear (a kept `VALID`, `NOT_RELAYED`, and under `k_Pi = 1` the other relayed codes but
    `NO_DECISION`): no change;
  - bit 7 set: zero that frame's visibility and counts at `f`, and add its would-be-valid count to
    `n_dtv_fpga_ticks` under `VALID`, or count it under its code otherwise (Section 3.9). Under the
    default `k_Pi = 0` (Section 3.6) every code but a kept `VALID` and `NOT_RELAYED` sets it.
- **The existing frame mask is not a substitute.** It drops the whole *pair* of frames it
  accumulates together and books the loss as RFI (`N2Accumulate.cpp:645-683`).
- **`/dtv_mask_enabled` stays off** (Section 3.9).
- **Depth.** The correlation buffer and every other `N2Accumulate` input must be `C` frames deep,
  the new DTV input included.
  - Pathfinder: already 24 (`chord_pathfinder.j2:482-485,505-508,524-527,544-552,573-578`); the
    bad-feed mask is 48 (`:259,599-602`).
  - CHIME upgrade: its five inputs (`chime_upgrade_n2.j2:663-665,870-872,881-883,892-894,900-902`)
    are sized by `gpu_buffer_depth` = 4. That value must stay 4: "this must be 4 since
    cudaTranspose2048_chime.cpp hard-codes" the ring size (`:46-48`), and it also sizes every GPU
    ring and `cudaProcess` depth (for example `:165`, `:363-380`, `:914`). The accumulator's inputs
    need their own depth parameter, set to `C`.

(B) holds partial visibilities, keeps relay faults off the GPU path, and runs in the one stage
that both instruments share.

**(A) Correlator input, for reference.** The mask goes in through `DtvRfiMask` with a validity
branch.
- The receiver writes `dtv_buf`, and the adapter must branch on validity.
- A per-(frame, frequency) validity path into `N2Accumulate` and the output counts is also needed.
- `RfiMaskSum` must stay on the SK mask (Section 3.9).
- It holds voltage, and a relay fault stalls the whole GPU pipeline up to `D`.
- The combined mask for frame `n` must exist before `n` is correlated, and must reach every
  consumer of the RFI mask, or visibilities and counts will disagree:
  - *Pathfinder.* Both correlators read the mask ring: the counts correlator at
    `chord_pathfinder.j2:1361-1365`, and in the test config at `n2k_chord.j2:116-137`.
  - *CHIME upgrade.* **Not a drop-in.** `DtvRfiMask` requires `num_times` 8192, frames of
    `1024*F` bytes and `rp*8 == dp` (`DtvRfiMask.cpp:45-46,50-59,82-84`), while the CHIME RFImask
    is `[16, F, 128]` (`chime_upgrade_n2.j2:619`), so the adapter stops with a fatal error. The
    correlator reads `host_xposed_voltage_ringbuffer` after a transpose and the mask ring (`:918`),
    and the counts come from a CPU stage, `lostSamplesToN2Counts`, reading
    `host_rfi_RFImask_buffer` (`:935-948`). The adapter must be rebuilt for that geometry and feed
    both consumers.

| held per pipeline | (A) voltage | (B) partial visibilities |
|---|---|---|
| Pathfinder | 384 MiB/frame; 4 ring + 24 host frames exist | 27 MiB/frame; the correlation buffer and its co-inputs are 24 frames (648 MiB), the bad-feed mask 48 (`chord_pathfinder.j2:259,482-485,505-508,524-527,544-552,573-578,599-602`) |
| CHIME upgrade | 512 MiB/frame; 4 ring frames; host voltage 816 frames (`:42,150-162`) | 258 MiB/frame; the correlation buffer and its co-inputs are 4 frames, sized by `gpu_buffer_depth` (`:663-665,870-872,881-883,892-894,900-902`), which must stay 4; they need their own depth parameter |

Memory is not the deciding cost on the CHIME upgrade. Its host voltage buffers are 16 buffers of
816 frames of 32 MiB, about 408 GiB (`chime_upgrade_n2.j2:42,150-162`). Deepening the correlation
buffer by 20 frames, from 4 to 24, costs 5.0 GiB, about 1.2% of that; the co-inputs are much
smaller.

*Recommendation:* **(B) on both instruments.**
- On the Pathfinder it needs no new memory.
- On the CHIME upgrade, (B) costs a new depth parameter for the accumulator's inputs and about 5 GiB.
  (A) would instead cost an adapter rebuilt for the `[16, F, 128]` mask and fed to two consumers,
  and would put relay faults on the GPU path.
- Under (A) on the Pathfinder, all 16 correlators would also run at the pace of the slowest of up
  to 23 pilot paths.

### 4.3 Batch size `M`, lag and hold depth

The worst lag of a frame's decision, from the frame's completion on the sibling to receipt, is
`λ = (M - 1) T_f + skew + L + J`. With one lost message, the repeat arrives `M` frames later:
`λ1 = λ + M T_f`. The terms are:
- `L`: from the frame's arrival in the pilot's ring, when its detector can start, to receipt at the
  sibling. It includes the detector's stage latency, the publisher, the network and the relay layer.
- `J`: the spread of `L`.
- `skew`: how much later the pilot's ring receives frame `s` than the sibling's does. A persistent
  skew uses up that much of `D` permanently.
- `q`: the frames by which the sibling's hold point runs behind its capture in normal operation
  (near 0 when the GPU keeps up).

**Deadline, both options.** `q + ceil(λ/T_f) ≤ D` for the normal path, and `q + ceil(λ1/T_f) ≤ D`
to survive one lost message. With `skew + L + J ≤ T_f`, these are `q + M ≤ D` and `q + 2M ≤ D`.

**Hold depth**, the slots in use when a frame is released, the one being written included:
- **(A), in the voltage ring:** `H_A = M + ceil((skew + L + J + t_corr)/T_f)`. Here `t_corr` is the
  correlator time per frame, needed after release before the slot is reused. `B ≤ 3` of the 4 slots
  may be held without back-pressure, with the 4th kept spare (ring depth 4:
  `chime_upgrade_n2.j2:46-48`, `chord_pathfinder.j2:72`). Beyond `B`, the ring producer waits
  (`lib/core/ringbuffer.hpp:72-83`, `lib/cuda/cudaCopyToRingbuffer.cpp:83-85`). Back-pressure then
  fills the host buffers, with no loss until they are full.
- **(B), in the correlation buffer:** `H_B = M + ceil((skew + L + J)/T_f) + 1`.
  - Correlation comes before the hold, so `t_corr` does not enter unless it exceeds `λ`.
  - The `+ 1` is the previous frame. `N2Accumulate` sums frames in pairs, keeps the previous
    frame, and releases it only on the next iteration (`N2Accumulate.cpp:645-654,758-773`).
  - At a deadline, about `D + 2` slots are in use: the frame at its deadline, the frames after it,
    and the kept frame.
  - Up to `C - 1` slots may be in use with the GPU unaffected. Beyond that, the GPU waits for a
    free slot, and the ring and host frames come on top.

*Recommendation:* `M = 1`, with `M = 2` as the fallback if per-message cost shows at full load.
Under (A), only `M = 1` recovers a lost message inside the ring. Under (B) with `D = 20`, any
`M ≤ 10` survives one loss, and the silence threshold `3M < A ≤ D - 2` (Section 3.10) limits it to
`M ≤ 5`; for example `M = 4` gives 8 frames of lag and 10 slots in use. See the table in Section 5.

### 4.4 Deadline `D`

- **(A):** `D ≤ (ring depth - 1) + host frames - margin`, the margin being host buffer kept for GPU
  hiccups. The ring budget `B` does not enter: setting `B = 2` does not shrink `D`.
- **(B):** `D + 2 ≤ C - 1`, that is `D ≤ C - 3`, keeps relay faults off the GPU path. A larger `D`
  is possible but lets the relay stall the GPU.

Larger `D` recovers more late decisions but spends margin; smaller `D` turns more jitter into
invalid frames.

*Recommendation:* under (B), `D = 20` frames (0.84 s) with `C = 24` on both instruments, so that
the two share one set of parameters.
- At a deadline about 22 of the 24 slots are in use, which leaves two free, one of them for the
  GPU's next write.
- On the CHIME upgrade this needs the accumulator's inputs deepened from 4 to 24 through their own
  parameter (Section 4.2).
- For reference, under (A), keeping half the host buffer as margin gives `D = 15` (0.63 s) on the
  Pathfinder and 9 (0.38 s) on the CHIME upgrade. The CHIME figure comes from
  `host_buffer_depth: 12` (`chime_upgrade_n2.j2:45`), which sizes the small mask side-chain
  buffers (`host_pl_mask_buffer`, about 1 MiB a frame; `host_bf_mask_buffer`, 2 KiB), so it is a
  configuration value, not a limit.

Set `D` finally from the soak test.

### 4.5 Where the receiver runs

Options: a kotekan stage in each pipeline; one daemon per host serving both halves; or beside the
broker. A per-host daemon must track two capture clocks that can start frames apart and must never
cross the halves (`chord_pathfinder.j2:269-274`).

*Recommendation:* one receiver stage per pipeline, with its network thread separate from the
frame-clocked writer, as the single producer of that pipeline's decision frame.

## 5. The numbers

| | CHIME upgrade | Pathfinder |
|---|---|---|
| frame | 16384 x 2.56 us = 41.94304 ms | 8192 x 5.12 us = 41.94304 ms |
| bins per DTV channel, by center (touched) | 15 or 16 (16 or 17) | 30 or 31 (31 or 32) |
| pipelines per channel | 1 or 2 (contiguous map) to 16 (strided) | all 16 |
| siblings of a pilot | 0 to 15 | 15 |
| GPU voltage ring | 4 slots | 4 slots |
| host slack beyond the ring (*Inference*, from the configs, not measured) | about 12 frames (0.5 s), set by `host_buffer_depth: 12` (`chime_upgrade_n2.j2:45,352-354,366-368`), a configuration value; voltage itself 816 frames for baseband | about 24 frames (1.0 s) in `host_voltage_buffer_N`, and 24 more in `network_input_buffer_N` (`chord_pathfinder.j2:72-74,325-328,353-356`) |
| correlation buffer and co-inputs | 4 frames, sized by `gpu_buffer_depth` (`chime_upgrade_n2.j2:663-665,870-872,881-883,892-894,900-902`); need their own depth parameter | 24 frames (`chord_pathfinder.j2:573-578`) |
| recommended `D`, option (B) | 20 frames (0.84 s), after deepening to 24 | 20 frames (0.84 s) |
| `D` under option (A), for reference | 9 frames (0.38 s) | 15 frames (0.63 s) |

**Message rate.**
- `DECISION`: 23.8 messages/s per channel at `M = 1`. After fan-out to at most 15 siblings, the
  whole band is at most 23 x 15 x 23.8, about 8,200 messages/s. At 88 B per message plus about
  42 B of UDP, IP and Ethernet headers, that is about 1.1 MB/s. Dual publish doubles both.
- `REGISTER`, passed on to every node about once a second from each publishing node: at most
  16 x 16 = 256 messages/s (0.22 MB/s) on the Pathfinder, and about 23 x 64, or 1,500 messages/s
  (0.18 MB/s), on the CHIME upgrade.

**Batch table.** It assumes `skew + L + J ≤ T_f` (*assumed*: skew 0, `L + J ≤ 20 ms`), which makes
each ceiling term 1. "Lag" is `ceil(λ/T_f)` / `ceil(λ1/T_f)`.

| `M` | msgs/s per channel | lag, normal / one loss | (A) `H_A`, normal / one loss | (A) frames beyond `B = 3` | (B) `H_B`, normal / one loss | (B) within `D = 20` | worst added delay |
|---|---|---|---|---|---|---|---|
| 1 | 23.8 | 1 / 2 | 2 / 3 | 0 / 0 | 3 / 4 | yes / yes | 20 ms |
| 2 | 11.9 | 2 / 4 | 3 / 5 | 0 / 2 | 4 / 6 | yes / yes | 62 ms |
| 4 | 6.0 | 4 / 8 | 5 / 9 | 2 / 6 | 6 / 10 | yes / yes | 146 ms |
| 8 | 3.0 | 8 / 16 | 9 / 17 | 6 / 14 | 10 / 18 | yes / yes | 314 ms |
| 24 (about 1 s) | 1.0 | 24 / 48 | 25 / 49 | 22 / 46 | 26 / 50 | no / no | 985 ms |

Delay is `(M - 1) T_f + skew + L + J`. No row that fits needs new memory on the Pathfinder. The
column "within `D = 20`" checks the deadline alone: with `3M < A ≤ D - 2`, `D = 20` allows `M ≤ 5`,
and `M = 8` needs `D ≥ 27`.
- Under (A), only `M = 1` recovers a lost message inside the ring. A 1 s batch uses 22 of the
  Pathfinder's 24 host frames with no loss and overruns the CHIME upgrade's 12, and a single lost
  message overruns both.
- Under (B), a 1 s batch's lag of 24 frames exceeds `D = 20`, and holding it would take about 26
  slots, more than `C = 24`, so the relay would stall the GPU.

## 6. What must be measured before deployment

None of these is in any source read for this design. Measuring them needs the production X-engine
running at full load, which the CHIME and CHORD collaborations operate.
- **Latency and skew.** `L`, from the frame's arrival in the pilot's ring to receipt at the
  sibling, including the detector's stage latency on the target GPUs; the only figure is a 0.90 ms
  kernel time on a laptop GPU. Also its spread `J`, at full load with all pilots publishing. Also
  the skew between nodes, which depends on how full each node's host buffers run, so a decision can
  reach a sibling frames early or late.
- **Correlation-buffer occupancy** under (B) in normal operation, and the `N2Accumulate` time per
  frame; under (A), the correlator time per frame `t_corr`.
- **Host-buffer headroom under load.** The occupancy of the buffers in Section 5 in normal
  operation, and the exact frame count before the capture drops packets, traced stage by stage
  (`crs16BoardCaptureWorker.hpp:357-380`, `lib/dpdk/iceBoardShuffle.hpp:652-655`). On the
  Pathfinder this needs the missing drop metric (`crs16BoardCaptureWorker.hpp:363`) first.

Also to be settled: the CHIME upgrade's coco frequency map.

## 7. Test plan

**Replay test.** One host with file-fed pipelines, as in the existing composed replay: a pilot and
at least one sibling, run under (B), and under (A) only if (A) is chosen.
- The offline reference is computed from the same decisions and codes, with the exclusion policy
  of Section 3.6.
- A file-fed source has no capture loss and blocks under back-pressure. The replay can therefore
  show buffer occupancies, but not the absence of capture loss; that is for the soak.

Run a clean pass, then repeat with each of these:
1. **One message dropped.** Outputs identical to the clean pass; the counter logs the gap.
2. **Two consecutive messages dropped.** Exactly one frame `RELAY_MISSING`, everything else
   identical.
3. **Both carriers of frame `s` delayed past `D`** (the message for `s` and the one for `s + N_f`
   that repeats it), or one delayed and the other dropped. Frame `s`'s bins of `c` are
   `RELAY_MISSING`, with exactly one event; the late messages are logged and discarded, and no other
   frame changes.
4. **A duplicate, a wrong epoch, a wrong bundle hash, and an `s` off a frame boundary.** No change to
   the output, one event each.
5. **The pilot silenced.** With another publisher live: `ABSENT` before `D`, fast-fail, and a return
   to holding on the next message. With no other publisher: no `ABSENT`, and fast-fail after `K`.
6. **The pilot lagging.** By 5 frames: every frame `VALID` and no `ABSENT`. By more than `D`:
   `RELAY_MISSING`, then fast-fail, no `ABSENT`, and a return to holding once the lag is back under
   `D`. The channel does not flap in either case.
7. **The pilot restarted with a counter reset.** A new session and re-registration, with no loss or
   replay reported. Old-session messages injected after the new `REGISTER` are rejected, and no
   decision crosses the restart.
8. **A sibling restarted.** Its store is cleared and it re-registers. `ID_MISMATCH` lasts at most
   `R_ref` frames, then frames are `VALID`, and no decision crosses the restart.
9. **A duplicate publisher.** A second node registers the pilot's channel: every receiver refuses
   both, the frames are `ID_MISMATCH` with an alarm, and the conflict clears when one registration
   expires.
10. **A rolling change** of the relayed set or the bundle hash on one node. Frames between
    mismatched nodes are `ID_MISMATCH`, never `VALID`, with an alarm.
11. **`UNTESTED` and `NO_DECISION`.** The untested pair, injected: the frames are excluded under
    their own code at `k_Pi = 0` and kept at `k_Pi = 1`, and never counted as DTV. A pair with
    `d_rho = 0`: `NO_DECISION`, excluded at either `k_Pi`, and never counted as DTV.
12. **`NOT_RELAYED`.** A channel left out of the relayed set has its bins bit-identical to a run
    without the relay.
13. **The network thread hung, and the relay layer stopped.** `RELAY_MISSING` at `D`, then
    fast-fail, and the pipeline back to its normal pace. Then an instance failover, by dual publish
    and by address takeover to a standby that holds the map.
14. **The writer killed.** The watchdog stops the pipeline with an error; it does not stall.
15. **Mutual dependency.** Two pipelines, each the pilot for one channel and a sibling for the
    other: no deadlock, with a stall injected on each side in turn.
16. **The (B) budget.** Every message delayed by `D - 1` frames:
    - every frame is `VALID`;
    - correlation-buffer occupancy stays at most `D + 2 ≤ C - 1`;
    - the GPU never waits for a free output frame;
    - the ring and host-buffer occupancies equal the clean pass;
    - `D` is counted on the capture clock throughout.
17. **An epoch change.** Every node restarts, and no old-epoch message marks a frame.

**Pass:**
- visibilities and counts are bit-identical to the offline reference;
- `n_rfi_fpga_ticks` equals a run without the relay;
- the DTV and invalid counters in the N2 frames and in the vis file equal the reference;
- no invalid frame is reported as a keep or a mask;
- `N2Accumulate` (under (A), `DtvRfiMask`) never stops with a fatal error except in case 14.

**Soak.** On the Pathfinder, all 16 pipelines at full load, for at least 24 h; 8 h is the minimum
engineering run, as in the thesis acceptance table (`tab:deployment:acceptance`, ch10:518).
- Run shadow mode first, with decisions and codes recorded beside the data and not applied, then
  applied. In shadow mode, check that every sibling's received decisions equal the pilot's own log
  for each `(c, s)`.
- Record `L`, `J`, node skew, correlation-buffer occupancy, the invalid rate by code and capture
  drops, and include one failover.
- Pass:
  - the hold never reaches `D` in normal operation;
  - no capture drops are caused by the hold, which is measurable only once the drop metric exists;
  - relay losses meet the thesis frame-loss row (ch10:520). Outside injected failures,
    `RELAY_MISSING` and `ID_MISMATCH` together stay at or below `1e-5` of frames per relayed
    channel, with no run of more than 2 consecutive frames.

**CHIME upgrade.** A separate replay and soak on the upgrade configuration, once the detector
exists for its geometry and the accumulator's inputs are deepened.
