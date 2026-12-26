# Relaying a DTV pilot decision across X-engine nodes

**An integration guide for the CHIME and CHORD system architects.** Draft of 2026-09-25, revised
2026-12-24. Code references are `file:line` in kotekan at commit `c1daaf73` (the kotekan#1677 branch,
since merged) unless another commit is named, and the detector is cited at cbe3e5144, an earlier state
of kotekan#1924 (merged 2026-11-23). `chime_upgrade_2numa.j2` is cited on `develop`. On `develop` most lines
have moved, `chord_pathfinder.j2` is now `config/chord/pathfinder.j2`, and `chime_upgrade_n2.j2` is
replaced by `config/chime/chime_upgrade_2numa.j2`. Items marked *Inference* were read from code but not
run; items marked *assumed* have no source.

## Summary

**The problem.** Once per 41.94 ms frame, the PilotProxy detector measures the statistic
`[n_peak, d_rho]` of a DTV channel's pilot bin, and the node that holds the pilot decides from it,
at the channel's word, whether the pilot is present. A DTV allocation touches 16 or 17 CHIME
bins or 31 or 32 Pathfinder bins, and the F-engine corner turn scatters them across X-engine nodes:
on the Pathfinder every pilot has 15 siblings, on the CHIME upgrade 0 to 16. Only the node holding
the pilot can decide, so today the pilot bin is masked and the rest of the allocation is not. Masking
the whole allocation needs each decision relayed to the nodes that hold the other bins.

**The contract in five points** (Section 3).
- **Identity.** A decision names its frame by the FPGA sequence of the frame's first sample,
  qualified by the F-engine epoch, and its channel by `physical_channel`. It applies to that one
  frame on every node and never to another.
- **Packets.** The pilot node sends one 32-byte packet per frame per channel. It carries the keep bit
  of its own frame and of the frame before, so one lost packet costs nothing. The packet goes
  straight from the pilot node to one multicast group per channel.
- **Clocking.** On every node the GPU writes one frame per period into the queue before
  `N2Accumulate`, and the accumulator takes the oldest frame in order. The GPU never waits for a
  decision, and the receiver's network thread is separate from the frame-clocked thread.
- **Release.** A frame's bins of a channel are kept only when the channel's keep bit arrived.
  Otherwise they are masked, and the code names the reason: a gap in the packets, a timeout, the end
  of the queue, a link that is down, or no decision from the detector. A frame once masked stays
  masked.
- **Mask.** A reject of either frame of an even/odd pair skips that pair at every local bin of the
  channel, and a keep leaves the existing RFI mask as it is. Channels outside the relayed set are
  untouched. Skipped samples are not counted as RFI, and the receiver counts releases by code.

**Recommendation** (Section 4). Apply the mask at accumulation, option (B): a new DTV input to
`N2Accumulate`, on both instruments, with the correlation buffer as the receiver's queue. On the
CHIME upgrade that queue is `gpu_buffer_depth` = 4 frames, kept as it is, and a frame waits one
frame period for its bit. Carry the packets by UDP multicast, one group per channel, with no broker.

**Status.** The relay is implemented in Kotekan on the branch `pilotproxy-fixed-word` (kotekan#1995):
`DtvRelaySender` sends the keep bits of a node's pilots, and `DtvRelayReceiver` writes the gate
that `N2Accumulate` reads (Section 4.2). `config/chord/dtv.j2` wires both under `dtv_gate` and `dtv_relay`,
which default to false, and `config/chime/dtv.j2` does the same in kotekan#2048, which is stacked on that
branch. `pilotproxy.relay` is the Python model of the protocol. The detector
runs in every Pathfinder X-engine node; without `dtv_relay` only the pilot bin is masked. Under fine
decision v3 the detector makes no decision itself and publishes the statistic that the pilot node
decides (Section 1). On `develop` it runs detect only on the CHIME upgrade. Its first Pathfinder run was in
November 2026.

**What must be measured first** (Section 6). Each item needs the production X-engine at full load,
which the collaborations operate:
- the lag from a frame's write on a sibling to the arrival of its bit, its spread, and the skew
  between nodes;
- multicast on the X-engine switch for the groups of all channels (one group crossed it on the
  Pathfinder on 14 December 2026);
- the correlation-buffer occupancy in normal operation.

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
- Under fine decision v3 (kotekan#1924, merged 2026-11-23), the statistic `dtv_stat`, uint64
  `[1, F, 2]`, one row `[n_peak, d_rho]` per local frequency and frame, with `(0, 2^64 - 1)` for a
  row the detector did not test. The detector then makes no decision: it leaves `dtv_mask` at 0
  and `dtv_fine_support` at `(-1, -1)`, and each consumer applies its own word with
  `pilotproxy_v3_keep` (PilotProxy `cuda/pilotproxy_decision.h`). `dtv_stat` is the relay's only
  input (Section 3.2), and its untested row gives no decision.
- The binding a pilot node needs: the `coarse_freq` attribute of the `dtv_stat` product names
  the frequency of each row, and the startup log names each bound pilot.
- A REST switch, `/dtv_mask_enabled`, applied from a given time, and `frac_dtv_mask_enabled` in
  the visibility files, the share of each frame with the mask on.
- The recv node writes the detector products in files of 448 frames, about 20 minutes. Each frame is
  one NUMA half's window of about 43 s, named by `frame_metadata`.
- A detector for the CHIME upgrade geometry (`config/chime/dtv.j2`, 16384 samples, K = 128),
  detect only, with no visibility or weight consumer.

**What exists** on the kotekan branch `pilotproxy-fixed-word` (kotekan#1995):
- `DtvRfiMask` in gate mode (`out_dtv_gate_buf`): it writes its decision as the `dtv_gate` frame,
  one uint8 per (sub-integration, local bin), 1 to keep and 0 to skip, and leaves the RFI mask
  unchanged.
- The `in_dtv_gate_buf` input of `N2Accumulate`, which skips a pair of frames at a bin when either
  frame's gate byte is 0.
- `DtvRelaySender` and `DtvRelayReceiver`, the relay of this guide. The receiver sits between
  `DtvRfiMask` and `N2Accumulate` and clears the gate byte of every bin it rejects.
- The options `dtv_gate` and `dtv_relay` of `config/chord/dtv.j2`, both false by default. The same options of
  `config/chime/dtv.j2` are in kotekan#2048, which is stacked on this branch.

**What does not exist.**
- A count in the N2 metadata and vis files of the samples the DTV gate skipped, or of those masked
  under each relay code (Section 3.9). Both are in metrics only.
- A metric for Pathfinder packet drops when the capture has no prefetched frame (a TODO at
  `lib/dpdk/crs16BoardCaptureWorker.hpp:418` on `develop`).
- A masked deployment. The detector has run with the mask switched on and off on three Pathfinder
  nodes, and the relay in shadow mode between two of them (14 December 2026). Each CHIME word is fixed from the instrument and the forecast (PilotProxy
  `docs/FIXED_WORD.md`), and runs with them start detect-only.

"Node" below means one GPU pipeline: its own capture, voltage ring, correlators, accumulator and
DTV input. A Pathfinder host runs two, one per NUMA half, in one process. A CHIME upgrade host
also runs two, one per NUMA domain, each with its own GPU and detector (`config/chime/chime_upgrade_2numa.j2`
with `config/chime/dtv.j2`). The node whose detector decides channel `c` is `c`'s **pilot node**;
every other node holding bins of `c` is a **sibling** for `c`. On the Pathfinder every node is a
sibling for most channels.

## 2. The problem

A DTV allocation is 6 MHz: 15 or 16 CHIME bins at 390.625 kHz, 30 or 31 Pathfinder bins at
195.3125 kHz, counted by bin center. With the bin at each edge, which straddles two channels, it touches
16 or 17 and 31 or 32 (membership rule in Section 3.1). The F-engine corner turn scatters an allocation's
bins over many nodes, and only one node holds the pilot.

- **CHORD Pathfinder.** 8 hosts, 2 pipelines each, 464 local frequencies per pipeline
  (`num_local_freq` in `config/chord/telescope.j2` on `develop`). Frequencies are placed as `freq_id = min + index*128 + stream_id`
  (`lib/utils/CHORDTelescope.cpp:627-636`). The capture writes local bin `stream_id/16 + 8*bin`
  (`crs16BoardCaptureWorker.hpp:459`) and keeps one receipt bit per `stream_id/16` (`:434`), so
  each pipeline holds one stream from every block of 16 consecutive stream IDs. Checked for
  channels 14 to 36 with `min_science_freq_id` 768: every channel, including the seven with 30
  bins by center (15, 18, 22, 26, 29, 33, 36), contains a full aligned block of 16 stream IDs, so
  every channel reaches all 16 pipelines. **A pilot has 15 siblings**, one of them the other NUMA half
  of its own host. Every pipeline holds bins of every bound channel (up to 23).
- **CHIME upgraded X-engine** (the engine the 41.94 ms detector frame targets). 16 local
  frequencies per pipeline, 1024 global (`chime_upgrade_n2.j2:33-37`), two pipelines per host, one
  per NUMA domain and GPU (`chime_upgrade_2numa.j2:5-8`); *Inference*: 64 pipelines on 32 hosts. The frequency map comes from coco at run time
  (`:76-79`) and is not in the repository. A channel lands on 1 or 2 pipelines under a contiguous
  map and on up to 17 under a 64-way strided one (16 to 17 for every channel 14 to 37). The pilot
  bins of channels 15, 18, 26, 29 and 32 lie on the edge with the channel below
  (`msg.bin_channels`), so on the CHIME upgrade those bins take two channels' decisions.
- **CHIME present engine, for illustration only.** It integrates 12,288 samples, not aligned with
  the detector frame, so it cannot carry the mask. Its live map (Sept 2026, 159 hosts of 4 bins,
  from `coco baseband-status`) shows the scatter. Hosts per channel, 14 to 36:
  15, 13, 11, 4, 4, 12, 14, 12, 9, 13, 0, 13, 10, 16, 9, 11, 1, 12, 15, 14, 12, 15, 13.
  A fully live channel spans 9 to 16 hosts (channel 27: 16 bins on 16 hosts; 28: 15 on 9).
  The pilots of channels 19, 20, 24, 30, 31 and 34 sit on no live host.

## 3. Fixed by the design: the contract

Everything in this section is fixed. Values the architects set are named parameters, each with
the constraint it must meet (Section 3.10). "The relay layer" means whatever carries packets from a
pilot node to its siblings: one UDP multicast group per channel, or a unicast fan-out list (Section
4.1). It forwards packets and nothing else. The **receiver** on each node owns acceptance (3.4) and
release (3.5).

### 3.1 Identifiers

- **Frame.** A frame is named by the FPGA sequence number `s` of its first sample, always a
  multiple of the frame length `N_f`: 16384 samples at 2.56 us on the CHIME upgrade
  (`chime_upgrade_n2.j2:39-41`) and 8192 at 5.12 us on the Pathfinder (`chord_pathfinder.j2:31`),
  so `T_f = 41.94304 ms` on both. Boundaries are cluster-wide: on the Pathfinder
  `start_seq = future_seq - (future_seq % time_samples_per_frame)`
  (`crs16BoardCaptureWorker.hpp:308-309`); on the CHIME upgrade `alignment: 3*samples_per_data_set`
  (`chime_upgrade_2numa.j2:369`) gives one shared edge for every port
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
  (`cudaPilotProxyDetector.cpp:339-342` on `develop`). It is **not** `receiver_channel_id`, which is
  the pilot bin's `coarse_freq` ID (`:972`).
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
  membership from its own `coarse_freq` list, and the multicast groups it joins follow from it.
- **Relayed set.** The relayed channels are the bundle's channels of status `calibrated`, without the
  channels masked through `P`. The control channel 37 is in the set when the control is masked
  (`mask_control`; Kotekan's `relay_mask_control`, set from the same `dtv_mask_control` switch as
  `DtvRfiMask`'s `mask_control`) and is then treated exactly like a `calibrated` channel: its pilot's
  keep bit is relayed at its word, its sister bins are gated, and its pilot bin in `P` masks it
  outright. When the control is not masked it is bound but not relayed: its bins are `NOT_RELAYED`
  and recorded ungated. Every node derives the set from the bundle, `P` and `mask_control`, so it is
  the same on every node. A channel outside the set is `NOT_RELAYED`: its
  bins keep the existing RFI mask and any static frequency excision, unchanged. Before a run, a
  preflight check of the bundle and `P` against every node's `coarse_freq` list names each relayed
  channel whose pilot bin no node holds, and the operators take it out of the bundle
  (`NOT_RELAYED`) or put its pilot in `P` (`MASKED`). During a run, a relayed channel with no packets
  is masked `LINK_DOWN` on every sibling, with an alarm after 1 s.
- **Permanent list.** `P` is a deployment input, the same list of `coarse_freq` IDs on every node.
  A bin in `P` is `MASKED` and rejected on every node, whatever its channel. A channel whose pilot
  bin is in `P` is **masked outright**: it is left out of the relayed set, and every bin of it is
  `MASKED` and rejected at once, with no packet expected and no alarm. This is how operators mask a
  channel whose word they do not use. The detector has a list of its own, `permanent_mask_freq_ids`,
  and skips a pilot only when that list names it. The Pathfinder and CHIME templates do not set it, so
  with them a `pending_campaign` channel must be left out of the bundle: a bound channel without a word
  stops Kotekan. The detector also stops when its list names a bin it does not hold
  (`cudaPilotProxyDetector.cpp:953-956` at cbe3e5144), so each node's list is `P` restricted to its own
  bins. Given the detector's list (`detector_permanent_freq_ids`), the receiver refuses to start when
  the two disagree; the Kotekan templates do not set it.
- **Pilot binding.** A node sends channel `c` when the bundle profile of `c` has status
  `calibrated` (or is the control under `mask_control`), its `receiver_channel_id` is one of the
  node's `coarse_freq` and is not in `P`, and `c` is relayed. This is the detector's binding at its
  first frame (`:951-981`), so the pilot node reads the `dtv_stat` row at that local index. Without
  `mask_control` the control channel 37 is bound but not relayed.
- **Bundle hash.** The first 8 bytes, read big-endian, of SHA-256 over `pilot_profiles.json`
  followed by `weights.bin`, exactly as installed in the runtime bundle directory the detector
  reads (`dtv_chord.j2:56-57`). Every node receives the expected value as a deployment input
  (`relay_bundle_hash`), whether or not it runs a detector. Every relay stage hashes its installed
  bundle at startup and stops if the result differs. Every packet carries the hash, and a receiver
  refuses a packet with another one. The hash covers the fixed words, so every node agrees on the
  word that made each bit.
- **No publisher identity.** A packet names no node and no session. The epoch and the bundle hash
  are its only identity checks. A restarted pilot's packets are ordinary packets.
- **Changing the relayed set or the bundle.** Both change only by a cluster-wide restart, like an
  epoch change, with every node given the new inputs together. While nodes disagree on the bundle,
  their packets are refused, the channel is masked `LINK_DOWN`, and no frame is kept.

### 3.2 The packet

One packet type. The pilot node sends one packet per bound channel per frame, whatever the decision.

**Decision at the pilot node.** The node decides its pilot's `dtv_stat` row `[n_peak, d_rho]` at the
word `u` of the channel in its bundle: `power_limit_multiplier_q16` where a bundle carries one, else
`cfar_multiplier_q16`, as `DtvRfiMask` takes it. `pilotproxy_v3_keep(n_peak, d_rho, u)` (PilotProxy
`cuda/pilotproxy_decision.h`) returns 1 (keep) or 0 (flag: DTV present). It returns -1 for
`d_rho = 0`, which has no decision. The untested row `(0, 2^64 - 1)` also has no decision: the
detector did not test that frame. A bundle with a bound channel of fine decision v1 or v2 is
refused at startup, since its detector publishes no statistic. This is the decision of the
dissertation.

**Reference encoding, version 3.** 32 bytes, big-endian, one packet per UDP datagram. The relay
layer forwards each packet verbatim. The architects may replace this encoding, but only with one
published, versioned schema per instrument that every node uses.

| offset | size | field |
|---|---|---|
| 0 | 2 | magic `0x4D52` |
| 2 | 1 | version = 3 |
| 3 | 1 | instrument: 1 CHIME upgrade, 2 CHORD Pathfinder |
| 4 | 1 | `c` (`physical_channel`), 14 to 37 |
| 5 | 1 | bits 0-1: the decision of frame `s`; bits 2-3: the decision of frame `s - N_f`; bits 4-7: 0 |
| 6 | 2 | 0 |
| 8 | 8 | epoch, int64 ns |
| 16 | 8 | `s`, uint64, the frame, `s mod N_f = 0` |
| 24 | 8 | bundle hash |

A decision is two bits: 0 none (the packet claims nothing for that frame), 1 no decision (the
detector did not test the frame, or `d_rho = 0`), 2 flag, 3 keep. A pilot node's first packet after
it starts carries none for `s - N_f`. A pilot node that skips a frame sends no packet for it, and its
next packet carries none for it: its siblings mask the frame `GAP` when that packet arrives, or earlier
by the timeout or the end of the queue.

### 3.3 Clocks

- **Frame clock.** A receiver counts frames on the GPU's writes into the correlation buffer, its
  queue. Each write starts that frame's wait. The link-down count `K` and the horizon `F` are in
  frames of this clock. The writes keep coming whatever the network does, because the GPU never
  waits for a decision (Section 3.5).
- **Timeout clock.** The per-frame timeout runs on the host's monotonic clock, in frame periods
  after the frame's write.
- **Wall-clock time.** No rule uses wall-clock time. It stamps logs.

### 3.4 Acceptance

A packet is **accepted** only if it passes every check below; otherwise it is **refused**, counted
by reason, and changes nothing.

1. **Format.** Magic, version, instrument and length are known and consistent, `c` is 14 to 37,
   the reserved bits are 0, and `s mod N_f = 0`.
2. **Epoch and instrument.** They equal the node's own.
3. **Bundle hash.** It equals the node's deployment input.
4. **Channel.** `c` is a relayed channel with local bins.
5. **Frame.** `s` is at most `F` frames past the newest frame the node has written.

A packet refused by check 5 names a frame the node cannot yet hold: a wrong frame number, or a
pilot clock more than `F` frames ahead. It does not end link-down. The checks establish that a
packet names a frame of this acquisition; they cannot establish that the pilot's detector frame
starts on the same sample as the sibling's. A detector frame shifted by whole samples gives
packets that pass every check, so the alignment is checked once, from recorded data (P1).

### 3.5 Receiver rules

- **The queue.** The receiver is the queue of `C` slots between the GPU correlator and
  `N2Accumulate`. The GPU writes one frame per period into it, and the accumulator consumes the
  oldest frame in order. A frame leaves once every relayed channel with local bins is resolved for
  it. Each channel is resolved on its own, by the first of the rules below that applies.
- **Keep, flag, no decision.** An accepted packet resolves each frame it carries a decision for:
  keep as `KEPT`, flag as `DTV`, no decision as `UNDECIDED`. A decision for a frame not yet written
  waits for the write. Only the first decision for a frame is used.
- **Gap.** When a packet for frame `s` arrives, every queued frame at or before `s - 2N_f` that has
  no decision for the channel is masked `GAP` at once: the packets that carry it have passed. A
  decision of none for `s - N_f` masks that frame the same way. A frame written after a packet for a
  frame two or more ahead of it is masked at its write. The gap rule acts before the timeout, so a
  frame can be masked while a delayed repeat of its decision is still on its way.
- **Timeout.** A frame with no decision for the channel 2 frame periods after its write is masked
  `TIMEOUT`.
- **Service time.** Every rule takes the time at which the receiver services an event. The
  frame-clocked thread masks a frame whose deadline (its write plus the timeout) is at or before
  the time of its poll. A packet serviced before that poll resolves the frame even if it arrived
  after the deadline: the frame is still held and the decision is the pilot's own. A packet
  serviced after it finds the frame masked and is counted late. The stage polls about once a
  millisecond; the record gives each frame's first arrival, release and deadline.
- **End of queue.** When a write leaves `C - spare - 1` frames waiting, the oldest leaves with its
  waiting channels masked `QUEUE_END`. The GPU needs `spare` slots for its next write and
  `N2Accumulate` may hold one frame for its pair, so the GPU never waits. A frame released and not
  yet consumed does not count as waiting. On the CHIME upgrade (`C = 4`) a frame waits one write.
  The stage and the model clock this rule differently. The stage counts the correlation frames
  whose gate it has not written (`DtvRelayReceiver::room_needed`) and checks on every pass of its
  loop, about once a millisecond. It writes frame `f` into its queue when the local gate frame `f`
  arrives, which trails the correlator. The model (`pilotproxy.relay.receiver`, and `pilotproxy.analysis.replay_reference` through
  it) counts its own queue and checks at its own write. At `C = 4`, when correlation frames `f`
  and `f + 1` are already full as gate frame `f` arrives, the stage releases `f` masked
  `QUEUE_END` at its write, and the model waits for the next write and keeps `f` if its bit comes
  first. A P3 replay on the CHIME upgrade can show these frames as differences. At `C = 24` the
  rule leaves 22 frames and this does not happen.
- **Link-down.** After `K` consecutive writes with no accepted packet of the channel, the channel is
  in link-down. Link-down masks nothing early: every frame still waits as long as any other, and a
  frame masked by the timeout or the end of the queue while its channel is in link-down is counted
  `LINK_DOWN`. Any
  accepted packet of the channel ends link-down at once. An alarm is raised once a channel has been
  in link-down for 1 s.
- **Masked is final.** A frame once masked stays masked, even when a late or reordered packet
  brings its bit. The late decision is counted.
- **Epoch change.** On an F-engine resync the queued frames leave, with their waiting channels
  masked `EPOCH`; a channel already resolved keeps its code. The receiver's state clears.
- **Operator switch.** A frame keeps the mode in effect at its start: the switch applies from the
  first frame whose start time is at or after `valid_at_time_ns`. A frame written while off passes
  every relayed bin with code `OFF` and no reject bit. A frame written while on waits for its
  decision or a rule even after the switch goes off, so no frame is kept because of the switch.
  Packets are processed in either mode: a decision accepted while off, for a frame not yet written,
  is used when that frame is written while on. The stage and the model do the same.
- **Threads.** The network thread receives and applies packets. The frame-clocked thread writes
  frames and runs the timeouts. They share the queue under a lock, so a slow network never delays a
  write.
- **Frame identity.** A write, and the local feed of the pilot node's own decisions, refuse a
  `seq` that is not a multiple of `N_f`, as check 1 of Section 3.4 refuses it on the wire.
- **Copy and release at the pilot node.** The pilot node copies each `dtv_stat` frame and releases
  it at once. Nothing may hold a `host_dtv_stat_buffer` frame, which is `host_side_buffer_depth` = 24
  frames deep on the Pathfinder (`config/chord/dtv.j2:34-40` at cbe3e5144), while it
  waits on the network. The send is non-blocking: a packet that does not fit the socket buffer is
  dropped and the gap rule handles it. The packet also goes to the node's own receiver through a
  local feed, so the pilot node's bins of `c` are treated exactly as on a sibling.
- **No deadlock** (*Inference*; on the telescope the relay has run only in shadow mode, between two
  Pathfinder nodes). The detector and the correlators sit upstream of the
  queue, and no stage waits on another node. A pilot's late decision costs its siblings frames, not
  time.
- **Keep bit.** A bin's keep bit is `g = not(id in P) and (code = KEPT)`, or 1 under the operator's
  pass setting. `id` is the bin's `coarse_freq`. A bin that straddles two channels takes the
  decisions of both, and its keep bit is the AND of the two. Its code is that of the first channel
  that rejects it, or of the lower channel when both keep.
- **Counters.** The receiver counts releases by code and channel, refused packets by reason, and
  late decisions.

### 3.6 Timing

A frame waits for its bit until the timeout, 2 frame periods after its write, or the end of the
queue, whichever comes first. On the CHIME upgrade (`C = 4`) the end of the queue comes first, one
frame period after the write, so the timeout never acts while the GPU writes. On the Pathfinder
(`C = 24`) the timeout acts. This wait never stalls the correlator, and the lag from a write to its
bit, 5 ms median and 8 ms at p99.9 on loopback (P3 dry run, 2026-12-09), is well inside one frame.
The receiver counts a frame masked without a DTV decision under its own code, never as `DTV`
(Section 3.5). `N2Accumulate` does not tell its samples from those of a DTV mask (Section 3.9).

The single-node rule, that everything for frame `n` is done before frame `n+1` is ready, still binds
the pilot's detector: it decides frame `n` before frame `n+1` is ready, so its
own bins and its sent decision are never late on its account. The relay extends the wait, as
above, for bins that depend on another node's pilot.

### 3.7 Codes

Every code is assigned by the receiver at release. No code may be encoded as a decision value: at
cbe3e5144 a `dtv_buf` byte of 1 masks and any byte other than 0 or 1 stops
`DtvRfiMask` with a fatal error (`DtvRfiMask.cpp:342-343`), and the 1-bit RFI mask cannot say
"invalid".

| code | value | assigned when | reject bit |
|---|---|---|---|
| (never written) | 0 | reserved | |
| `NOT_RELAYED` | 1 | the bin is in no relayed channel (at once) | never |
| `KEPT` | 2 | the keep bit arrived | no |
| `DTV` | 3 | the flag arrived | yes |
| `UNDECIDED` | 4 | the pilot sent no decision | yes |
| `GAP` | 5 | the packets that carry the frame have passed | yes |
| `TIMEOUT` | 6 | no decision 2 frame periods after the write | yes |
| `QUEUE_END` | 7 | the GPU needed the frame's slot | yes |
| `LINK_DOWN` | 8 | the channel was in link-down | yes |
| `EPOCH` | 9 | the epoch changed while the frame waited | yes |
| `OFF` | 10 | the operator switch is off | no |
| `MASKED` | 11 | the bin is in `P`, or its channel's pilot bin is (at once) | yes |

**The gate byte and the code.** The (B) DTV input of `N2Accumulate`, `in_dtv_gate_buf`, is the
`dtv_gate` frame: one uint8 per (sub-integration, local bin), 1 to keep the bin and 0 to skip it.
`DtvRfiMask` writes the local gate from the node's own decisions. `DtvRelayReceiver` copies it and
writes 0 at every bin whose code has the reject bit; under `relay_mode: shadow` it copies the local
gate unchanged and runs its rules whatever `/dtv_mask_enabled` says (Section 3.9). The codes do
not reach `N2Accumulate`. The receiver counts them by channel
(`kotekan_dtvrelayreceiver_released_total`; decisions used after their frame's deadline in
`kotekan_dtvrelayreceiver_overdue_decisions_total`, record files dropped, renamed or not written in
`kotekan_dtvrelayreceiver_record_errors_total{reason}`) and, with `record_dir` set, writes them to its record
file, one uint8 per (frame, local bin): bits 0 to 3 hold the code value above, bit 7 is the reject
bit, and bits 4 to 6 are 0 (`pilotproxy.analysis.records`).

### 3.8 Failure modes and declared responses

| failure | response |
|---|---|
| one lost packet | the next packet carries the frame. Where the wait is one frame (CHIME upgrade) it comes after the frame has left, unless the sibling writes later than the pilot: the frame is masked `QUEUE_END`. Where the wait is 2 frames (Pathfinder): no loss |
| two consecutive lost packets | one frame wait: both frames masked `QUEUE_END`. 2-frame wait: the frame both carried is masked, `TIMEOUT` at 2 frames or `GAP` when the next packet arrives first |
| packets reordered | no loss while a frame's own packet, or the next one, arrives within the wait. Otherwise the frame is masked |
| pilot alive but late by more than the wait | its frames are masked `QUEUE_END` or `TIMEOUT`. Its packets still arrive, so the channel never enters link-down, and frames whose bits arrive in time are kept |
| pilot stalls, then sends its backlog | frames whose bits arrive within the wait are kept; the rest are masked at the end of the wait (`LINK_DOWN` after `K` silent writes); the first packet of the backlog ends link-down |
| pilot node down, or relay layer down | every frame of the channel masked at the end of its wait, counted `LINK_DOWN` after `K` frames, an alarm after 1 s. Each channel's bins on its own pilot node are unaffected (local feed) |
| sibling restarted | its queue starts empty; it refuses packets until its first write |
| detector did not test a frame | the packet says no decision: `UNDECIDED`, masked at once |
| duplicate packet | the first decision for a frame is used |
| wrong frame number | a frame more than `F` ahead is refused. Within `F`, the packet decides the frame it names (*Inference*: a pilot reads `s` from the frame's own metadata) |
| bundle hash differs | refused; the channel enters link-down and no frame is kept |
| frequency map change mid-run | the detector stops with a fatal error on a `coarse_freq` change (`cudaPilotProxyDetector.cpp:644-647`), as does `N2Accumulate` (`N2Accumulate.cpp:517-521`). The affected nodes restart |
| host wall-clock step | no effect: the timeout uses the monotonic clock |
| F-engine resync | cluster-wide. Every node restarts and reads the new epoch. Packets of the old epoch are refused, and the queued frames leave masked `EPOCH` |
| receiver stage fails | stop the pipeline with an error, never stall it. `N2Accumulate` waits on each input with no timeout (`N2Accumulate.cpp:370-421`), so the receiver never holds a frame once `C - spare - 1` frames wait (the end-of-queue rule masks it out), and an error in the stage stops Kotekan (`FATAL_ERROR`, or an exception that ends the process) for the service daemon to restart. Nothing stops a receiver thread that hangs without an error |
| metadata mismatch into the consumer | fatal, as today (`N2Accumulate.cpp:435-536`). The stage copies the frame's metadata from the local gate frame, so this is a receiver bug |

### 3.9 What "mask" means, and where it is counted

For a local bin `f` of channel `c`, a gate byte of 0 for either frame of an even/odd pair skips
that pair at `f` (`N2Accumulate`, `in_dtv_gate_buf`): it adds nothing to the visibilities, the
variance or the valid count, in either variance mode. A keep leaves the existing RFI mask unchanged.
The mask covers every local bin of `c` on every node. A `NOT_RELAYED` bin is bit-identical to a run
without the relay. A frame masked under any other relay code is skipped in the same way.

The whole pair is skipped, not one frame, because of `variance_mode: CHIMEv1` (the CHIME upgrade N2
config, `chime_upgrade_n2.j2:1062`). That mode accumulates `|C_odd - C_even|^2` on the raw sums
(`N2Accumulate.cpp:997-1001`) and subtracts a bias `|V|^2 * sum (n_odd - n_even)^2` at output
(`N2Accumulate.cpp:1251-1262`). Zeroing one frame of a pair puts the other frame's whole sum, signal
included, into the variance, and the bias subtraction removes that signal only on average, so the
weight comes out noisy and often negative. Simulated at the upgrade's geometry (autocorrelation, 238
frames of 16384 samples; the log is not in this repository): one half-masked pair in the accumulation gives a median weight 0.65 of the true weight with 18% of
weights negative; five give 0.29 and 34%; twenty give 0.12 and 41%. `EvenOddPosDef` stays at a
median of 1.00 to 1.01 with none negative in every case. The second-stage frame mask skips pairs the
same way. Under (A), a `DtvRfiMask` clear of one frame would feed the CHIMEv1 variance the same
half-masked pair.

**Accounting.**
- **RFI counts stay SK-only.** `RfiMaskSum` is untouched. The samples a gate skip removes are left
  out of `n_rfi_only_fpga_ticks` (`N2Accumulate.cpp:1480-1481` on kotekan#1995 at 00c371bf1). A pair the RFI frame mask also
  skips counts as RFI. Packet loss stays in `n_pl_fpga_ticks`.
- **What is recorded.** Per frequency, the share of ticks the gate skipped, in the metric
  `kotekan_N2accumulate_frac_flagged_fpga_ticks_dtv`, and the share of skipped frames in
  `kotekan_N2accumulate_skipped_frames{reason="dtv"}`. The N2 metadata and the vis files carry
  `n_dtv_mask_enabled_fpga_ticks`, the ticks with the mask switched on. The receiver counts releases
  by code and channel (Section 3.5).
- **What is not recorded.** The gate byte does not tell a `DTV` reject from another relay code, so
  `N2Accumulate` cannot count them apart, and the skipped count is not in the N2 metadata or the vis
  files. A data product therefore cannot tell a relay-masked frame from a DTV mask; only the
  receiver's metrics can. Carrying the counts into the files means a field per frequency in the N2
  frame metadata (`lib/utils/N2FrameView.hpp`), in `N2Metadata`'s serialized format across
  `bufferSend` (both ends change together), and in the vis files of `hdf5N2Write` on the recv node.
  The recv-node writer and the archive belong to other teams, so the names and layout are theirs.
- **Under (B), `/dtv_mask_enabled` is the on switch.** `DtvRfiMask` is wired in gate mode: it
  writes its decision to the local gate and leaves the RFI mask unchanged, so the correlators read
  the SK mask (`rfi_RFImask`) and the pilot bin is masked once, at accumulation, and not booked as
  RFI. `DtvRfiMask` and `DtvRelayReceiver` subscribe to the switch, and a POST applies on both from
  the first frame whose start time is at or after its `valid_at_time_ns`. A frame that starts
  while it is off has every local gate byte 1, and the receiver passes its local gate unchanged. Under `relay_mode: shadow` the receiver
  changes no gate, so it does not follow the switch: it runs its rules and records its codes with
  the switch on or off. `DtvRelaySender` sends its decisions whatever the switch. The pilot
  node's own bins of `c`, the pilot bin included, get their decision through the local feed into
  the DTV input.

### 3.10 Parameters and their constraints

| parameter | meaning | constraint | recommended |
|---|---|---|---|
| `C` | slots of the queue: the correlation buffer and every `N2Accumulate` input | the configured depth | 4 on the CHIME upgrade (`gpu_buffer_depth`); 24 on the Pathfinder |
| spare | slots the GPU needs free for its next write | `1 ≤ spare ≤ C - 3` | 1 |
| timeout | frame periods after a write before an undecided frame is masked | `timeout ≥ 0`; 0 is off | 2 |
| `K` | consecutive writes with no packet before link-down | `K ≥ 2`, so that two lost packets never start it | 3 |
| `F` | frames past the newest written frame a packet may name | `F ≥ 0` | 2 |
| alarm | link-down time before the alarm | `alarm > 0` | 1 s |

## 4. Architects' choices

### 4.1 The relay layer: multicast or a fan-out list

The pilot node sends straight to its siblings, with no broker. Under either choice, each receiver
applies the acceptance rules itself (Section 3.4).
- **Multicast** (recommended). One group per relayed channel, on one UDP port. Every node that holds
  bins of the channel, except the pilot node, joins the group, and the pilot node sends each packet once. The switch
  replicates it, so the pilot's cost does not grow with the number of siblings. It needs IP
  multicast with IGMP snooping on the X-engine switch. Linux allows 20 group memberships per socket
  by default (`net.ipv4.igmp_max_memberships`), and a Pathfinder pipeline holds bins of all 23
  relayed channels, so the stage opens one socket per 20 groups, or the hosts raise the limit.
- **Unicast fan-out list.** Where the switch carries no multicast, the pilot node sends each packet
  to every node that holds bins of the channel, taken from the frequency map. The receiver is the
  same. The pilot's sends grow with the number of siblings: 15 per packet on the Pathfinder. A
  unicast port is bound by one receiver only, since two would each get part of the packets; a
  second receiver on the port stops. The stages take it as `relay_multicast: false` and
  `relay_fanout`, which `config/chord/dtv.j2` and `config/chime/dtv.j2` set from
  `dtv_relay_multicast` and `dtv_relay_fanout`. Both halves of a host take the same port, so
  `dtv_relay_sister_freq_ids` must then keep a host's relayed bins in one half.

Neither choice has a single point of failure beyond the switch itself. Where losses call for it, the
pilot node can send each packet twice, on two paths; receivers use the first decision for each frame.

**Precedents.** `rfiBroadcast` sends UDP to an external host (`lib/stages/rfiBroadcast.hpp:3`).
`N2Accumulate` has no other cross-host input. The bad-feed mask it consumes is generated
locally on each half by `bufferBadInputs` (`chord_pathfinder.j2:967-981`); only an archival copy
crosses hosts, to the recv node, through `bufferSend` with `drop_frames: true` (`:1575-1599`). The
relay's DTV input is the first cross-host input, though its writer is local.

### 4.2 Where the mask is applied

Both options act before visibility accumulation and give the same sums and counts if built as in
Section 3.9. (B) is implemented on the Kotekan branch `pilotproxy-fixed-word` (kotekan#1995); (A) is not.

**(B) Accumulation: recommended.** The design fixes the following.
- **Input.** The input `in_dtv_gate_buf` of `N2Accumulate`, consumed 1:1 with the correlation
  frames like the RFI frame mask (`N2Accumulate.cpp:122,257-259`).
- **Type.** uint8 `[Tc, F]`, with dimension scalings `[sub_integration_ntime, 1]`.
  `Tc = samples_per_data_set / sub_integration_ntime` is 1 on both instruments
  (`chord_pathfinder.j2:31,36`; `chime_upgrade_n2.j2:39,850`). Each element is the gate byte
  of Section 3.7, 1 to keep and 0 to skip.
- **Metadata.** `fpga_seq_num`, `coarse_freq` and `time_downsampling_fpga` equal those of the
  correlation frame, and the period equals `sub_integration_ntime`. These are checked like the
  other five streams (`:435-521`), and frames must be consecutive (`:531-536`).
- **Action** per (frame, `f`), from the gate byte (Section 3.7):
  - 1 (`KEPT`, `NOT_RELAYED` and `OFF`): no change;
  - 0 (every code with the reject bit): the frame's even/odd pair is skipped at `f`. It adds
    nothing to the visibilities, the variance or the valid count. Its received ticks are left out
    of `n_rfi_only_fpga_ticks` and reported in the metric
    `kotekan_N2accumulate_frac_flagged_fpga_ticks_dtv`; the release counts by code are the
    receiver's (Section 3.7).
- **The existing frame mask is not a substitute.** It drops the whole *pair* of frames it
  accumulates together and books the loss as RFI (`N2Accumulate.cpp:645-683`).
- **`/dtv_mask_enabled` is the on switch** of `DtvRfiMask` and of the receiver under
  `relay_mode: apply` (Section 3.9). On the CHIME upgrade its path is
  `/updatable_config/dtv_mask_enabled`.
- **Depth.** The correlation buffer is the receiver's queue (Section 3.5), and the gate buffers
  have the same depth `C`.
  - Pathfinder: 24 (`chord_pathfinder.j2:482-485,505-508,524-527,544-552,573-578,599-602`); the
    bad-feed mask is 48 (`:259,275-278,287-290`).
  - CHIME upgrade: its five inputs (`chime_upgrade_n2.j2:663-665,870-872,881-883,892-894,900-902`)
    are sized by `gpu_buffer_depth` = 4. That value must stay 4: "this must be 4 since
    cudaTranspose2048_chime.cpp hard-codes" the ring size (`:46-48`), and it also sizes every GPU
    ring and `cudaProcess` depth (for example `:165`, `:363-380`, `:914`). The receiver works within
    those 4 frames. A longer timeout would need the accumulator's inputs to take their own depth
    parameter.

(B) holds partial visibilities, keeps relay faults off the GPU path, and runs in the one stage
that both instruments share.

**(A) Correlator input, for reference.** The mask goes in through `DtvRfiMask` with a validity
branch.
- The receiver writes `dtv_buf`, and the adapter must branch on validity.
- A per-(frame, frequency) validity path into `N2Accumulate` and the output counts is also needed.
- `RfiMaskSum` must stay on the SK mask (Section 3.9).
- It holds voltage, and a relay fault stalls the whole GPU pipeline up to the timeout.
- The combined mask for frame `n` must exist before `n` is correlated, and must reach every
  consumer of the RFI mask, or visibilities and counts will disagree:
  - *Pathfinder.* Both correlators read the mask ring: the counts correlator at
    `chord_pathfinder.j2:1361-1365`, and in the test config at `n2k_chord.j2:116-137`.
  - *CHIME upgrade.* **Not wired.** `DtvRfiMask` takes the CHIME geometry on `develop`
    (`num_times` 16384, mask `[16, F, 128]`, `DtvRfiMask.cpp:213-214,247`). The
    correlator reads `host_xposed_voltage_ringbuffer` after a transpose and the mask ring (`chime_upgrade_n2.j2:918`),
    and the counts come from a CPU stage, `lostSamplesToN2Counts`, reading
    `host_rfi_RFImask_buffer` (`:935-948`). The merged mask must feed both.

| held per pipeline | (A) voltage | (B) partial visibilities |
|---|---|---|
| Pathfinder (sizes and host frames on `develop`) | 464 MiB/frame; 4 ring + 1650 host frames exist | 33 MiB/frame; the correlation buffer and its co-inputs are 24 frames (783 MiB), the bad-feed mask 48 (`chord_pathfinder.j2:259,482-485,505-508,524-527,544-552,573-578,599-602`) |
| CHIME upgrade | 512 MiB/frame; 4 ring frames; host voltage 816 frames (`:42,150-162`) | 258 MiB/frame; the correlation buffer and its co-inputs are 4 frames, sized by `gpu_buffer_depth` (`:663-665,870-872,881-883,892-894,900-902`), which must stay 4 |

Memory is not the deciding cost on the CHIME upgrade. Its host voltage buffers are 16 buffers of
816 frames of 32 MiB, about 408 GiB (`chime_upgrade_n2.j2:42,150-162`). Should the measured lag
need a longer timeout, deepening the correlation buffer by 20 frames, from 4 to 24, costs 5.0 GiB,
about 1.2% of that; the co-inputs are much smaller.

*Recommendation:* **(B) on both instruments.**
- On the Pathfinder it needs no new memory.
- On the CHIME upgrade, (B) works within the 4-slot queue. (A) would instead need the merged mask
  fed to two consumers, and would put relay faults on the GPU path.
- Under (A) on the Pathfinder, all 16 correlators would also run at the pace of the slowest of up
  to 23 pilot paths.

### 4.3 Lag and queue depth

A frame's bit is kept when it arrives within the timeout of the frame's write on the sibling. The
lag is `λ = skew + L + J`:
- `L`: from the frame's arrival in the pilot's ring, when its detector can start, to receipt at the
  sibling. It includes the detector's stage latency, the decision, the send and the network.
- `J`: the spread of `L`.
- `skew`: how much later the pilot node writes frame `s` than the sibling does. A persistent skew
  uses up that much of the timeout permanently.

**Queue depth.** With `C` slots and one spare for the GPU's next write, `C - 1` frames can be full.
`N2Accumulate` sums frames in pairs, keeps the previous frame, and releases it only on the next
iteration (`N2Accumulate.cpp:645-654,758-773`), which may take one of them. The waiting frames
therefore have `C - spare - 1` slots, and the oldest leaves at the write that fills them. On the
CHIME upgrade, with `C = 4`, a frame waits one frame period (42 ms). On the Pathfinder, with
`C = 24`, the 2-frame timeout leaves the queue nearly empty.

**One lost packet** costs nothing on the Pathfinder when `λ` stays under one frame period, since the
next packet carries the frame and arrives one period later. On the CHIME upgrade the next packet
comes after the frame has left, unless `skew` is negative by more than `L`, so one lost packet costs
its frame. **Two consecutive lost packets** lose the frame they both carried, and on the CHIME
upgrade the frame after it.

### 4.4 Timeout

The timeout sets how long a frame may wait. A longer one keeps more late bits but needs a deeper
queue. A shorter one turns more jitter into masked frames. The share of frames kept is the share of
bits that arrive within the timeout. No rule masks a frame whose bit arrives in time while the
channel's packets keep arriving, so the share kept falls smoothly as the lag grows.

*Recommendation:* 2 frame periods (84 ms) on both instruments, so that the two share one set of
parameters. On the CHIME upgrade's 4-slot queue the end of the queue acts first, after one frame,
so the timeout matters there only when the writes stop. Set it finally from the soak test. If the
measured lag needs a longer wait on the CHIME upgrade, its accumulator's inputs need their own
depth parameter, with `gpu_buffer_depth` kept at 4 (Section 4.2).

### 4.5 Where the receiver runs

Options: a kotekan stage in each pipeline; one daemon per host serving both halves; or a separate
host. A per-host daemon must track two capture clocks that can start frames apart and must never
cross the halves (`chord_pathfinder.j2:269-274`).

*Recommendation:* one receiver stage per pipeline, with its network thread separate from the
frame-clocked thread, as the single producer of that pipeline's DTV input.

## 5. The numbers

| | CHIME upgrade | Pathfinder |
|---|---|---|
| frame | 16384 x 2.56 us = 41.94304 ms | 8192 x 5.12 us = 41.94304 ms |
| bins per DTV channel, by center (touched) | 15 or 16 (16 or 17) | 30 or 31 (31 or 32) |
| pipelines per channel | 1 or 2 (contiguous map) to 17 (strided) | all 16 |
| siblings of a pilot | 0 to 16 | 15 |
| multicast groups per pipeline | up to 23, 4 to 7 under a 64-way strided map | 21 or 22 |
| correlation buffer and co-inputs | 4 frames, sized by `gpu_buffer_depth` (`chime_upgrade_n2.j2:663-665,870-872,881-883,892-894,900-902`) | 24 frames (`chord_pathfinder.j2:573-578`) |
| longest wait for a bit | 1 frame (42 ms), the end of the queue | 2 frames (84 ms), the timeout |

**Packet rate.** 23.8 packets/s per channel. The pilot nodes send 23 x 23.8, about 550 packets/s,
for the whole band. At 32 B plus about 42 B of UDP, IP and Ethernet headers, that is about 41 kB/s
sent. Each pipeline receives at most 550 packets/s, 41 kB/s. Under a fan-out list the Pathfinder's
pilot nodes send 15 times as many, about 8,200 packets/s in all.

## 6. What must be measured before deployment

On the telescope only one lag has been measured, from a frame's write on the sibling to the arrival of
its bit: on 14 December 2026 the decisions of one channel went from one Pathfinder node to another, by
unicast and by multicast. The rest needs the production X-engine running at full load, which the CHIME and CHORD
collaborations operate.
- **Latency and skew.** `L`, from the frame's arrival in the pilot's ring to receipt at the
  sibling, including the detector's stage latency on the target GPUs, and its spread `J`, at full load
  with all pilots publishing. Also the skew between nodes, which depends on how full each node's host
  buffers run, so a decision can reach a sibling frames early or late. This repository has no stage
  latency on the target GPUs. On a laptop GPU with no correlator load, the kernel of core 4.2.0 took
  0.40 ms for one channel and 5.99 ms for 16 in sequence (`docs/evidence/v3_timing_laptop_2026-11-21`).
- **Correlation-buffer occupancy** under (B) in normal operation, and the `N2Accumulate` time per
  frame; under (A), the correlator time per frame `t_corr`.
- **Host-buffer headroom under load.** The occupancy of the buffers in Section 5 in normal
  operation, and the exact frame count before the capture drops packets, traced stage by stage
  (`crs16BoardCaptureWorker.hpp:357-380`, `lib/dpdk/iceBoardShuffle.hpp:652-655`). On the
  Pathfinder this needs the missing drop metric (`crs16BoardCaptureWorker.hpp:363`) first.

- **Multicast.** Whether the X-engine switch uses IGMP snooping and carries the groups of all
  channels, and the group-membership limit on the hosts. One group crossed it on 14 December 2026.

Also to be settled: the CHIME upgrade's coco frequency map.

## 7. Test plan

**Replay test.** One host with file-fed pipelines, as in the existing composed replay: a pilot and
at least one sibling, run under (B).
- The offline reference is computed from the same decisions and codes.
- A file-fed source has no capture loss and blocks under back-pressure. The replay can therefore
  show buffer occupancies, but not the absence of capture loss; that is for the soak.

Run a clean pass, then repeat with each of these:
1. **One packet dropped.** As in Section 3.8: no loss with a 2-frame wait, its frame masked with a
   one-frame wait. Everything else identical to the clean pass.
2. **Two consecutive packets dropped.** As in Section 3.8: one frame masked with a 2-frame wait, two
   with a one-frame wait. Everything else identical.
3. **Packets reordered.** Adjacent packets swapped: with a 2-frame wait, outputs identical to the
   clean pass; with a one-frame wait, each frame whose packet comes after the next write masked.
4. **A duplicate, a wrong epoch, a wrong bundle hash, an `s` off a frame boundary, and an `s` beyond
   `F`.** No change to the output. The duplicate is accepted and changes nothing; each of the
   others is refused once.
5. **The pilot silenced.** Link-down after `K` frames on every sibling, an alarm after 1 s, and
   frames waiting again on the first packet after the silence.
6. **The pilot lagging.** By 1 frame: every frame kept as decided. By more than the timeout: every
   frame `TIMEOUT`, no link-down, and kept again once the lag is back under the timeout.
7. **The pilot stalled for 100 to 300 ms**, then sending its backlog. Frames masked during the stall,
   none after.
8. **A sibling restarted.** Its queue starts empty, and frames are kept from its first write on.
9. **No decision.** The untested row and `d_rho = 0` injected: `UNDECIDED`, masked at once, and never
   counted as DTV.
10. **`NOT_RELAYED`.** A channel left out of the relayed set has its bins bit-identical to a run
    without the relay.
11. **The relay layer stopped.** Link-down on every sibling of every channel, the GPU at its normal
    pace, and recovery on the first packet.
12. **The receiver stage fails.** An error in the stage stops Kotekan with an error; it does not stall.
13. **The queue.** Every packet delayed by just under the wait: every frame kept, the
    correlation-buffer occupancy at most `C - 1`, and the GPU never waiting for a free slot.
14. **The operator switch.** Switched off, every relayed bin is bit-identical to a
    run without the relay.
15. **An epoch change.** Every node restarts, and no old-epoch packet marks a frame.

**Pass:**
- visibilities and counts are bit-identical to the offline reference;
- the counts follow `N2Accumulate`'s order of vetoes per frame pair: a pair the second-stage RFI
  frame mask rejects counts `2 N_f` RFI ticks and nothing else, a pair the DTV gate then rejects
  counts `2 N_f` DTV ticks less its lost samples, and only the remaining pairs add first-stage RFI
  ticks. So `n_rfi_fpga_ticks` equals a run without the relay only where no DTV-rejected pair holds
  first-stage RFI; the comparison is against a reference that applies the same order to the same
  gate bytes (`pilotproxy.analysis.gate_check` holds each sample to these bounds);
- the DTV-skipped ticks of every N2 sample equal the reference (`pilotproxy.analysis.replay_reference --n2`;
  the N2 files carry no count by relay code, Section 3.9);
- no frame is kept without its keep bit, and no masked frame without a DTV decision is counted as DTV;
- `N2Accumulate` never stops with a fatal error except in case 12.

**Soak.** On the Pathfinder, all 16 pipelines at full load, for at least 24 h; 8 h is the minimum
engineering run.
- Run shadow mode first, with release codes recorded beside the data and not applied, then
  applied. Shadow mode records with `/dtv_mask_enabled` on or off; with it off, no bin is
  masked. In shadow mode, check that every sibling's received decisions equal the pilot's own log
  for each `(c, s)`.
- Record the lag, its spread, node skew, correlation-buffer occupancy, the release rate by code and
  capture drops.
- Pass:
  - the lag stays under the timeout in normal operation;
  - no capture drops are caused by the queue, which is measurable only once the drop metric exists;
  - relay losses meet the dissertation's criterion for relay delivery (Chapter 6). Outside injected failures, `GAP`,
    `TIMEOUT`, `QUEUE_END` and `LINK_DOWN` together stay at or below `1e-5` of frames per relayed
    channel, with no run of more than 2 consecutive frames.

**CHIME upgrade.** A separate replay and soak on the upgrade configuration, with the 4-slot queue.
