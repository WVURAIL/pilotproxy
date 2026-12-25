# DTV Mask Relay: Design

The relay carries one keep bit per frame from the pipeline that holds a digital television (DTV) pilot to every pipeline that holds bins of the same channel. The contract for identifiers, packets, acceptance, release rules and codes is in `docs/RELAY_INTEGRATION_GUIDE.md`, the guide. This document records what we build.

The relay is receiver masking, outside the detector. The detector ends at the statistic `[n_peak, d_rho]` of each bound channel for each frame of 41.94 ms. The pilot node decides that statistic at its channel's word. The relay carries the decision. Each receiver applies it to its own bins.


## Identical deployment

Every pipeline receives the same configuration and the same runtime bundle. A pipeline learns its role from the metadata of its first frame, as the detector does when it binds its pilots.

| Quantity | Value |
|---|---|
| Local channels | Relayed channels with a bin in the `coarse_freq` list, read from the first frame; a bin that straddles an edge is in both channels |
| Published channels | The detector's binding: a relayed profile (status `calibrated`, or the control under `mask_control`) whose `receiver_channel_id` is a local `coarse_freq` and is not in `P` |
| Relayed set | Bound bundle channels (status `calibrated`, and the control channel 37 under `mask_control`) without the masked channels |
| Masked channels | Bundle channels whose pilot bin is in `P` |
| Word `u` of each channel | From the bundle: `power_limit_multiplier_q16` if present, else `cfar_multiplier_q16`. Only the pilot node uses it |
| Permanent list `P` | Site input, the same `coarse_freq` IDs on every node; each detector's `permanent_mask_freq_ids` is `P` restricted to its own bins |
| Bundle hash | Hash of the installed bundle on each node, carried in every packet |
| Multicast group of channel `c` | Site base address plus `c`, for example `239.77.0.c`, on one UDP port |

The detector stops when `permanent_mask_freq_ids` names a bin it does not hold, so `P` cannot be passed to it whole. Given the detector's list (`detector_permanent_freq_ids`), the stage checks at startup that it equals `P` restricted to the local bins, and refuses to start otherwise. The Kotekan templates do not set it, so the check runs only from a hand-written config.

A channel whose pilot bin is in `P` is masked outright. Nobody sends it, and every node codes every bin of it `MASKED` with the reject bit at once. The detector skips it only when its own `permanent_mask_freq_ids` names the pilot bin, which the Pathfinder and CHIME templates do not set. With those templates, a channel still `pending_campaign` must be left out of the bundle, since a bound channel without a word stops Kotekan.

`pilotproxy.relay.preflight` checks the bundle and `P` against every node's `coarse_freq` list before a run. It names a relayed channel whose pilot bin no node holds, a pilot bin that two nodes hold, a `relay_bundle_hash` that differs from the installed bundle's, and receiver parameters that break a constraint. A channel whose pilot is on no node would be masked link-down on every sister for the whole run. The operators take it out of the bundle or mask it through `P`.


## Components

| Component | Runs on | Job |
|---|---|---|
| `DtvRelaySender`, `DtvRelayReceiver` | Each GPU pipeline | Send its pilots' bits, receive the others, and release each frame of the correlation buffer to `N2Accumulate` with one code per bin |
| `N2Accumulate` DTV gate input | Each pipeline | Skips a frame's even/odd pair at a bin when either gate byte is 0 |

There is no broker. The switch replicates each multicast packet to the pipelines that joined its group.

### Pilot side

The stage consumes `dtv_stat`, copies the row `[n_peak, d_rho]` of each bound pilot bin and releases the frame at once. It decides each row at its channel's word with `pilotproxy_v3_keep` (`cuda/pilotproxy_decision.h`, an exact 128-bit comparison):

| Row | Decision |
|---|---|
| `pilotproxy_v3_keep` returns 1 | keep |
| returns 0 | flag (DTV present) |
| `d_rho = 0`, or the untested row `(0, 2^64 - 1)` | no decision |

It sends one packet per bound channel per frame. The packet carries the decision of its own frame `s` and of frame `s - 1`. The send is non-blocking. A packet that does not fit the socket buffer is dropped, and the receivers' gap rule handles it. The pilot node's own receiver gets the same decisions through a local feed, so its bins of the channel are handled as on any sister. In Kotekan the receiver decides the statistic row itself; in `pilotproxy.relay.node` the sender hands it the packet.

### Packet

32 bytes, big-endian, one per UDP datagram.

| Offset | Size | Field |
|---|---|---|
| 0 | 2 | magic `0x4D52` |
| 2 | 1 | version 3 |
| 3 | 1 | instrument: 1 CHIME upgrade, 2 Pathfinder |
| 4 | 1 | channel `c`, 14 to 37 |
| 5 | 1 | bits 0-1: decision of frame `s`; bits 2-3: decision of frame `s - 1`; bits 4-7 zero |
| 6 | 2 | zero |
| 8 | 8 | epoch, int64 ns, GPS time of FPGA sequence 0 |
| 16 | 8 | `s`, FPGA sequence of the first sample of the frame, a multiple of `N_f` |
| 24 | 8 | bundle hash |

A decision is 0 none (claims nothing), 1 no decision, 2 flag, 3 keep. The first packet after a pilot starts carries none for `s - 1`.

### Receiver

The receiver is the queue between the GPU correlator and `N2Accumulate`: `host_n2k_correlation_buffer` on the CHIME upgrade, with `C = gpu_buffer_depth = 4` slots (`config/chime/chime_upgrade_2numa.j2:115,978-980` on `develop`). The GPU writes one frame per 41.94304 ms into the queue. The accumulator consumes the oldest frame in order. A frame leaves once every relayed channel with local bins is resolved for it. A channel's bins are kept only when its keep bit arrived. Otherwise they leave masked, and the code names the reason.

| Rule | When | Code |
|---|---|---|
| Keep bit | The packet with frame `f`'s keep bit arrives | `KEPT` |
| Flag | Its flag arrives | `DTV` |
| No decision | The pilot sent no decision for `f` | `UNDECIDED` |
| Gap | A packet for frame `s` arrives while `f ≤ s - 2` has no decision. No later packet carries `f` | `GAP` |
| Timeout | `f` has no decision 2 frame periods after its write | `TIMEOUT` |
| End of queue | A write leaves `C - spare - 1` frames waiting, and `f` is the oldest. On the CHIME upgrade that is the next write | `QUEUE_END` |
| Link-down | `K = 3` consecutive writes passed with no packet of the channel. A frame masked by the timeout or the end of the queue while the channel is in link-down is counted link-down. Any packet of the channel ends link-down | `LINK_DOWN` |
| Epoch | The node's epoch changes. The queue is released and its state cleared | `EPOCH` |
| Operator switch | The frame was written while the switch was off: every relayed bin passes, with no reject bit. A frame written while on keeps waiting after the switch goes off | `OFF` |

A frame once masked stays masked, even when a late or reordered packet brings its bit. The receiver never holds a slot the GPU's next write needs: by design, the end-of-queue rule frees one at each write, so there is no GPU wait for the model to count. The network thread receives and applies packets. The frame-clocked thread writes frames and runs the timeouts. They share the queue under a lock. A channel in link-down for more than 1 s raises an alarm. The receiver counts every release by code and channel, and every refused packet by reason.

A packet may name a frame the node has not yet written, up to `F = 2` frames ahead, as when the sister's clock lags the pilot's. Its decisions wait for the write. A packet further ahead is refused, as is one with another epoch, instrument or bundle hash, or a channel with no local bins. A packet that arrives before the node's first frame is refused under the same reason, since every frame is then ahead of the node, and the Python receiver counts these apart (`unstarted`). The decision of such a packet comes again as the previous frame of the next one. A refused packet changes no frame and does not end link-down. A write and the local feed refuse a `seq` that is not a multiple of `N_f`, as the wire path does.

The rules take the time at which the receiver services an event, not the time the event happened. A frame's deadline is its write time plus `timeout` periods. A poll at time `t` masks every channel still pending on a frame whose deadline is at or before `t`. A packet serviced before that poll resolves the frame, even when its arrival time is past the deadline: the frame is still held, the decision is the pilot's own for that frame and epoch, and using it changes only whether the frame is kept. A packet serviced after the poll finds the frame masked and is counted late. So a bit that arrives 2.01 periods after the write keeps the frame when the packet is serviced first, and leaves it `TIMEOUT` when the poll is. The stage polls about once a millisecond, which bounds the overrun. The receiver record gives the first arrival, the release and the deadline of each frame separately, and `pilotproxy.analysis.shadow` counts the bits used after their deadline beside the lag percentile. The gap rule acts at the service of the packet for `s`: it masks a pending frame `f ≤ s - 2` at once, before the timeout, even if a repeat of `f` was still on its way. Switching the operator switch off resolves nothing. A frame written while the switch was on still waits for its decision or a rule, and only the frames written while it is off are `OFF`. An epoch change releases the queue: pending channels leave `EPOCH`, resolved channels keep their code, and the state clears. A decision for a frame masked by a rule is counted late when it arrives within 8 frames of the frame's write.

The end of the queue leaves the waiting frames `C - spare - 1` slots: the GPU needs `spare` for its next write, and `N2Accumulate` may hold the previous frame for its even/odd pair. A frame released and not yet consumed does not count as waiting. On the CHIME upgrade, with `C = 4`, a frame therefore waits one write, 42 ms, and the correlator never stalls on the relay. The stage counts the waiting frames on the correlation buffer and the model on its own queue; the integration guide (Section 3.5, end of queue) gives the one case where they differ. The lag from a write to its bit is 5 ms median and 8 ms at p99.9 on loopback (P3 dry run, 2026-12-09), well inside the frame.

So a frame is kept from its own packet. The next packet repeats its bit but arrives after the next write, when the frame has left. The repeat saves the frame only when the sister writes the frame later than the pilot. One lost or late packet costs its frame, and two lost packets cost two. At `C = 4` the 2-frame timeout never acts while the GPU writes. It sets the wait on a deeper queue, such as the Pathfinder's 24 frames, and when the writes stop.

### Transport

Each relayed channel has one UDP multicast group. Every pipeline that holds bins of the channel, except the pilot's own, joins it. The pilot sends each packet once, and the switch replicates it. Linux allows 20 group memberships per socket by default (`net.ipv4.igmp_max_memberships`), and a Pathfinder pipeline holds bins of all 23 relayed channels. The stage therefore opens one socket per 20 groups, or the hosts raise the limit.

Where multicast is not available, the pilot sends each packet to a unicast fan-out list: the pipelines that hold bins of the channel, from the frequency map. The receiver is the same. On one host, tests use loopback multicast (`IP_MULTICAST_LOOP`, TTL 0, `IP_MULTICAST_ALL = 0`).

An optional list of bins (`relay_sister_freq_ids` in Kotekan, `sister_freq_ids` here and in `pilotproxy.analysis.replay_reference` and `pilotproxy.analysis.shadow`) limits the relay to those bins. Every other bin keeps its local gate byte, as without the relay, and the receiver joins only the groups of channels with a listed bin. A first run can then relay one sister bin, by unicast from the pilot to the one node that holds it.


## Parameters

| Parameter | Value | Reason |
|---|---|---|
| `C`, queue slots | 4 | CHIME `gpu_buffer_depth`, which must stay 4 |
| spare slots | 1 | The GPU's next write |
| timeout | 2 frame periods (84 ms) | The wait on a queue deeper than 4, and when the writes stop. At `C = 4` the end of the queue acts first, after one frame |
| `K`, silent writes before link-down | 3 | Two consecutive lost packets never start it |
| `F`, frames ahead | 2 | Covers a sister whose clock lags its pilot by up to 2 frames |
| link-down alarm | 1 s | |

`Params` in `pilotproxy.relay.messages` holds these values, and `check_params` refuses a set that breaks `1 ≤ spare ≤ C − 3`, `K ≥ 2`, `timeout ≥ 0`, `F ≥ 0` or `alarm > 0`. With a larger `spare` the end of the queue forces every frame out at its own write, and every relayed frame is masked. A timeout of 0 turns it off and leaves the end-of-queue rule.


## What the design leaves out

- **Broker.** The switch's multicast, or the pilot's fan-out list, does the forwarding. A broker would add a hop, two VMs and a single point of failure.
- **Registration, sessions and counters.** A receiver needs no publisher identity. The epoch and the bundle hash are the only identity checks, and a restarted pilot's packets are ordinary packets.
- **A silence message.** Link-down and the timeout mask a silent pilot's channel at each receiver.
- **The pair `[n_peak, d_rho]` on the wire.** The pilot node applies the word. The bundle hash makes the word the same everywhere.
- **A policy that keeps a frame without its bit.** Only the operator switch passes bins without a decision.
- **The relayed set in the packet.** A node with another `P` either does not send a channel or masks it. Neither keeps a frame without its bit.


## Reference and measurements

| Path | Content |
|---|---|
| `src/pilotproxy/relay/messages.py` | Packet encoding, the pilot's decision, the channel roles from the bundle, the parameters |
| `src/pilotproxy/relay/receiver.py` | The queue and its release rules, with the time passed in |
| `src/pilotproxy/relay/node.py` | A pipeline: frame-clocked thread, network thread, pilot sender, multicast and unicast sockets |
| `src/pilotproxy/relay/preflight.py` | Check of the bundle, the frequency lists and the parameters before a run |
| `src/pilotproxy/relay/rehearsal.py` | Pipelines in separate processes at the real frame rate, both layouts, with injected faults |
| `tools/relay_latency/` | One-way latency of the packet on one host, in C and in Python |

`tests/relay/test_receiver.py` has one test per release rule on a simulated clock. `tests/relay/test_node.py` runs four Pathfinder pipelines at the real frame rate over loopback multicast and unicast. `tests/relay/test_rehearsal.py` runs short rehearsals. The analysis of the test runs is `pilotproxy.analysis`, with the input formats in `records`: `gate_check` (P1b), `shadow` (P2, C3), `replay_reference` (P3) and `mask_onoff` (C4); `tests/analysis` runs it on synthetic records.

In the rehearsal of 2026-12-08, on one host, in both layouts with the 4-slot queue:
- The lag from a sister's write to the bit's arrival had p99 8 ms by multicast and 14 ms by the fan-out list, and a maximum of 26 ms over the 10-minute soaks, including the simulated detector time. The harness sends each decision `min(5 ms, 0.1 T_f)` after the frame's nominal write time `t0 + (i + 1) T_f`, which is 4.19 ms at the real frame rate. That delay is measured from the nominal time, not the observed write, so a late write shortens it. Every bit came within the one-frame wait.
- No frame was kept without its keep bit in any run.

The C benchmark puts the loopback transport at 6 us on the hot path and about 250 us for a receiver woken from sleep on the test laptop. A Kotekan stage should add well under 1 ms to the detector's latency.

## Build order

1. Measure on the Pathfinder with the stage logging its release codes and `N2Accumulate` unchanged. This gives the lag, its spread and the skew between nodes. It needs multicast on the X-engine switch and about an hour of telescope time, and it changes no data.
2. Mask on the Pathfinder with the new `N2Accumulate` input, for a short run.
3. Port to the CHIME upgrade with the 4-slot queue.


## Questions for the X-engine team

- Does the X-engine switch use IGMP snooping, and does it carry the groups of all 23 channels? If not, the fan-out list is the fallback. On 14 December 2026 one channel's packets crossed the Pathfinder's switch by multicast.
- Should the samples the DTV gate skips, and those masked under each relay code, be counted in the N2 metadata and vis files beside `n_rfi_fpga_ticks`?
