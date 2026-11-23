# DTV Mask Relay: Receiver Design

This is the build plan for the relay that carries the pilot statistic of each frame from the pipeline holding a digital television (DTV) pilot to every pipeline that holds bins of the same channel. The contract for identifiers, messages, acceptance and codes is the one in `docs/INTEGRATION_GUIDE.md` (2026-09-25, revised 2026-11-23), which we will refer to as the guide. This document records what we build and where it departs from the guide.

The relay is receiver masking, and it is not part of PilotProxy. PilotProxy ends at the statistic `[n_peak, d_rho]` of each bound channel for each frame of 41.94 ms. Distributing that statistic, deciding it and applying the decision to the visibilities belong to the receiver.


## Identical deployment

Every pipeline receives the same configuration and the same runtime bundle. A pipeline learns its role from the metadata of its first frame, as the detector does when it binds its pilots. Thus, the relay adds three new site inputs: the two broker addresses, the policy bit `k_Pi` and the permanent list `P`.

| Quantity | Guide | Here |
|---|---|---|
| Local channels | From the `coarse_freq` list | Same, from the first frame, with a bin that straddles an edge in both channels |
| Published channels | Channels the detector binds | Same rule as the detector's binding, applied to the bundle and the first frame: a profile of status `calibrated` whose `receiver_channel_id` is a local `coarse_freq` and is not in `P` |
| Relayed set | Deployment input | Calibrated bundle channels without the control channel 37 and without the masked channels |
| Masked channels | None | Bundle channels whose pilot bin is in `P` |
| Word `u` of each channel | None, the decision was relayed | From the bundle: `power_limit_multiplier_q16` if present, else `cfar_multiplier_q16` |
| Missing-record policy `k_Pi` | None | Site input, default 0 (reject) |
| Permanent list `P` | None | Site input, the same `coarse_freq` IDs on every node; each detector's `permanent_mask_freq_ids` is `P` restricted to its own bins |
| Bundle hash | Deployment input `relay_bundle_hash` | Hash of the installed bundle on each node |
| Node ID | Assigned per pipeline | CRC-32 of host name and stage name, 0 read as 1 |

The detector stops when `permanent_mask_freq_ids` names a bin it does not hold, so `P` cannot be passed to it whole. The stage checks at startup that the detector's list equals `P` restricted to the local bins, and refuses to start otherwise.

A channel whose pilot bin is in `P` is masked outright, the operators' choice for a channel with no certified word (the acceptance test of the dissertation). The detector does not evaluate it, nobody publishes it, and every node codes every bin of it `MASKED` with the reject bit at once, without waiting for a record and without a relay alarm. A bundle channel pending calibration must have its pilot in `P`, as the detector requires. Since the masked channels leave the relayed set, which every message carries, a node with another `P` for a pilot bin fails acceptance.

A relayed channel whose pilot bin no node holds would never be published, and its sister bins would resolve as relay faults for the whole run. `relay/preflight.py` checks the bundle and `P` against every node's `coarse_freq` list before a run and names each such channel, which the operators take out of the bundle or mask through `P`. During a run the broker logs an alarm when a relayed channel has no publisher among the live registrations, once every node has had time to refresh; it changes no code, so the relay never infers a role from silence. The Pathfinder needs no such step, since every channel reaches every pipeline, but the CHIME upgrade takes its frequency map from coco at run time.

A pipeline with no bound pilot publishes nothing, and it still registers and receives. A node with a different bundle carries a different hash, so its messages fail acceptance everywhere. The broker raises an alarm when a registration carries another relayed set or bundle hash than the others, when registrations from two nodes with the same relayed set and bundle hash publish one channel, when a node ID registers a session it has retired, as two pipelines with one ID do, and when a `REGISTER` fails the format or epoch check. Each receiver raises an alarm when a `REGISTER` fails checks 1 to 3, when a channel has no current publisher or two, and after `Q` frames of a code other than `VALID`. `relay/preflight.py` also names a pilot bin that two nodes hold, two pipelines whose host and stage names give one node ID or that share one name, and a `relay_bundle_hash` that differs from the installed bundle's. It refuses a bundle that the detector refuses, such as one with a channel given twice.


## Components

| Component | Runs on | Job |
|---|---|---|
| `dtvRelay` stage | Each GPU pipeline | Publishes the pipeline's decisions, receives the others, and writes one decision frame per local frame |
| Broker | Two virtual machines (VMs) | Forwards each `DECISION` to the pipelines that hold bins of its channel, passes `REGISTER` on, and sends `ABSENT` |
| `N2Accumulate` DTV input | Each pipeline | Zeroes a frame at a bin when the reject bit of its code is set |

### The dtvRelay stage

The stage runs three threads. The publisher thread consumes `dtv_stat`, copies the row `[n_peak, d_rho]` of each bound pilot bin, and releases the frame at once. It sends one `DECISION` per bound channel every `M` frames to both brokers and places the same record in the local store, so the pilot's own bins are handled as on any sibling.

Under fine decision v3 (kotekan#1924, PilotProxy core 4.2.0) the detector makes no decision. It publishes the pair in `dtv_stat`, leaves `dtv_mask` at 0 and `dtv_fine_support` at `(-1, -1)`, and each consumer applies its own word. The relay therefore carries the pair, and the record of frame `j` of channel `c` is `(c, seq_j, n_j, d_j)`. The receiver decides each bin with the word `u` of its channel, read from its own bundle, which the bundle hash makes the same on every node. The keep bit is

    g_j = not(id in P) and (K_j if a tested record matched, else k_Pi)

where `K_j = pilotproxy_v3_keep(n_j, d_j, u) == 1` (`cuda/pilotproxy_decision.h`, an exact 128-bit comparison), so `d_j = 0` rejects. Such a record has no decision: it is coded `NO_DECISION`, rejected under either `k_Pi`, and counted with the invalid codes, not as DTV. `id` is the bin's `coarse_freq`, `P` the permanent list and `k_Pi` the missing-record policy. A bin in `P` is coded `MASKED` whatever its channel. A record with the untested pair `(0, 2^64 - 1)` counts as missing and is coded `UNTESTED`. This is the receiver of Appendix G of the dissertation. A bundle with a calibrated channel of decision version v1 or v2 is refused, since its detector publishes no pair. The relay is deployed nowhere, so no bundle needs the v2 path.

The network thread receives on one UDP port, applies the acceptance checks of guide Section 3.4, and stores decisions by channel and frame. The writer thread is clocked by the metadata of the capture buffer, `host_voltage_buffer_N` on the Pathfinder, as `bufferBadInputs` is. For each local frame it waits until every relayed channel with local bins is resolved, then writes the codes of guide Section 3.7 as uint8 `[1, F]`, with bit 7 set where `g_j = 0`. The wait for any frame ends at the deadline `D`.

### The broker

The broker is one Python 3 process with the standard library only, built on `asyncio` UDP. Its state is the registrations and the relay clock `S`, so a hot standby holds the same map. It also counts frames of `T_f` on its own monotonic clock since `S` last moved, and refuses a `DECISION` whose `s` lies more than `F + D` frames past `S` and those frames; the status line counts these refusals as `ahead`. `D` covers a publisher that leads `S` and reaches the broker up to `D - 1` frames late, so that an on-time publisher's `s` lies that far past `S`. One far-future `s` would otherwise stop `S`, and with it `ABSENT` and registration expiry, until a restart. Counting from `S` rather than holding `s` to `F + D` frames past it accepts publishers that resume after every one of them was silent. The count runs 1% fast, so a VM clock that runs slow locks no publisher out, however long the stall. Every pipeline sends each message to both instances, both forward, and the receivers drop duplicates. Only the primary sends `ABSENT`.

| VM requirement | Value |
|---|---|
| CPU and memory | 1 vCPU, 1 GB |
| Network | Static address on the X-engine network, one UDP port open to every GPU node |
| Placement | The two VMs on different physical hosts |
| Hypervisor | No live migration or snapshots while the telescope observes |
| Load at worst | About 16400 messages/s, 1.4 MB/s |


## Timing

The accumulator runs `D` frames behind capture, and a decision must arrive in that gap. With one decision per message and a repeat of the previous one, a single lost message is recovered when `D ≥ 2` and the lag `skew + L + J` stays under one frame.

| Parameter | Value | Reason |
|---|---|---|
| `M`, frames per message | 1 | Lowest lag, and the repeat covers one loss |
| `D`, deadline | 6 frames (252 ms) | Survives one loss, and meets `A ≤ D - 2` (guide Section 3.10) |
| `C`, accumulator input depth | 9 | `C ≥ D + 3` |
| `K`, frames to fast-fail | 3 | Bounds an outage to three held frames |
| `A`, silent frames before `ABSENT` | 4 | `3M < A`, so two lost messages never read as silence, and `ABSENT` arrives before the deadline |
| `R_ref`, registration refresh | 24 frames (1 s) | Guide value |
| `R_exp`, registration expiry | 72 frames | Three missed refreshes |

`Params` in `relay/messages.py` holds these values, with `F = 24` and `Q = 24`, and `check_params` refuses any set that breaks a constraint of guide Section 3.10. The node, the broker and the preflight check all call it. The broker and the preflight check take each parameter as an option, `--m` to `--q`, and the values must match the nodes'. The guide's `D = 20` and `A = 10` also need `C ≥ 23`, for example `--d 20 --a 10 --c 24`. These are the smallest values that meet the guide's constraints; the guide recommends `D = 20` and `A = 10` for production, and the measured lag sets the final `D`. The hold sits after the GPU, so a longer `D` costs only buffer depth. The Pathfinder accumulator inputs are already 24 frames deep, so `C = 9` costs no memory there. On the CHIME upgrade they need their own depth parameter, with `gpu_buffer_depth` kept at 4.

Under the guide's earlier `2M < A`, the prototype took `A = 3` and `D = 5`. At `M = 1` that failed guide Section 7 case 2 when another publisher's next message reached the broker before the pilot's: two lost messages read as silence, and three frames resolved `PILOT_ABSENT` instead of one `RELAY_MISSING`. `3M < A` excludes that case.


## Prototype

The prototype in `relay/` has the message encoding, the broker and a simulated pipeline that runs the receiver rules of guide Sections 3.4 to 3.6. The broker runs on a VM as `python3 broker.py --host <address> --relay-id 1 --primary`, and the standby takes `--relay-id 2`. The relay assumes a closed X-engine network: no message is authenticated, and the broker does not check source addresses, so any host that can reach it can register a node or send its decisions. `--host` has no default, so the broker never listens on every interface by accident. The tests in `relay/test_relay.py` run four Pathfinder pipelines with channels 18, 24 and 29 bound, at the real frame rate over loopback UDP. The tests in `relay/test_bench.py` run the same pipelines and broker on a simulated network and frame clock, with no sockets or wall clock. Each names the guide rule it checks, and its docstring maps them to the replay cases of guide Section 7. Case 14 has no test, since the prototype has no watchdog. The bench cannot show case 15, since none of its stages blocks on a buffer.

| Test | Result |
|---|---|
| Steady running, 80 frames | Every pipeline writes every decision, lag about 6 ms median. The 99th percentile follows the host's load: 6 to 11 ms idle, up to 26 ms at a load average of 15 on 32 cores |
| 10% of messages lost, one broker | 99.57% of frames resolved from a decision |
| 10% of messages lost, two brokers | Every frame resolved from a decision |
| Pilot stops publishing | Its channel reads `PILOT_ABSENT` on every sibling, and the writer keeps the frame rate |
| Node with a different bundle | All of its frames read `ID_MISMATCH`, and the other pipelines are unaffected |
| Primary broker stops | The standby carries every decision |
| Publisher restarts with a new session | Decisions resolve again after four frames |
| `k_Pi = 1` | Untested and missing frames are kept, and tested frames are decided at their channel's word |
| A bin straddling channels 14 and 15 | Kept only when both channels keep, and `MASKED` when either is masked |
| Detector list that is not `P` on the node's bins | The pipeline refuses to start |
| A relayed channel whose pilot is on no node | The preflight check names it, the broker alarms after 72 frames, and the other channels are unaffected |
| Pilot bin of channel 29, one of its sisters and a bin outside every channel in `P` | Channel 29 is bound nowhere and every bin of it is `MASKED`, the listed bins are `MASKED`, and channels 18 and 24 are unaffected |

The lag holds a simulated detector time of 5 ms, so the relay adds about 1 ms on one machine. Under the default `k_Pi = 0` a frame with no tested record is written with its code and zeroed. The simulated detector's pairs fall on both sides of each word, on it exactly, at `d_rho = 0` and at the untested pair.

The prototype departs from the guide in the following rules. A frame in fast-fail is coded `ID_MISMATCH` when a message for its channel was refused for one of the `K + M - 1` frames before it, because its own message arrives after the frame resolves. A broker that sees two nodes with the same relayed set and bundle hash publish one channel sends no `ABSENT` for the channel and still forwards their decisions, so that every receiver refuses them and the frames resolve `ID_MISMATCH` as the guide's failure table requires. Those decisions move no `s_from`, but they move `S` and count as hearing their sender, though the guide's `S` counts only accepted decisions. Otherwise a conflict on every published channel would stop `S`, and the broker's registrations would never expire. Two nodes with different inputs are no conflict at the broker, since each receiver refuses one of them at check 3. The local feed takes each frame at once, so at `M > 1` the pilot node's own bins do not wait for the batch. The broker starts its relay clock on the first decision, and registrations heard before it are dated to that frame. The first `DECISION` a relay instance hears after it starts is not bounded; a far-future first `s` still stops `S` until the instance restarts. It takes the epoch from `--epoch`, the GPS time in ns of FPGA sequence 0 that the nodes read from `/get-frame0-time`, and `N_f` from the first message of that epoch whose `N_f` is the instrument's frame length of guide Section 3.1. It refuses any other epoch or `N_f`, later epochs included, until it restarts, as every relay instance does on an F-engine resync. The status line counts these refusals as `epoch`. On a resync each relay instance restarts with the new `--epoch`, before or after the old nodes stop. Without `--epoch` the broker keeps the epoch of the first such message, and the resync runs in order: stop every node of the old epoch, restart each relay instance, then start the nodes in the new epoch. A relay instance without `--epoch` that hears an old-epoch or misconfigured message first keeps that epoch, refuses the new cluster and must be restarted. Each pipeline takes the ID of the relay instance allowed to send `ABSENT` (`relay_id`, the primary's), and refuses `ABSENT` from any other instance, the standby included; with no ID set it takes none, and fast-fail through `K` alone ends a hold.


## Build order

1. Prototype the broker and simulated pipelines on one machine (`relay/` in this folder).
2. Measure on the Pathfinder. The `dtvRelay` stage runs with its decision frames logged and `N2Accumulate` unchanged, which gives the lag, its spread and the skew between nodes. This needs the two VMs and about an hour of telescope time, and it changes no data.
3. Mask on the Pathfinder with the new `N2Accumulate` input, for a short run like the `dtv_apply_mask` check.
4. Port to the CHIME upgrade with the depth parameter. Under `CHIMEv1` a reject of either frame of an even and odd pair drops the pair, unless CHIME moves to `EvenOddPosDef`, which is the CHIME team's decision.


## Questions for the X-engine team

- Which hosts can run the two VMs, and who owns them?
- Is UDP open between every GPU node and those hosts?
- Can `N2Accumulate` take an optional DTV input, with the zeroed samples counted in `n_dtv_fpga_ticks`?
