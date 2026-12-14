# DTV mask relay

Design and prototype of the relay that carries one keep bit per frame from the pipeline holding a DTV pilot to every pipeline holding bins of the same channel. The pilot node decides its pilot at the channel's fixed word and sends the bit straight to the sister pipelines, by UDP multicast. Each sister holds the frame in the queue before `N2Accumulate` until the bit arrives, and masks it otherwise. The relay is receiver masking and is not part of PilotProxy. The Kotekan stages `DtvRelaySender` and `DtvRelayReceiver` (kotekan#2006) and the `N2Accumulate` gate input (kotekan#2008) implement it.

| Path | Content |
|---|---|
| `DESIGN.md` | Build plan, packet, release rules and parameters |
| `docs/INTEGRATION_GUIDE.md` | Contract: identifiers, packet, acceptance, release rules and codes |
| `relay/messages.py` | Version 3 packet, the pilot's decision, the channel roles from the bundle, the parameters |
| `relay/receiver.py` | The receiver queue and its release rules |
| `relay/node.py` | Simulated pipeline: frame-clocked thread, network thread, pilot sender, multicast and unicast sockets |
| `relay/preflight.py` | Check of the bundle, the frequency lists and the parameters before a run |
| `relay/rehearsal.py` | Pipelines in separate processes at the real frame rate, both layouts, with injected faults; `python3 -m relay.rehearsal --list` |
| `relay/test_receiver.py` | One test per release rule, on a simulated clock |
| `relay/test_node.py` | Four pipelines over loopback multicast and unicast at the real frame rate |
| `relay/test_rehearsal.py` | Short runs of the multi-process rehearsal at the real frame rate |
| `bench/` | One-way latency of the packet on one host, in C and in Python |
| `analysis/` | Analysis of the test runs, with the input formats in `analysis/records.py`: `gate_check` (P1b), `shadow` (P2, C3), `replay_reference` (P3), `mask_onoff` (C4) |

The relay needs only the standard library, and the tests need pytest. The analysis tools need numpy and h5py (and pilotproxy to read dtv_stat HDF5 files, msgpack for CHIME's raw vis files, matplotlib for figures):

```bash
python3 -m pytest relay analysis -q -s
python3 -m analysis.gate_check --help
```

The multicast tests need loopback multicast, and are skipped without it; the test of the dtv_stat HDF5 reader is skipped without pilotproxy.

An analysis tool exits 0 only when every check was made and passed. A check with nothing to compare is reported `NOT RUN` and does not pass: `gate_check`, `mask_onoff`, `shadow` and `replay_reference --n2` then exit 2 (1 when a check fails), and `relay/preflight.py` exits 1. `shadow` and `replay_reference --n2` also report an incomplete comparison (a listed bin, a frame or a reference bin with no record) as `NOT RUN`. `relay.rehearsal` exits 1 when a run is incomplete, and then writes `summary.incomplete.json` in place of `summary.json`. A check the file format cannot give (CHIME's files keep no DTV counts) is reported `SKIP` and does not change the status. The latency benchmark:

```bash
python3 bench/latency.py OUT_DIR
```

The relay assumes a closed X-engine network: no packet is authenticated.
