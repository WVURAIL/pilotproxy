# DTV mask relay

Design and prototype of the relay that carries the DTV pilot statistic of each frame from the pipeline holding the pilot to every pipeline holding bins of the same channel. The relay is receiver masking and is not part of PilotProxy. When the X-engine team agrees to the design, the `dtvRelay` stage, the `N2Accumulate` input and the broker move to Kotekan.

| Path | Content |
|---|---|
| `DESIGN.md` | Build plan, timing and test results |
| `docs/INTEGRATION_GUIDE.md` | Message contract, acceptance and codes (2026-09-25, revised 2026-11-23) |
| `relay/messages.py` | Version 2 message encoding, the v3 keep test, the channel roles from the bundle and the relay parameters |
| `relay/broker.py` | Broker, one process per VM, standard library only |
| `relay/node.py` | Simulated pipeline running the receiver rules |
| `relay/preflight.py` | Check of the bundle, the frequency lists and the parameters before a run |
| `relay/test_relay.py` | Four pipelines and the brokers on loopback UDP at the real frame rate |
| `relay/test_bench.py` | The same pipelines and broker on a simulated network and frame clock, one test per guide rule and Section 7 case |
| `relay/rehearsal.py` | Brokers and pipelines in separate processes at the real frame rate, with injected faults; `python3 -m relay.rehearsal --list` |

The tests need only pytest, and the relay itself the standard library:

```bash
python3 -m pytest relay -q -s
```

The broker runs on a VM as:

```bash
python3 relay/broker.py --host <address> --relay-id 1 --primary --port 31000 --epoch <ns>
```

`--host` is the VM's address on the X-engine network. The relay assumes that network is closed: no message is authenticated.

`--epoch` is the F-engine epoch, the GPS time in ns of FPGA sequence 0 that the nodes read from the controller. On an F-engine resync, restart each relay instance with the new epoch. Without `--epoch` the broker keeps the epoch of the first message it hears, so stop every node of the old epoch, restart each relay instance, then start the nodes in the new epoch. A relay instance without `--epoch` that hears an old-epoch or misconfigured message first refuses the new cluster and must be restarted.

Once `S` has started, the broker refuses, and counts as `ahead`, a decision more than `F + D` frames past `S` and the frames its own clock has counted since `S` last moved, so one far-future frame number cannot stop `S`. The first decision after a start is not bounded.

It also takes the parameters of guide Section 3.10, `--m` to `--q` (see `--help`), which must match the nodes' values.
