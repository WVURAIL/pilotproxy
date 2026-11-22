# DTV mask relay

Design and prototype of the relay that carries the DTV pilot statistic of each frame from the pipeline holding the pilot to every pipeline holding bins of the same channel. The relay is receiver masking and is not part of PilotProxy. When the X-engine team agrees to the design, the `dtvRelay` stage, the `N2Accumulate` input and the broker move to Kotekan.

| Path | Content |
|---|---|
| `DESIGN.md` | Build plan, timing and test results |
| `docs/INTEGRATION_GUIDE.md` | Message contract, acceptance and codes (2026-09-25, revised 2026-11-21) |
| `relay/messages.py` | Version 2 message encoding, the v3 keep test and the channel roles from the bundle |
| `relay/broker.py` | Broker, one process per VM, standard library only |
| `relay/node.py` | Simulated pipeline running the receiver rules |
| `relay/preflight.py` | Check that every relayed channel has its pilot on some node |

The tests need only pytest, and the relay itself the standard library:

```bash
python3 -m pytest relay/test_relay.py -q -s
```

The broker runs on a VM as:

```bash
python3 relay/broker.py --relay-id 1 --primary --port 31000
```
