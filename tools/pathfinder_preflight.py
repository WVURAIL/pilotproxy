#!/usr/bin/env python3
"""Check the Pathfinder nodes before a DTV run, without changing anything.

    pathfinder_preflight.py --nodes cx51 cx27 cx52 --recv recv1

Run it on a host that reaches the nodes' REST port (cx50). On each X-engine it checks that Kotekan was
built from an allowed branch (develop or chord by default: chord is develop plus the CHORD changes, and
neither has a DTV subtraction or GNSS correlator), that
no cudaDtvSubtract runs, that the detector runs and that the node sends the mask, and dtv_stat when its
detector writes it (kotekan#1924);
it prints the mask and recording switches, and the gate and relay settings. With --gate, --bundle, --relay and
--relay-hash it also requires the DTV gate, the runtime bundle, the relay stages in a mode, and one relay bundle
hash, so a node that missed a setting fails before the run:

    pathfinder_preflight.py --nodes cx51 cx27 cx52 --branches chord-dtv-stack --gate --bundle pathfinder-p1-sweep-75ba842d

On recv it checks that the same products are received and written. A node that does not answer, or answers
without a running pipeline (a 404 on /config), fails its check, and the others are still checked. Exit
status 0 when every check passes. Standard library only.
"""
import argparse
import http.client
import json
import sys
from pathlib import Path
import urllib.error
import urllib.request

PRODUCTS = ("mask",)
# The DtvRelayReceiver options of the template variable dtv_relay_timing (kotekan#1995)
RELAY_TIMING = ("spare_frames", "timeout_frames", "link_down_frames", "ahead_frames", "alarm_s")


def get(host, port, path):
    with urllib.request.urlopen(f"http://{host}:{port}{path}", timeout=10) as reply:
        return json.loads(reply.read().decode())


def fetch(host, port, *paths):
    """Return the JSON replies of the paths, or None and the reason one has none."""
    replies = []
    for path in paths:
        try:
            replies.append(get(host, port, path))
        except urllib.error.HTTPError as error:
            return None, f"{path}: HTTP {error.code} {error.reason}"
        except (OSError, http.client.HTTPException, ValueError) as error:
            return None, f"{path}: {str(getattr(error, 'reason', error)).strip()}"
    return replies, None


def gpu_commands(config, stage):
    block = config.get(stage, {})
    return [command for gpu in ("gpu_0", "gpu_1") for command in block.get(gpu, {}).get("commands", [])]


def stages(node, kind):
    """Yield every stage block of a kind in a config tree."""
    if isinstance(node, dict):
        if node.get("kotekan_stage") == kind:
            yield node
        for value in node.values():
            yield from stages(value, kind)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nodes", nargs="+", required=True,
                        help="X-engine nodes holding the pilots; read them from each node's /metrics before the run.")
    parser.add_argument("--recv", default="recv1")
    parser.add_argument("--branches", nargs="+", default=["develop", "chord"],
                        help="Kotekan branches allowed on the X-engines.")
    parser.add_argument("--port", type=int, default=12048)
    parser.add_argument("--gate", action="store_true",
                        help="Require the DTV gate: every N2Accumulate reads a gate buffer (dtv_gate).")
    parser.add_argument("--bundle", help="Require this runtime bundle: the directory name of the mask's "
                                         "pilot_profiles_path, e.g. pathfinder-p1-sweep-75ba842d.")
    parser.add_argument("--relay", metavar="MODE", help="Require relay receivers and senders on every node, the "
                                                        "receivers in this relay_mode (shadow or apply).")
    parser.add_argument("--relay-hash", help="Require this relay_bundle_hash on every relay stage.")
    args = parser.parse_args()
    failed = []
    relay_hashes = set()  # of every relay stage of every node: one bundle, or the sisters mask link-down
    stat_nodes = []      # nodes whose detector writes dtv_stat, which recv must then receive and write

    def check(ok, text):
        print(("PASS " if ok else "FAIL ") + text)
        if not ok:
            failed.append(text)

    for host in args.nodes:
        replies, problem = fetch(host, args.port, "/config", "/version")
        if replies is None:
            print(f"== {host}")
            check(False, f"{host}: Kotekan answers with a running pipeline ({problem})")
            continue
        config, version = replies
        print(f"== {host} ({version.get('kotekan_version')}, {version.get('git_commit_hash')})")
        check(version.get("branch") in args.branches,
              f"{host}: Kotekan built from {' or '.join(args.branches)} (is {version.get('branch')})")
        detector = [c for c in gpu_commands(config, "run_dtv_detector") if c.get("name") == "cudaPilotProxyDetector"]
        check(bool(detector), f"{host}: the detector runs")
        # a fine_decision_v3 channel is decided from dtv_stat alone (kotekan#1924), so a detector that
        # writes it must also send it
        products = PRODUCTS + (("stat",) if any(c.get("dtv_stat_name") for c in detector) else ())
        if "stat" in products:
            stat_nodes.append(host)
        sent = sorted(config.get("send_dtv", {}))
        check(all(any(name.startswith(p) for name in sent) for p in products),
              f"{host}: sends {', '.join(products)} (send_dtv has {sent})")
        subtract = [c for c in gpu_commands(config, "run_send_voltage") if c.get("name") == "cudaDtvSubtract"]
        check(not subtract, f"{host}: no DTV subtraction runs")
        print(f"     switches: mask {config.get('dtv_mask_enabled', {}).get('enabled')}, "
              f"recording {config.get('dtv_write_enabled', {}).get('enabled')}")
        masks, accumulators = list(stages(config, "DtvRfiMask")), list(stages(config, "N2Accumulate"))
        gated = [a for a in accumulators if a.get("in_dtv_gate_buf")]
        bundles = sorted({Path(m.get("pilot_profiles_path", "")).parent.name for m in masks})
        print(f"     gate: {len(gated)} of {len(accumulators)} N2Accumulate read a gate buffer; mask_control "
              f"{sorted({bool(m.get('mask_control')) for m in masks})}; bundle {', '.join(bundles) or 'none'}")
        if args.gate:
            check(bool(accumulators) and len(gated) == len(accumulators),
                  f"{host}: every N2Accumulate reads the DTV gate ({len(gated)} of {len(accumulators)})")
        if args.bundle:
            check(bundles == [args.bundle], f"{host}: the mask reads bundle {args.bundle} (has {bundles})")
        receivers, senders = list(stages(config, "DtvRelayReceiver")), list(stages(config, "DtvRelaySender"))
        hashes = {str(stage.get("relay_bundle_hash")) for stage in receivers + senders}
        relay_hashes |= hashes
        if receivers or senders:
            first, sender = (receivers or [{}])[0], (senders or [{}])[0]
            print(f"     relay: {len(receivers)} receiver(s), mode {sorted({str(r.get('relay_mode')) for r in receivers})}, "
                  f"sister freq ids {first.get('relay_sister_freq_ids')}, record_dir {first.get('record_dir')}, "
                  f"timing {({k: first[k] for k in RELAY_TIMING if k in first}) or 'default'}; "
                  f"{len(senders)} sender(s), multicast {sender.get('relay_multicast')}, "
                  f"fanout {sender.get('relay_fanout')}, interface {sender.get('relay_interface')}; "
                  f"bundle hash {sorted(hashes)}")
        else:
            print("     relay: none")
        if args.relay:
            check(bool(receivers) and bool(senders) and all(r.get("relay_mode") == args.relay for r in receivers),
                  f"{host}: relay receivers and senders run, the receivers in mode {args.relay} "
                  f"({len(receivers)} receiver(s), {len(senders)} sender(s))")
            # a stage without a hash prints as None, and two of them would compare equal below
            missing = sum(not stage.get("relay_bundle_hash") for stage in receivers + senders)
            check(not missing, f"{host}: every relay stage names its relay_bundle_hash ({missing} without)")
        if args.relay_hash:
            check(hashes == {args.relay_hash}, f"{host}: relay bundle hash {args.relay_hash} (has {sorted(hashes)})")

    if args.relay:
        check(len(relay_hashes) == 1, f"every relay stage holds the same bundle hash (has {sorted(relay_hashes)})")

    replies, problem = fetch(args.recv, args.port, "/config", "/version")
    if replies is None:
        print(f"== {args.recv}")
        check(False, f"{args.recv}: Kotekan answers with a running pipeline ({problem})")
    else:
        recv, version = replies
        print(f"== {args.recv} ({version.get('kotekan_version')})")
        received, written = sorted(recv.get("buffer_recv_dtv", {})), sorted(recv.get("write_dtv", {}))
        products = PRODUCTS + (("stat",) if stat_nodes else ())
        check(all(p in received for p in products), f"{args.recv}: receives {', '.join(products)} (has {received})")
        check(all(p in written for p in products), f"{args.recv}: writes {', '.join(products)} (has {written})")
    print("ready" if not failed else f"NOT ready: {len(failed)} check(s) failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
