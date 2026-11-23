"""Check a relay deployment before a run against the constraints of the guide.

    python3 relay/preflight.py pilot_profiles.json frequency_lists.json [--permanent ID ...]
        [--bundle-hash HEX] [--m M --d D --c C ...]

frequency_lists.json holds the coarse_freq list of every pipeline, as a list of lists, or as an object that
maps each pipeline's host/stage name to its list. The check names:
- each relayed channel whose pilot no node holds. It is never published, so its sister bins would resolve as
  relay faults for the whole run. Take it out of the bundle, which leaves its bins NOT_RELAYED, or put its
  pilot in P, which masks the channel outright (guide Section 3.1);
- each relayed channel whose pilot more than one node holds. Every one of them publishes it, so its frames
  would resolve ID_MISMATCH for the whole run (guide Sections 3.4 and 3.8);
- with named lists, each node ID that two pipelines share (guide Section 3.1);
- with --bundle-hash, the deployment's relay_bundle_hash when it differs from the hash of pilot_profiles.json
  and the weights.bin beside it (guide Section 3.1);
- each constraint of guide Section 3.10 that the parameters break.
The exit status is 1 when a check fails, and 2 when the inputs cannot be read or the bundle is refused.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

try:
    from . import messages as msg
except ImportError:  # run as a script
    import messages as msg


def hex_int(text: str) -> int:
    return int(text, 16)


class Named(list):
    """The (name, list) pairs of a JSON object, in order, with a repeated name kept."""


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle", help="pilot_profiles.json of the runtime bundle")
    parser.add_argument("frequency_lists", help="JSON list of every pipeline's coarse_freq list, or an object of "
                                                "them by host/stage name")
    parser.add_argument("--permanent", type=int, nargs="*", default=[], help="the permanent list P")
    parser.add_argument("--bundle-hash", type=hex_int, help="relay_bundle_hash, hexadecimal")
    msg.add_param_arguments(parser)
    args = parser.parse_args(argv)
    try:
        roles = msg.read_bundle_roles(args.bundle, frozenset(args.permanent))
        with open(args.frequency_lists) as f:
            lists = json.load(f, object_pairs_hook=Named)  # a name given twice is kept twice
        names = [name for name, _ in lists] if isinstance(lists, Named) else None
        lists = [freqs for _, freqs in lists] if names is not None else lists
        missing, shared = msg.unpiloted(roles, lists), msg.shared_pilots(roles, lists)
        weights = os.path.join(os.path.dirname(args.bundle), "weights.bin")
        installed = None if args.bundle_hash is None else msg.bundle_hash(args.bundle, weights)
    except (OSError, ValueError, KeyError) as exc:  # json.JSONDecodeError is a ValueError
        print(f"preflight: {exc}", file=sys.stderr)
        return 2
    failed = bool(missing or shared)
    for c in missing:
        print(f"channel {c}: pilot coarse_freq {roles.pilots[c]} is on no node")
    for c, n in shared.items():
        print(f"channel {c}: pilot coarse_freq {roles.pilots[c]} is on {n} nodes")
    ids: dict[int, list[str]] = {}
    for name in names or ():
        host, _, stage = name.partition("/")
        ids.setdefault(msg.node_id(host, stage), []).append(name)
    for node, same in ids.items():
        if len(same) > 1:
            print(f"node ID {node:08x} is shared by {', '.join(same)}")
            failed = True
    if installed is not None and installed != args.bundle_hash:
        print(f"relay_bundle_hash {args.bundle_hash:016x} differs from the installed bundle's {installed:016x}")
        failed = True
    try:
        msg.params_from_args(args)
    except ValueError as exc:
        print(exc)
        failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
