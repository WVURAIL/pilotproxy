"""Check a relay deployment before a run against the constraints of the guide.

    python3 relay/preflight.py pilot_profiles.json frequency_lists.json [--permanent ID ...]
        [--bundle-hash HEX] [--mask-control] [--c C --spare S --timeout T --k K --ahead F --alarm A]

frequency_lists.json holds the coarse_freq list of every pipeline, as a list of lists, or as an object that
maps each pipeline's name to its list. The check names:
- each relayed channel whose pilot no node holds. It is never published, so its sister bins would be masked
  link-down for the whole run. Take it out of the bundle, which leaves its bins NOT_RELAYED, or put its pilot in
  P, which masks the channel outright (guide Section 3.1);
- each relayed channel whose pilot more than one node holds. Each of them would send the channel's packets;
- with --bundle-hash, the deployment's relay_bundle_hash when it differs from the hash of pilot_profiles.json
  and the weights.bin beside it (guide Section 3.1);
- each constraint that the receiver parameters break (guide Section 3.10).
A bundle that relays no channel fails: there is nothing to check. A file with no list of profiles (the frequency
lists given as the bundle) is not a bundle.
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


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle", help="pilot_profiles.json of the runtime bundle")
    parser.add_argument("frequency_lists", help="JSON list of every pipeline's coarse_freq list, or an object of "
                                                "them by pipeline name")
    parser.add_argument("--permanent", type=int, nargs="*", default=[], help="the permanent list P")
    parser.add_argument("--bundle-hash", type=hex_int, help="relay_bundle_hash, hexadecimal")
    parser.add_argument("--mask-control", action="store_true", help="the control is masked (mask_control), so "
                                                                    "channel 37 is relayed")
    msg.add_param_arguments(parser)
    args = parser.parse_args(argv)
    try:
        with open(args.bundle) as f:
            bundle = json.load(f)
        if not isinstance(bundle, dict) or not isinstance(bundle.get("profiles"), list):
            raise ValueError(f"{args.bundle} has no list of profiles: it is not a pilot_profiles.json")
        roles = msg.bundle_roles(bundle, frozenset(args.permanent), args.mask_control)
        with open(args.frequency_lists) as f:
            lists = json.load(f)
        lists = list(lists.values()) if isinstance(lists, dict) else lists
        missing, shared = msg.unpiloted(roles, lists), msg.shared_pilots(roles, lists)
        weights = os.path.join(os.path.dirname(args.bundle), "weights.bin")
        installed = None if args.bundle_hash is None else msg.bundle_hash(args.bundle, weights)
    except (OSError, ValueError, KeyError, TypeError) as exc:  # json.JSONDecodeError is a ValueError
        print(f"preflight: {exc}", file=sys.stderr)
        return 2
    failed = bool(missing or shared or not roles.words)
    if not roles.words:
        print("the bundle relays no channel")
    for c in missing:
        print(f"channel {c}: pilot coarse_freq {roles.pilots[c]} is on no node")
    for c, n in shared.items():
        print(f"channel {c}: pilot coarse_freq {roles.pilots[c]} is on {n} nodes")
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
