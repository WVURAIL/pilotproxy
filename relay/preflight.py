"""Check before a run that every relayed channel has its pilot bin on some node.

    python3 relay/preflight.py pilot_profiles.json frequency_lists.json [--permanent ID ...]

frequency_lists.json holds the coarse_freq list of every pipeline, as a list of lists. A relayed channel
whose pilot no node holds is never published, so its sister bins would resolve as relay faults for the
whole run. Take it out of the bundle, which leaves its bins NOT_RELAYED, or put its pilot in P, which masks
the channel outright. The exit status is 1 when such a channel exists, and 2 when the inputs cannot be read.
"""
from __future__ import annotations

import argparse
import json
import sys

try:
    from . import messages as msg
except ImportError:  # run as a script
    import messages as msg


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle", help="pilot_profiles.json of the runtime bundle")
    parser.add_argument("frequency_lists", help="JSON list of every pipeline's coarse_freq list")
    parser.add_argument("--permanent", type=int, nargs="*", default=[], help="the permanent list P")
    args = parser.parse_args(argv)
    try:
        roles = msg.read_bundle_roles(args.bundle, frozenset(args.permanent))
        with open(args.frequency_lists) as f:
            missing = msg.unpiloted(roles, json.load(f))
    except (OSError, ValueError, KeyError) as exc:  # json.JSONDecodeError is a ValueError
        print(f"preflight: {exc}", file=sys.stderr)
        return 2
    for c in missing:
        print(f"channel {c}: pilot coarse_freq {roles.pilots[c]} is on no node")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
