"""Version 2 reference encoding of the DTV mask relay messages (guide Section 3.2).

A DECISION carries the fine decision v3 pair [n_peak, d_rho] of each frame, and each receiver
applies its own word with keep() below.
"""
from __future__ import annotations

import json
import struct
import zlib
from fractions import Fraction
from functools import lru_cache
from typing import NamedTuple

MAGIC, VERSION = 0x4D52, 2
DECISION, ABSENT, REGISTER = 1, 2, 3
CHIME_UPGRADE, PATHFINDER = 1, 2
CONTROL_CHANNEL = 37

HEADER = struct.Struct(">HBBHH")
DECISION_BODY = struct.Struct(">qQIHBBQIIII")  # followed by M + P pairs
PAIR = struct.Struct(">QQ")
MAX_M = 32
ABSENT_BODY = struct.Struct(">qQIHxxIIII")
REGISTER_BODY = struct.Struct(">qIIIIIQH")

# codes written per (frame, bin), guide Section 3.7
NOT_RELAYED, VALID, UNTESTED, PILOT_ABSENT, ID_MISMATCH, RELAY_MISSING, MASKED = 1, 2, 3, 4, 5, 6, 7
REJECT_BIT = 0x80  # set when the keep bit g is 0, under any code but NOT_RELAYED

UNTESTED_PAIR = (0, 2**64 - 1)  # the pair of a frame the detector did not test
Pair = tuple[int, int]


def keep(n_peak: int, d_rho: int, word: int) -> int:
    """pilotproxy_v3_keep of cuda/pilotproxy_decision.h: 1 keeps, 0 flags, -1 when d_rho = 0."""
    if d_rho == 0:
        return -1
    return int(n_peak * 2**16 <= word * d_rho)


class Roles(NamedTuple):
    """What a bundle and the relay's permanent list P make of each channel, the same on every node."""
    words: dict[int, int]  # relayed channels, by physical_channel, and the word u of each
    masked: frozenset[int]  # channels masked outright, because their pilot bin is in P
    pilots: dict[int, int]  # receiver_channel_id of each pilot the detector binds where it is local


def bundle_roles(pilot_profiles: dict, permanent: frozenset[int] = frozenset()) -> Roles:
    """Roles of the channels of a fine_decision_v3 bundle under the cluster-wide permanent list P.

    A channel whose pilot bin is in P is masked outright: its detector is not evaluated, and every bin of
    the channel is rejected on every node. Every other calibrated channel but the control is relayed, at
    the word N2 applies: power_limit_multiplier_q16 where calibration wrote one, and cfar_multiplier_q16
    otherwise, as in Kotekan's DtvRfiMask. The detector binds a pilot of status calibrated or control
    whose receiver_channel_id is not in P, so the control is bound but not relayed. A channel pending
    calibration must have its pilot in P, as the detector requires, and a calibrated channel of an older
    decision version is refused, since its detector publishes no pair.
    """
    words, masked, pilots = {}, set(), {}
    for row in pilot_profiles.get("profiles", []):
        c, cal = int(row["physical_channel"]), row.get("fine_calibration", {})
        status, rid = cal.get("status"), row.get("receiver_channel_id")
        if rid is not None and int(rid) in permanent:
            if c != CONTROL_CHANNEL:
                masked.add(c)
            continue
        if status not in ("calibrated", "control"):
            raise ValueError(f"channel {c} is {status}: remove it from the bundle or put its pilot in P")
        if rid is None:
            raise ValueError(f"channel {c} has no receiver_channel_id, so no detector can bind it")
        pilots[c] = int(rid)
        if c == CONTROL_CHANNEL:
            continue
        if cal.get("decision_version") != "fine_decision_v3":
            raise ValueError(f"channel {c} is {cal.get('decision_version')}, and the relay needs fine_decision_v3")
        word = int(cal.get("power_limit_multiplier_q16", cal["cfar_multiplier_q16"]))
        if not 0 < word < 2**64:
            raise ValueError(f"channel {c} word must be in [1, 2**64 - 1]")
        words[c] = word
    return Roles(words, frozenset(masked), pilots)


def read_bundle_roles(path: str, permanent: frozenset[int] = frozenset()) -> Roles:
    with open(path) as f:
        return bundle_roles(json.load(f), permanent)


def bound_pilots(roles: Roles, coarse_freq) -> dict[int, int]:
    """Local index of each pilot the detector binds on a node, by physical_channel: its dtv_stat row."""
    index = {k: f for f, k in enumerate(coarse_freq)}
    return {c: index[rid] for c, rid in roles.pilots.items() if rid in index}


def detector_permanent(permanent: frozenset[int], coarse_freq) -> list[int]:
    """The node's permanent_mask_freq_ids: P restricted to its own bins, since the detector refuses others."""
    return sorted(set(permanent) & set(coarse_freq))


def check_detector_permanent(permanent: frozenset[int], coarse_freq, detector_list) -> None:
    """Refuse to start unless the detector's permanent_mask_freq_ids is P restricted to the node's bins.

    A detector list that differs would leave a pilot bound on one node that P masks everywhere else, or the
    reverse, and the relay could not tell which.
    """
    want, got = detector_permanent(permanent, coarse_freq), sorted(set(detector_list))
    if got != want:
        raise ValueError(f"detector permanent_mask_freq_ids {got} differ from P on this node's bins {want}")


def unpiloted(roles: Roles, frequency_lists) -> list[int]:
    """Relayed channels whose pilot bin is in none of the cluster's coarse_freq lists.

    Such a channel would never be published, and its sister bins would resolve as relay faults for the
    whole run. Before the run, take it out of the bundle (NOT_RELAYED) or put its pilot in P (MASKED).
    """
    held = set().union(*map(set, frequency_lists))
    return sorted(c for c in roles.words if roles.pilots[c] not in held)


class Decision(NamedTuple):
    instrument: int
    epoch: int
    s: int
    n_f: int
    channel: int
    m: int
    bundle_hash: int
    relayed: int
    node: int
    session: int
    counter: int
    pairs: tuple[Pair, ...]  # frames s + i N_f, i < M
    prev_pairs: tuple[Pair, ...] = ()  # frames s - M N_f + i N_f, empty in a session's first message


class Absent(NamedTuple):
    instrument: int
    epoch: int
    s_from: int
    n_f: int
    channel: int
    node: int
    session: int
    relay: int
    counter: int


class Register(NamedTuple):
    instrument: int
    epoch: int
    n_f: int
    node: int
    session: int
    relayed: int
    published: int
    bundle_hash: int
    coarse_freq: tuple[int, ...]


def _header(kind: int, instrument: int, length: int) -> bytes:
    return HEADER.pack(MAGIC, VERSION, kind, instrument, length)


def encode(message: Decision | Absent | Register) -> bytes:
    if isinstance(message, Decision):
        d = message
        if len(d.pairs) != d.m or len(d.prev_pairs) not in (0, d.m):
            raise ValueError("a DECISION carries M pairs and 0 or M previous pairs")
        body = DECISION_BODY.pack(d.epoch, d.s, d.n_f, d.channel, d.m, len(d.prev_pairs), d.bundle_hash,
                                  d.relayed, d.node, d.session, d.counter)
        body += b"".join(PAIR.pack(*p) for p in d.pairs + d.prev_pairs)
        return _header(DECISION, message.instrument, HEADER.size + len(body)) + body
    if isinstance(message, Absent):
        body = ABSENT_BODY.pack(*message[1:])
        return _header(ABSENT, message.instrument, HEADER.size + len(body)) + body
    freqs = message.coarse_freq
    body = REGISTER_BODY.pack(*message[1:8], len(freqs)) + struct.pack(f">{len(freqs)}H", *freqs)
    return _header(REGISTER, message.instrument, HEADER.size + len(body)) + body


def decode(data: bytes) -> Decision | Absent | Register | None:
    """Return the message, or None when the format check of guide Section 3.4 fails."""
    if len(data) < HEADER.size:
        return None
    magic, version, kind, instrument, length = HEADER.unpack_from(data)
    if magic != MAGIC or version != VERSION or length != len(data) or instrument not in (CHIME_UPGRADE, PATHFINDER):
        return None
    if kind == DECISION and length >= HEADER.size + DECISION_BODY.size:
        epoch, s, n_f, c, m, p, *rest = DECISION_BODY.unpack_from(data, HEADER.size)
        if not 1 <= m <= MAX_M or p not in (0, m) or length != HEADER.size + DECISION_BODY.size + PAIR.size * (m + p):
            return None
        pairs = [PAIR.unpack_from(data, HEADER.size + DECISION_BODY.size + PAIR.size * i) for i in range(m + p)]
        return Decision(instrument, epoch, s, n_f, c, m, *rest, tuple(pairs[:m]), tuple(pairs[m:]))
    if kind == ABSENT and length == HEADER.size + ABSENT_BODY.size:
        return Absent(instrument, *ABSENT_BODY.unpack_from(data, HEADER.size))
    if kind == REGISTER and length >= HEADER.size + REGISTER_BODY.size:
        *fields, n = REGISTER_BODY.unpack_from(data, HEADER.size)
        if length == HEADER.size + REGISTER_BODY.size + 2 * n:
            freqs = struct.unpack_from(f">{n}H", data, HEADER.size + REGISTER_BODY.size)
            return Register(instrument, *fields, tuple(freqs))
    return None


def pathfinder_channel(coarse_freq: int) -> int | None:
    """ATSC channel 14 to 37 of a Pathfinder coarse_freq, from its center 0.1953125 k MHz."""
    nu = 0.1953125 * coarse_freq
    channel = int((nu - 470.0) // 6.0) + 14
    return channel if 14 <= channel <= CONTROL_CHANNEL else None


def chime_channel(freq_id: int) -> int | None:
    """ATSC channel 14 to 37 of a CHIME freq_id, from its center 800 - 0.390625 f MHz."""
    nu = 800.0 - 0.390625 * freq_id
    channel = int((nu - 470.0) // 6.0) + 14
    return channel if 14 <= channel <= CONTROL_CHANNEL else None


def channel_of(instrument: int, coarse_freq: int) -> int | None:
    """The channel holding the bin's center, which is the pilot's channel for a pilot bin."""
    return (pathfinder_channel if instrument == PATHFINDER else chime_channel)(coarse_freq)


BIN_WIDTH = {PATHFINDER: Fraction(25, 128), CHIME_UPGRADE: Fraction(25, 64)}  # MHz, the bin spacing


@lru_cache(maxsize=None)
def bin_channels(instrument: int, coarse_freq: int) -> tuple[int, ...]:
    """Every channel 14 to 37 whose 6 MHz interval overlaps the bin, in exact arithmetic.

    A bin spans its spacing about its center. Of the 24 channels, a bin overlaps one, or two when it
    straddles an edge. No channel edge falls on a bin edge on either instrument, so the overlap is strict.
    """
    w = BIN_WIDTH[instrument]
    center = w * coarse_freq if instrument == PATHFINDER else 800 - w * coarse_freq
    lo, hi = center - w / 2, center + w / 2
    return tuple(c for c in range(14, CONTROL_CHANNEL + 1) if 470 + 6 * (c - 14) < hi and lo < 470 + 6 * (c - 13))


def channel_mask(channels) -> int:
    return sum(1 << (c - 14) for c in set(channels))


def channels_of(mask: int) -> list[int]:
    return [c for c in range(14, 38) if mask >> (c - 14) & 1]


def node_id(host: str, stage: str) -> int:
    """Node ID derived from the host and stage names, so every pipeline runs one configuration."""
    return zlib.crc32(f"{host}/{stage}".encode()) or 1
