"""Version 2 reference encoding of the DTV mask relay messages (guide Section 3.2).

A DECISION carries the fine decision v3 pair [n_peak, d_rho] of each frame, and each receiver
applies its own word with keep() below.
"""
from __future__ import annotations

import dataclasses
import hashlib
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
FIRST_CHANNEL = 14  # the relayed set's bit c - 14; a channel outside 14 to 37 fails the format check
ABSENT_BODY = struct.Struct(">qQIHxxIIII")
REGISTER_BODY = struct.Struct(">qIIIIIQH")

# codes written per (frame, bin), guide Section 3.7
NOT_RELAYED, VALID, UNTESTED, PILOT_ABSENT, ID_MISMATCH, RELAY_MISSING, MASKED, NO_DECISION = 1, 2, 3, 4, 5, 6, 7, 8
REJECT_BIT = 0x80  # set when the keep bit g is 0, under any code but NOT_RELAYED

UNTESTED_PAIR = (0, 2**64 - 1)  # the pair of a frame the detector did not test
Pair = tuple[int, int]


@dataclasses.dataclass(frozen=True)
class Params:
    """Relay parameters of guide Section 3.10, in frames, the same on every node and relay instance."""
    m: int = 1  # M, frames per DECISION
    d: int = 6  # D, deadline after completion, capture-clock frames: A = 4 <= D - 2
    c: int = 9  # C, (B): depth of the correlation buffer and of every N2Accumulate input
    future: int = 24  # F, store horizon ahead of the capture clock
    a: int = 4  # A, silence before ABSENT, relay-clock frames: 3M < A
    k: int = 3  # K, frames without a decision before fast-fail
    alarm: int = 24  # Q, consecutive frames of a non-VALID code before an alarm
    r_ref: int = 24  # R_ref, registration refresh
    r_exp: int = 72  # R_exp, registration expiry, three missed refreshes
    q: int = 0  # q, frames the hold point runs behind capture in normal operation


PARAM_HELP = dict(m="M, frames per DECISION", d="D, deadline in capture-clock frames",
                  c="C, (B) depth of the correlation buffer and the N2Accumulate inputs",
                  future="F, store horizon ahead of the capture clock", a="A, silence before ABSENT, relay-clock frames",
                  k="K, frames without a decision before fast-fail", alarm="Q, non-VALID frames before an alarm",
                  r_ref="R_ref, registration refresh", r_exp="R_exp, registration expiry",
                  q="q, frames the hold point runs behind capture")


def check_params(p: Params) -> Params:
    """Refuse parameters that break a constraint of guide Section 3.10, and name every one they break.

    Node and broker construction and the preflight check all call this. q + ceil(lambda1/T_f) <= D needs the
    measured lag and is not checked. R_ref >= 1 and q >= 0 are not in the guide's table: R_ref is a period,
    and a negative q would loosen q + 2M <= D.
    """
    broken = [rule for rule, ok in (
        ("M in 1 to 32", 1 <= p.m <= MAX_M),
        ("q + 2M <= D", p.q + 2 * p.m <= p.d),
        ("C >= D + 3", p.c >= p.d + 3),
        ("3M < A <= D - 2", 3 * p.m < p.a <= p.d - 2),
        ("K >= 2", p.k >= 2),
        ("Q >= K", p.alarm >= p.k),
        ("F >= 1", p.future >= 1),
        ("R_exp >= 3 R_ref", p.r_exp >= 3 * p.r_ref),
        ("R_ref >= 1", p.r_ref >= 1),
        ("q >= 0", p.q >= 0),
    ) if not ok]
    if broken:
        raise ValueError(f"relay parameters break {'; '.join(broken)} (guide Section 3.10): {p}")
    return p


def add_param_arguments(parser) -> None:
    """One option per parameter, --m to --q, defaulting to Params."""
    for f in dataclasses.fields(Params):
        parser.add_argument(f"--{f.name.replace('_', '-')}", type=int, default=f.default, help=PARAM_HELP[f.name])


def params_from_args(args) -> Params:
    return check_params(Params(**{f.name: getattr(args, f.name) for f in dataclasses.fields(Params)}))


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
    the channel is rejected on every node. Every other bound channel (status calibrated) but the control is
    relayed, at the word N2 applies: power_limit_multiplier_q16 where an older bundle carries one, and
    cfar_multiplier_q16 otherwise, as in Kotekan's DtvRfiMask. The detector binds a pilot of status
    calibrated or control whose receiver_channel_id is not in P, so the control is bound but not relayed.
    A pending_campaign channel must have its pilot in P, as the detector requires, and a bound channel of
    an older decision version is refused, since its detector publishes no pair. A bundle the detector refuses is
    refused too: a channel outside 14 to 37, a physical_channel or receiver_channel_id given twice, or a
    control other than channel 37.
    """
    words, masked, pilots = {}, set(), {}
    channels, receivers = set(), set()
    for row in pilot_profiles.get("profiles", []):
        c, cal = int(row["physical_channel"]), row.get("fine_calibration", {})
        if not FIRST_CHANNEL <= c <= CONTROL_CHANNEL:
            raise ValueError(f"channel {c} is outside 14 to 37 (guide Section 3.1)")
        status, rid = cal.get("status"), row.get("receiver_channel_id")
        if c in channels or (rid is not None and int(rid) in receivers):
            raise ValueError(f"channel {c}: a physical_channel or receiver_channel_id is in the bundle twice")
        if (c == CONTROL_CHANNEL) != (status == "control"):
            raise ValueError(f"channel {c} is {status}: channel 37, and only 37, is the control")
        channels.add(c)
        if rid is not None:
            receivers.add(int(rid))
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


def bundle_hash(profiles_path: str, weights_path: str) -> int:
    """relay_bundle_hash: the first 8 bytes, big-endian, of SHA-256 over pilot_profiles.json then weights.bin."""
    digest = hashlib.sha256()
    for path in (profiles_path, weights_path):
        with open(path, "rb") as f:
            digest.update(f.read())
    return int.from_bytes(digest.digest()[:8], "big")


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


def shared_pilots(roles: Roles, frequency_lists) -> dict[int, int]:
    """Relayed channels whose pilot bin more than one node holds, and the number of those nodes.

    Each of those nodes binds the pilot and publishes the channel. The channel then has no current publisher,
    and its frames resolve ID_MISMATCH for the whole run (guide Sections 3.4 and 3.8).
    """
    held = [set(freqs) for freqs in frequency_lists]
    counts = {c: sum(roles.pilots[c] in freqs for freqs in held) for c in roles.words}
    return {c: n for c, n in sorted(counts.items()) if n > 1}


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
        if (not 1 <= m <= MAX_M or p not in (0, m) or not FIRST_CHANNEL <= c <= CONTROL_CHANNEL
                or length != HEADER.size + DECISION_BODY.size + PAIR.size * (m + p)):
            return None
        pairs = [PAIR.unpack_from(data, HEADER.size + DECISION_BODY.size + PAIR.size * i) for i in range(m + p)]
        return Decision(instrument, epoch, s, n_f, c, m, *rest, tuple(pairs[:m]), tuple(pairs[m:]))
    if kind == ABSENT and length == HEADER.size + ABSENT_BODY.size:
        absent = Absent(instrument, *ABSENT_BODY.unpack_from(data, HEADER.size))
        return absent if FIRST_CHANNEL <= absent.channel <= CONTROL_CHANNEL else None
    if kind == REGISTER and length >= HEADER.size + REGISTER_BODY.size:
        *fields, n = REGISTER_BODY.unpack_from(data, HEADER.size)
        if length == HEADER.size + REGISTER_BODY.size + 2 * n:
            freqs = struct.unpack_from(f">{n}H", data, HEADER.size + REGISTER_BODY.size)
            return Register(instrument, *fields, tuple(freqs))
    return None


BIN_WIDTH = {PATHFINDER: Fraction(25, 128), CHIME_UPGRADE: Fraction(25, 64)}  # MHz, the bin spacing
FRAME_LENGTH = {PATHFINDER: 8192, CHIME_UPGRADE: 16384}  # N_f, samples per frame (guide Section 3.1)
FRAME_SECONDS = 0.04194304  # T_f, the frame period on both instruments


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
