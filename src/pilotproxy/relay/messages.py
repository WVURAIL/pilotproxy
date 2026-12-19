"""Version 3 packet of the DTV mask relay, the channel roles from the bundle, and the relay parameters.

The pilot node applies its channel's fixed word and sends one keep bit per frame. Each packet carries the
decision of its own frame s and of frame s - 1.
"""
from __future__ import annotations

import dataclasses
import hashlib
import operator
import struct
from fractions import Fraction
from functools import lru_cache
from typing import NamedTuple

MAGIC, VERSION = 0x4D52, 3
CHIME_UPGRADE, PATHFINDER = 1, 2
CONTROL_CHANNEL = 37
FIRST_CHANNEL = 14

PACKET = struct.Struct(">HBBBBHqQQ")  # magic, version, instrument, channel, decisions, reserved, epoch, s, hash
PACKET_SIZE = PACKET.size  # 32 B

# a decision, two bits per frame in the packet
NONE, NO_DECISION, FLAG, KEEP = 0, 1, 2, 3  # NONE claims nothing; NO_DECISION: the detector did not test the frame

# release codes written per (frame, bin): bits 0 to 3 the code, bit 7 the reject bit
NOT_RELAYED, KEPT, DTV, UNDECIDED, GAP, TIMEOUT, QUEUE_END, LINK_DOWN, EPOCH, OFF, MASKED = range(1, 12)
REJECT_BIT = 0x80
CODE_NAMES = {NOT_RELAYED: "not-relayed", KEPT: "kept", DTV: "dtv", UNDECIDED: "no-decision", GAP: "gap",
              TIMEOUT: "timeout", QUEUE_END: "end-of-queue", LINK_DOWN: "link-down", EPOCH: "epoch", OFF: "off",
              MASKED: "masked"}

UNTESTED_PAIR = (0, 2**64 - 1)  # the dtv_stat row of a frame the detector did not test
Pair = tuple[int, int]

BIN_WIDTH = {PATHFINDER: Fraction(25, 128), CHIME_UPGRADE: Fraction(25, 64)}  # MHz, the bin spacing
FRAME_LENGTH = {PATHFINDER: 8192, CHIME_UPGRADE: 16384}  # N_f, samples per frame
FRAME_SECONDS = 0.04194304  # T_f, the frame period on both instruments
# C, frames of the correlation buffer: CHIME gpu_buffer_depth, the Pathfinder's host_side_buffer_depth
QUEUE_DEPTH = {CHIME_UPGRADE: 4, PATHFINDER: 24}


@dataclasses.dataclass(frozen=True)
class Params:
    """Receiver parameters, the same on every node."""
    c: int = 4  # C, slots of the queue between the GPU correlator and N2Accumulate (CHIME gpu_buffer_depth)
    spare: int = 1  # slots the GPU needs free for its next write
    timeout: float = 2.0  # frame periods after its write before an undecided frame is released masked; 0 is off
    k: int = 3  # K, consecutive frames with no packet of a channel before link-down (a label and alarm; frames still wait out the timeout)
    ahead: int = 2  # F, frames past the newest written frame a packet may name
    alarm: float = 1.0  # seconds of link-down before the alarm


PARAM_HELP = dict(c="C, queue slots between the GPU and N2Accumulate", spare="slots kept free for the GPU's next write",
                  timeout="frame periods after a write before an undecided frame is masked (0 is off)",
                  k="K, frames with no packet before link-down", ahead="F, frames past the newest written frame a "
                  "packet may name", alarm="seconds of link-down before the alarm")


def check_params(p: Params) -> Params:
    """Refuse parameters that break a constraint, and name every one they break."""
    broken = [rule for rule, ok in (
        ("1 <= spare <= C - 3", 1 <= p.spare <= p.c - 3),  # C - spare - 1 >= 2: a frame can wait past its write
        ("timeout >= 0", p.timeout >= 0),
        ("K >= 2", p.k >= 2),
        ("F >= 0", p.ahead >= 0),
        ("alarm > 0", p.alarm > 0),
    ) if not ok]
    if broken:
        raise ValueError(f"relay parameters break {'; '.join(broken)}: {p}")
    return p


def add_param_arguments(parser) -> None:
    for f in dataclasses.fields(Params):
        parser.add_argument(f"--{f.name}", type=type(f.default), default=f.default, help=PARAM_HELP[f.name])


def params_from_args(args) -> Params:
    return check_params(Params(**{f.name: getattr(args, f.name) for f in dataclasses.fields(Params)}))


def uint64(value, name: str = "value") -> int:
    """A uint64 value as a Python int: an int or a NumPy integer in [0, 2^64 - 1]. A float, a bool or a value out
    of range is refused, so that no product below wraps or rounds as NumPy's fixed-width integers would."""
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, not a bool")
    try:
        v = operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer, not {type(value).__name__}") from None
    if not 0 <= v < 2**64:
        raise ValueError(f"{name} {v} is outside [0, 2**64 - 1]")
    return v


def keep(n_peak: int, d_rho: int, word: int) -> int:
    """pilotproxy_v3_keep of cuda/pilotproxy_decision.h: 1 keeps, 0 flags, -1 when d_rho = 0.

    Exact: the operands are Python integers, whatever integer type the caller passes (a NumPy uint64 product
    wraps at 2^64 and would turn a flag into a keep). Equality keeps."""
    n, d, w = uint64(n_peak, "n_peak"), uint64(d_rho, "d_rho"), uint64(word, "word")
    if d == 0:
        return -1
    return int(n * 2**16 <= w * d)


def decide(pair: Pair, word: int) -> int:
    """The pilot node's decision of one dtv_stat row at its channel's fixed word."""
    n, d = (uint64(x, "dtv_stat") for x in pair)
    if (n, d) == UNTESTED_PAIR:
        return NO_DECISION
    k = keep(n, d, word)
    return NO_DECISION if k < 0 else KEEP if k else FLAG


class Packet(NamedTuple):
    instrument: int
    channel: int
    epoch: int
    s: int  # FPGA sequence of the first sample of frame s
    bundle_hash: int
    this: int  # decision of frame s
    prev: int = NONE  # decision of frame s - N_f


def encode(p: Packet) -> bytes:
    return PACKET.pack(MAGIC, VERSION, p.instrument, p.channel, p.this | p.prev << 2, 0, p.epoch, p.s, p.bundle_hash)


def decode(data: bytes) -> Packet | None:
    """The packet, or None when the format check fails."""
    if len(data) != PACKET_SIZE:
        return None
    magic, version, instrument, c, bits, reserved, epoch, s, h = PACKET.unpack(data)
    if (magic != MAGIC or version != VERSION or instrument not in FRAME_LENGTH or bits >> 4 or reserved
            or not FIRST_CHANNEL <= c <= CONTROL_CHANNEL or s % FRAME_LENGTH[instrument]):
        return None
    return Packet(instrument, c, epoch, s, h, bits & 3, bits >> 2 & 3)


class Roles(NamedTuple):
    """What a bundle and the permanent list P make of each channel, the same on every node."""
    words: dict[int, int]  # relayed channels, by physical_channel, and the fixed word u of each
    masked: frozenset[int]  # channels masked outright, because their pilot bin is in P
    pilots: dict[int, int]  # receiver_channel_id of each pilot the detector binds where it is local


def _integer(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, not {value!r}")
    return value


def bundle_roles(pilot_profiles: dict, permanent: frozenset[int] = frozenset(),
                 mask_control: bool = False) -> Roles:
    """Roles of the channels of a fine_decision_v3 bundle under the cluster-wide permanent list P.

    A channel whose pilot bin is in P is masked outright: its detector is not evaluated, and every bin of the
    channel is rejected on every node. Every other bound channel (status calibrated) is relayed, at the word N2
    applies: power_limit_multiplier_q16 where a bundle carries one, and cfar_multiplier_q16 otherwise, as in
    Kotekan's DtvRfiMask. The detector binds a pilot of status calibrated or control whose receiver_channel_id is
    not in P. The control, channel 37, is treated like a calibrated channel when mask_control is set (Kotekan's
    mask_control); otherwise it is bound but neither relayed nor masked. A pending_campaign channel must have
    its pilot in P, as the detector requires, and a relayed channel of an older decision version is refused.
    A bundle the detector refuses is refused too: a channel outside 14 to 37, a physical_channel or
    receiver_channel_id given twice, or a control other than channel 37. physical_channel, receiver_channel_id
    and the word must be JSON integers: a fraction or a string is refused, not rounded or parsed.
    """
    words, masked, pilots = {}, set(), {}
    channels, receivers = set(), set()
    for row in pilot_profiles.get("profiles", []):
        c, cal = _integer(row["physical_channel"], "physical_channel"), row.get("fine_calibration", {})
        if not FIRST_CHANNEL <= c <= CONTROL_CHANNEL:
            raise ValueError(f"channel {c} is outside 14 to 37")
        status, rid = cal.get("status"), row.get("receiver_channel_id")
        rid = None if rid is None else _integer(rid, f"channel {c} receiver_channel_id")
        if c in channels or (rid is not None and int(rid) in receivers):
            raise ValueError(f"channel {c}: a physical_channel or receiver_channel_id is in the bundle twice")
        if (c == CONTROL_CHANNEL) != (status == "control"):
            raise ValueError(f"channel {c} is {status}: channel 37, and only 37, is the control")
        channels.add(c)
        if rid is not None:
            receivers.add(int(rid))
        relayed = c != CONTROL_CHANNEL or mask_control
        if rid is not None and int(rid) in permanent:
            if relayed:
                masked.add(c)
            continue
        if status not in ("calibrated", "control"):
            raise ValueError(f"channel {c} is {status}: remove it from the bundle or put its pilot in P")
        if rid is None:
            raise ValueError(f"channel {c} has no receiver_channel_id, so no detector can bind it")
        pilots[c] = int(rid)
        if not relayed:
            continue
        if cal.get("decision_version") != "fine_decision_v3":
            raise ValueError(f"channel {c} is {cal.get('decision_version')}, and the relay needs fine_decision_v3")
        word = _integer(cal["power_limit_multiplier_q16"] if "power_limit_multiplier_q16" in cal
                        else cal["cfar_multiplier_q16"], f"channel {c} word")
        if not 0 < word < 2**64:
            raise ValueError(f"channel {c} word must be in [1, 2**64 - 1]")
        words[c] = word
    return Roles(words, frozenset(masked), pilots)


def bundle_hash(profiles_path: str, weights_path: str) -> int:
    """relay_bundle_hash: the first 8 bytes, big-endian, of SHA-256 over pilot_profiles.json then weights.bin."""
    digest = hashlib.sha256()
    for path in (profiles_path, weights_path):
        with open(path, "rb") as f:
            digest.update(f.read())
    return int.from_bytes(digest.digest()[:8], "big")


def check_frequencies(coarse_freq) -> tuple[int, ...]:
    """A node's coarse_freq list, refused when it names a freq twice: the pilot's dtv_stat row would then depend on
    which copy a reader takes."""
    freqs = tuple(coarse_freq)
    if len(set(freqs)) != len(freqs):
        twice = sorted({k for k in freqs if freqs.count(k) > 1})
        raise ValueError(f"coarse_freq names {twice} more than once")
    return freqs


def bound_pilots(roles: Roles, coarse_freq) -> dict[int, int]:
    """Local index of each relayed pilot the detector binds on a node, by physical_channel: its dtv_stat row."""
    index = {k: f for f, k in enumerate(check_frequencies(coarse_freq))}
    return {c: index[rid] for c, rid in roles.pilots.items() if rid in index and c in roles.words}


def local_channels(instrument: int, roles: Roles, coarse_freq) -> list[int]:
    """Relayed channels with bins on a node."""
    return sorted({c for k in coarse_freq for c in bin_channels(instrument, k)} & set(roles.words))


def detector_permanent(permanent: frozenset[int], coarse_freq) -> list[int]:
    """The node's permanent_mask_freq_ids: P restricted to its own bins, since the detector refuses others."""
    return sorted(set(permanent) & set(coarse_freq))


def check_detector_permanent(permanent: frozenset[int], coarse_freq, detector_list) -> None:
    """Refuse to start unless the detector's permanent_mask_freq_ids is P restricted to the node's bins."""
    want, got = detector_permanent(permanent, coarse_freq), sorted(set(detector_list))
    if got != want:
        raise ValueError(f"detector permanent_mask_freq_ids {got} differ from P on this node's bins {want}")


def unpiloted(roles: Roles, frequency_lists) -> list[int]:
    """Relayed channels whose pilot bin is in none of the cluster's coarse_freq lists.

    Such a channel is never published, and its sister bins are masked link-down for the whole run. Before the run,
    take it out of the bundle (NOT_RELAYED) or put its pilot in P (MASKED).
    """
    held = set().union(*map(set, frequency_lists))
    return sorted(c for c in roles.words if roles.pilots[c] not in held)


def shared_pilots(roles: Roles, frequency_lists) -> dict[int, int]:
    """Relayed channels whose pilot bin more than one node holds, and the number of those nodes."""
    held = [set(freqs) for freqs in frequency_lists]
    counts = {c: sum(roles.pilots[c] in freqs for freqs in held) for c in roles.words}
    return {c: n for c, n in sorted(counts.items()) if n > 1}


def group(c: int, base: str = "239.77.0.0") -> str:
    """The multicast group of channel c: the base address plus c."""
    a = int.from_bytes(bytes(map(int, base.split("."))), "big") + c
    return ".".join(str(b) for b in a.to_bytes(4, "big"))


PILOT_OFFSET = 0.309441  # MHz, the ATSC pilot above its channel's lower edge (ATSC A/53 Part 2)


def pilot_bin(instrument: int, c: int) -> int:
    """The coarse_freq of the bin nearest channel c's pilot."""
    nu = 470 + 6 * (c - 14) + PILOT_OFFSET
    w = BIN_WIDTH[instrument]
    return round(nu / w) if instrument == PATHFINDER else round((800 - nu) / w)


@lru_cache(maxsize=None)
def bin_channels(instrument: int, coarse_freq: int) -> tuple[int, ...]:
    """Every channel 14 to 37 whose 6 MHz interval overlaps the bin, in exact arithmetic.

    A bin spans its spacing about its center. Of the 24 channels, a bin overlaps one, or two when it straddles an
    edge. No channel edge falls on a bin edge on either instrument, so the overlap is strict.
    """
    w = BIN_WIDTH[instrument]
    center = w * coarse_freq if instrument == PATHFINDER else 800 - w * coarse_freq
    lo, hi = center - w / 2, center + w / 2
    return tuple(c for c in range(14, CONTROL_CHANNEL + 1) if 470 + 6 * (c - 14) < hi and lo < 470 + 6 * (c - 13))

