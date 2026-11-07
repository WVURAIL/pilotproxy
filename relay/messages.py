"""Version 1 reference encoding of the DTV mask relay messages (guide Section 3.2)."""
from __future__ import annotations

import struct
import zlib
from typing import NamedTuple

MAGIC, VERSION = 0x4D52, 1
DECISION, ABSENT, REGISTER = 1, 2, 3
CHIME_UPGRADE, PATHFINDER = 1, 2
CONTROL_CHANNEL = 37

HEADER = struct.Struct(">HBBHH")
DECISION_BODY = struct.Struct(">qQIHBxIIIIQIIII")
ABSENT_BODY = struct.Struct(">qQIHxxIIII")
REGISTER_BODY = struct.Struct(">qIIIIIQH")

# codes written per (frame, bin), guide Section 3.7
NOT_RELAYED, VALID, DETECTOR_INVALID, PILOT_ABSENT, ID_MISMATCH, RELAY_MISSING = 1, 2, 3, 4, 5, 6
REJECT_BIT = 0x80


class Decision(NamedTuple):
    instrument: int
    epoch: int
    s: int
    n_f: int
    channel: int
    m: int
    bits: int
    valid: int
    prev_bits: int
    prev_valid: int
    bundle_hash: int
    relayed: int
    node: int
    session: int
    counter: int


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
        body = DECISION_BODY.pack(*message[1:])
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
    if kind == DECISION and length == HEADER.size + DECISION_BODY.size:
        return Decision(instrument, *DECISION_BODY.unpack_from(data, HEADER.size))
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
    return (pathfinder_channel if instrument == PATHFINDER else chime_channel)(coarse_freq)


def channel_mask(channels) -> int:
    return sum(1 << (c - 14) for c in set(channels))


def channels_of(mask: int) -> list[int]:
    return [c for c in range(14, 38) if mask >> (c - 14) & 1]


def node_id(host: str, stage: str) -> int:
    """Node ID derived from the host and stage names, so every pipeline runs one configuration."""
    return zlib.crc32(f"{host}/{stage}".encode()) or 1
