# coding=utf-8
"""The forecast's channel table and the shelf scale of the receiver profile.

The table (RFIsher, schema v3) gives each DTV channel the power scale of the simple temperature-variance
model, a = power_scale * x**2 in mK^2 for a shelf x in units of the noise density, and the response of the
distance. The shelf scale C_s converts the pilot excess of a fine bin to the shelf through the pilot-to-data
ratio of the standard.
"""
from __future__ import annotations

import hashlib
import json
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np

from pilot_proxy.config.project import default_project

_TEMPLATE = default_project().interference
FINE_BIN_HZ = 390625 / 128
SHELF = 10 ** (_TEMPLATE.marker.marker_to_band_db / 10) * FINE_BIN_HZ / _TEMPLATE.band_width_hz
TABLE_SCHEMA = "rfisher-channel-table-v3"


def _packaged():
    return resources.files("pilot_proxy.characterization").joinpath("data/tolerance_table.json")


def packaged_table_sha256() -> str:
    """Return the SHA-256 of the packaged channel table, the source of every power scale."""
    return hashlib.sha256(_packaged().read_bytes()).hexdigest()


def load_table(path: str | Path | None = None) -> dict[str, Any]:
    """Return the channel table, the packaged one when no path is given."""
    source = _packaged() if path is None else Path(path)
    table = json.loads(source.read_text())
    if (table.get("schema") != TABLE_SCHEMA
            or table.get("inputs", {}).get("residual") != "flat-additive-power-v1"
            or table["inputs"].get("power_units") != "mK^2"):
        raise ValueError("expected a unit-additive-power table in mK^2 (schema v3)")
    return table


def power_scale(table: dict[str, Any], channel: int) -> float:
    """Return the power scale of a channel: residual power in mK^2 per squared shelf."""
    rows = [row for row in table["channels"] if row["channel"] == channel]
    if not rows:
        raise ValueError(f"channel {channel} is not in the channel table")
    if len(rows) > 1:
        raise ValueError(f"channel {channel} appears {len(rows)} times in the channel table")
    row = rows[0]
    norm = row.get("normalization", {})
    if norm.get("model") != "flat-temperature-variance-v1":
        raise ValueError("table lacks the simple temperature-variance normalization")
    value = float(norm["power_scale"])
    if not np.isfinite(value) or value <= 0:
        raise ValueError("power_scale must be finite and positive")
    return value

