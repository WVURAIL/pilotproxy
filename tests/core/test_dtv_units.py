# coding=utf-8
from __future__ import annotations

import math

from pilot_proxy.dtv_units import EFFECTIVE_BIN_BW_HZ, SPREADING_LOSS_DB

REFERENCE_EFFECTIVE_BIN_BW_HZ = 3051.7578125
REFERENCE_SPREADING_LOSS_DB = 32.936012
ABS_TOL_DB = 1.0e-6


def test_reference_fine_bin_geometry() -> None:
    assert math.isclose(EFFECTIVE_BIN_BW_HZ, REFERENCE_EFFECTIVE_BIN_BW_HZ)
    assert math.isclose(SPREADING_LOSS_DB, REFERENCE_SPREADING_LOSS_DB, abs_tol=ABS_TOL_DB)
