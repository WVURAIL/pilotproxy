# coding=utf-8
"""DTV signal and fine-bin constants of the detector.

The DTV band width, the pilot-to-data ratio and the pilot capture efficiency
are read from the project's interference template. The fine-bin width and the
spreading loss of the data shelf over the fine bins follow from the reference
channelizer geometry.
"""

from __future__ import annotations

import numpy as np

from pilot_proxy.config.project import default_project

# The DTV signal model (band width, pilot-to-data ratio, capture efficiency) is
# read from the project's interference template.
_TEMPLATE = default_project().interference

REFERENCE_BANDWIDTH_HZ = 400.0e6
REFERENCE_NUM_CHANNELS = 1024
REFERENCE_CHANNEL_WIDTH_HZ = REFERENCE_BANDWIDTH_HZ / REFERENCE_NUM_CHANNELS
DTV_BANDWIDTH_HZ = _TEMPLATE.band_width_hz
DETECTOR_WINDOW_SAMPLES = 128
ENBW = 1.0

DB_LINEAR_BASE = 10.0
DB_POWER_FACTOR = 10.0

PILOT_BELOW_DATA_DB = _TEMPLATE.marker.marker_to_band_db
PILOT_CAPTURE_EFFICIENCY = _TEMPLATE.marker.capture_efficiency

FINE_BIN_WIDTH_HZ = REFERENCE_CHANNEL_WIDTH_HZ / DETECTOR_WINDOW_SAMPLES
EFFECTIVE_BIN_BW_HZ = ENBW * FINE_BIN_WIDTH_HZ
N_SHELF_BINS = DTV_BANDWIDTH_HZ / EFFECTIVE_BIN_BW_HZ
SPREADING_LOSS_DB = DB_POWER_FACTOR * np.log10(N_SHELF_BINS)
