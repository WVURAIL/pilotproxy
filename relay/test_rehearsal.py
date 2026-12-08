"""Short runs of the multi-process rehearsal: pipelines in their own processes at the real frame rate."""
import pytest

from relay import rehearsal as rh
from relay.node import multicast_available


@pytest.mark.parametrize("transport", [pytest.param("multicast", marks=pytest.mark.skipif(
    not multicast_available(), reason="no loopback multicast")), "unicast"])
def test_clean_run_keeps_every_keep_frame(transport, tmp_path):
    sc = rh.Scenario("short", "Pathfinder layout, 8 s", transport=transport, seconds=8)
    s = rh.run(sc, tmp_path)
    print(rh.line(s))
    assert s["kept_share"] == 1.0 and s["sister_frames"] > 50_000
    assert s["kept_without_bit"] == 0 and s["wrong_keep"] == 0
    assert s["lag_ms"]["max"] < 2 * s["frame_ms"]


def test_killed_host_masks_its_channels_link_down(tmp_path):
    sc = rh.Scenario("restart", "CHIME layout, host 9 killed at 4 s and back at 6 s", "chime", transport="unicast",
                     seconds=10, kill_host=(9, 4, 2))
    s = rh.run(sc, tmp_path)
    print(rh.line(s))
    assert s["codes"]["link-down"] > 0 and s["kept_without_bit"] == 0 and s["wrong_keep"] == 0
    assert s["pipelines_reported"] == 64
