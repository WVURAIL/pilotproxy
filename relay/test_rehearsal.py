"""Short runs of the multi-process rehearsal: real broker processes, pipelines in their own processes."""
from relay import messages as msg
from relay import rehearsal as rh


def test_clean_run_delivers_every_decision_before_the_deadline(tmp_path):
    sc = rh.Scenario("short", "four pipelines, one broker", nodes=4, per_host=2, brokers=1, seconds=8)
    s = rh.run(sc, tmp_path)
    print(rh.line(s))
    assert s["delivery_fraction"] == 1.0
    assert s["wrong_keep_bit"] == 0 and s["kept_without_decision"] == 0
    assert s["lag_after_sister_completion_ms"]["max"] < 5 * msg.FRAME_SECONDS * 1e3
    assert s["writers_behind"] == 0


def test_killed_host_resolves_its_channels_with_the_reject_bit(tmp_path):
    sc = rh.Scenario("restart", "four pipelines, two brokers, host 0 killed at 6 s and back at 8 s", nodes=4,
                     per_host=2, seconds=14, kill_host=(0, 6, 2))
    s = rh.run(sc, tmp_path)
    print(rh.line(s))
    assert s["codes"]["PILOT_ABSENT"] > 0 and s["kept_without_decision"] == 0 and s["wrong_keep_bit"] == 0
    assert s["broker_status"][0]["status"]["absent"] > 0
