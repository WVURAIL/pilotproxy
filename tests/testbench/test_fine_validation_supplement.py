import json
import runpy
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[2] / "tools"


@pytest.fixture(scope="module")
def cache_tool():
    return runpy.run_path(str(TOOLS / "prepare_fine_validation_cache.py"))


@pytest.fixture(scope="module")
def supplement_tool():
    return runpy.run_path(str(TOOLS / "supplement_fine_campaign_plan.py"))


def test_case_index_continues_the_record_order(cache_tool):
    case_index = cache_tool["case_index"]
    record = [(ch, c, p) for ch in range(14, 37) for c in range(7) for p in range(4)]
    assert [case_index(*key) for key in record] == list(range(644))
    assert case_index(37, 0, 0) == 644
    assert case_index(37, 6, 3) == 671


def test_mapped_replaces_only_a_matching_prefix(cache_tool):
    mapped = cache_tool["mapped"]
    assert mapped("/old/root/a/b.cfile", [["/old/root", "/new"]]) == Path("/new/a/b.cfile")
    assert mapped("/other/b.cfile", [["/old/root", "/new"]]) == Path("/other/b.cfile")


def test_levels_are_the_whole_grid_lattice(supplement_tool):
    levels = supplement_tool["lattice"]()
    assert len(levels) == 61
    assert levels[0] == -66.0 and levels[-1] == -21.0
    assert all(abs(b - a - 0.75) < 1e-12 for a, b in zip(levels, levels[1:]))


def _sealed(path, data):
    path.write_text(json.dumps(data))
    import hashlib

    path.with_suffix(".sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest() + "\n")


def test_a_record_channel_is_refused(tmp_path, supplement_tool):
    record = tmp_path / "plan.json"
    _sealed(record, {"source_sha256": {}})
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "plan.json").write_text(json.dumps({"profiles": [{"physical_channel": 32}], "weights_sha256": "0"}))
    with pytest.raises(ValueError, match="record channel"):
        supplement_tool["derive"](record, cache, tmp_path / "w.bin")


def test_an_unsealed_record_plan_is_refused(tmp_path, supplement_tool):
    record = tmp_path / "plan.json"
    record.write_text("{}")
    record.with_suffix(".sha256").write_text("0" * 64 + "\n")
    with pytest.raises(ValueError, match="digest differs"):
        supplement_tool["derive"](record, tmp_path, tmp_path / "w.bin")


def _payloads(tmp_path, powers):
    import hashlib

    import numpy as np

    out = []
    for index, power in enumerate(powers):
        path = tmp_path / f"payload{index:02d}.cfile"
        np.full(8, np.sqrt(power), dtype=np.complex64).tofile(path)
        out.append({"index": index, "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "window_start": 0, "window_stop_exclusive": 8})
    return out


@pytest.mark.parametrize("change, message", [
    (None, "weights differ"),  # the payloads pass and the next check, of the weights, is reached
    ("swap", "slot order"),
    ("power", "input power"),
    ("foreign", "not a waveform of the record"),
])
def test_supplement_payloads_must_be_the_records_in_its_slot_order(tmp_path, supplement_tool, change, message):
    record_payloads = _payloads(tmp_path, [1.0, 2.0, 3.0, 4.0])
    record = tmp_path / "plan.json"
    power = supplement_tool["payload_power"]
    _sealed(record, {"source_sha256": {},
                     "input_iq_power_by_payload": {str(p["index"]): power(p) for p in record_payloads},
                     "prior_seed_files_sha256": {p["path"]: p["sha256"] for p in record_payloads}})
    payloads = [dict(p) for p in record_payloads]
    if change == "swap":
        payloads[0], payloads[1] = payloads[1], payloads[0]
    elif change == "power":  # the power-four fixture in the unit-power slot
        payloads[0] = {**payloads[3], "index": 0}
    elif change == "foreign":
        other = tmp_path / "other"
        other.mkdir()
        payloads[0] = _payloads(other, [5.0])[0]
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "plan.json").write_text(json.dumps({"profiles": [{"physical_channel": 37}], "weights_sha256": "0",
                                                 "payloads": payloads}))
    weights = tmp_path / "w.bin"
    weights.write_bytes(b"w")
    with pytest.raises(ValueError, match=message):
        supplement_tool["derive"](record, cache, weights)


def test_a_cached_gain_of_another_channel_is_refused(tmp_path, cache_tool):
    import numpy as np

    sha = cache_tool["sha"]
    out = tmp_path / "cache"
    (out / "normalization").mkdir(parents=True)
    (out / "plan.json").write_text("{}")
    plan = {"gain_seeds": {"14": 11, "15": 22}}
    stream = np.ones(4, dtype=np.complex64)
    np.savez_compressed(out / "normalization" / "ch15.npz", noise_stream=stream)
    receipt = {"plan_sha256": sha(out / "plan.json"), "power": 1.0, "seed": 22, "array_file": "ch15.npz",
               "array_sha256": sha(out / "normalization" / "ch15.npz")}
    (out / "normalization" / "ch15.json").write_text(json.dumps(receipt))
    assert cache_tool["gain"](out, plan, {"physical_channel": 15}) == 1.0
    (out / "normalization" / "ch14.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="another channel"):
        cache_tool["gain"](out, plan, {"physical_channel": 14})
