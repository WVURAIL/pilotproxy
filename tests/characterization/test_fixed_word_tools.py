"""The fixed-word outcome tool and the sweep-curve tool, on a written score cache."""
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from pilot_proxy.characterization import threshold_rule as t
from pilot_proxy.characterization.score_cache import sha

TOOLS = Path(__file__).resolve().parents[2] / "tools"
SCALE = 1 << 40


def _tool(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cache(tmp, channel, seed):
    rng = np.random.default_rng(seed)
    n, events = 3000, 100
    event = rng.integers(0, events, n)
    counts = np.bincount(event, minlength=events)
    required = rng.integers(70000, 110000, n).astype(np.uint64)
    excess = 3e-4 * (required.astype(float) / 65536 - 1.0) + rng.normal(0, 5e-4, n)
    # frame powers P_0 = (1 + e) * SCALE against P_1 = P_2 = SCALE, with mu_0 = 1
    fine = np.zeros((n, 3, 1), dtype=np.uint64)
    fine[:, 0, 0] = np.round((1 + excess) * SCALE).astype(np.uint64)
    fine[:, 1:, 0] = SCALE
    product = tmp / f"product{channel}.npz"
    np.savez(product, fine_power_u64=fine, target_norm_sq=np.array([1]), reference_norm_sum_sq=np.array([2]))
    cache = tmp / f"ch{channel}.npz"
    np.savez(cache, source_row_index=np.arange(n), required_q16=required, probability_weight=1.0 / (events * counts[event]),
             supported=np.ones(n, dtype=bool), frame_event_index=event, current_keep=required <= np.uint64(90000),
             frame_time=np.arange(n, dtype=float))
    meta = dict(original_product_identity=dict(path=str(product), bytes=product.stat().st_size, sha256=sha(product)),
                npz_sha256=sha(cache), current_threshold=dict(eta_q16="90000"))
    (tmp / f"ch{channel}.json").write_text(json.dumps(meta))


@pytest.fixture()
def run(tmp_path):
    scores = tmp_path / "scores"
    scores.mkdir()
    for channel, seed in ((32, 1), (19, 2)):
        _cache(scores, channel, seed)
    files = dict(scores=scores)
    for name, content in dict(
            limits={"32": 4.124e-10, "19": 1.892e-10},
            coupling=dict(schema="pilotproxy-coupling-v1", channels={
                "32": dict(coupling=0.011, coupling_upper_84=0.02, shelf_cap=None),
                "19": dict(coupling=0.026, coupling_upper_84=0.05, shelf_cap=None)}),
            passband={"32": 0.594, "19": 0.998}, null={"32": 1.0, "19": 1.0},
            second=dict(schema="pilotproxy-second-test-v1", channels={
                "32": dict(test="noise", bias_at_limit=0.797, growth_per_power=1.0e6, noise_fraction=0.007),
                "19": dict(test="remainder", bias_at_limit=0.809, growth_per_power=1.0e6, noise_fraction=0.007,
                           steady_fraction=0.02)})).items():
        files[name] = tmp_path / f"{name}.json"
        files[name].write_text(json.dumps(content))
    return files


def _outcome(run, out, *extra):
    table = Path(t.__file__).parent / "data" / "tolerance_table.json"
    return _tool("fixed_word_outcome").main([
        "--scores", str(run["scores"]), "--out", str(out), "--table", str(table), "--power-limits", str(run["limits"]),
        "--coupling", str(run["coupling"]), "--pilot-passband", str(run["passband"]), "--null-level", str(run["null"]),
        "--second-test", str(run["second"]), "--inputs", "2048", *extra])


def test_outcome_tool_reads_each_channel_at_its_fixed_word(run, tmp_path):
    result = _outcome(run, tmp_path / "out")
    rows = {row["channel"]: row for row in result["channels"]}
    assert sorted(rows) == [19, 32]
    for channel, row in rows.items():
        assert row["word_q16"] == result["words"]["channels"][channel]["word_q16"]
        assert row["binding_test"] == "steady" and 0 < row["kappa"] <= 1
        assert row["second_test"] == ("noise" if channel == 32 else "remainder") and "cost_years" in row
    written = json.loads((tmp_path / "out" / "outcome.json").read_text())
    assert written["schema"] == "pilotproxy-fixed-word-outcome-v2"
    with (tmp_path / "out" / "outcome.csv").open() as stream:
        assert [int(r["channel"]) for r in csv.DictReader(stream)] == [19, 32]


def test_outcome_tool_reads_a_span_and_the_coupling_bound(run, tmp_path):
    whole = _outcome(run, tmp_path / "whole", "--channels", "32")["channels"][0]
    late = _outcome(run, tmp_path / "late", "--channels", "32", "--start", "2000")["channels"][0]
    assert late["frames"] == 1000 and whole["frames"] == 3000 and late["word_q16"] == whole["word_q16"]
    bound = _outcome(run, tmp_path / "bound", "--channels", "32", "--coupling-field", "coupling_upper_84")["channels"][0]
    assert bound["word_q16"] < whole["word_q16"] and bound["coupling"] == 0.02
    # the bound scales the noise fraction with the coupling, so the same shelf grows the error more
    assert bound["growth"] / bound["upper_shelf"] ** 2 == pytest.approx(
        whole["growth"] / whole["upper_shelf"] ** 2 * 0.02 / 0.011)


def test_outcome_tool_never_overwrites_and_needs_every_coupling(run, tmp_path):
    _outcome(run, tmp_path / "out")
    with pytest.raises(SystemExit):
        _outcome(run, tmp_path / "out")
    given = json.loads(run["coupling"].read_text())
    given["channels"]["19"]["coupling"] = None
    run["coupling"].write_text(json.dumps(given))
    with pytest.raises(ValueError, match="channel 19 has no coupling"):
        _outcome(run, tmp_path / "other")


def test_outcome_tool_needs_every_second_test_field(run, tmp_path):
    given = json.loads(run["second"].read_text())
    given["channels"]["32"]["growth_per_power"] = None
    run["second"].write_text(json.dumps(given))
    with pytest.raises(ValueError, match=r"channel 32 has no \['growth_per_power'\]"):
        _outcome(run, tmp_path / "out")
    with pytest.raises(ValueError, match=r"channel 32 has no \['growth_per_power'\]"):
        _outcome(run, tmp_path / "bound", "--coupling-field", "coupling_upper_84")


def test_sweep_curve_tool_writes_one_curve_per_channel(run, tmp_path):
    curves = _tool("threshold_sweep_curve").main(["--scores", str(run["scores"]), "--channels", "32,19",
                                                  "--out", str(tmp_path / "curves"), "--plot"])
    assert sorted(curves) == [19, 32]
    with (tmp_path / "curves" / "ch32.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    kept = [float(r["kept_fraction"]) for r in rows]
    assert kept == sorted(kept) and kept[-1] == pytest.approx(1.0)
    assert (tmp_path / "curves" / "curves.pdf").stat().st_size > 0
