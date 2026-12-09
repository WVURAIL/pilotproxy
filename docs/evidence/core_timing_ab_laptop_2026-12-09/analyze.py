"""Pool the A/B blocks of run_ab.sh and write summary.json with the 6.0.0/4.2.0 ratios.

usage: python analyze.py   (reads raw/*.json next to this file)
"""
import glob
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CORES = {"A420": "4.2.0", "B600": "6.0.0"}
FORMS = ["stat/n1", "seq_stat/n16", "batch_stat/n16"]


def stats(a):
    a = np.asarray(a)
    return dict(n=int(a.size), median_ms=float(np.median(a)), p99_ms=float(np.percentile(a, 99)),
                max_ms=float(a.max()))


blocks = {}
for path in sorted(glob.glob(os.path.join(HERE, "raw", "*.json"))):
    m = re.match(r"(idle|paced)_b(\d+)_(A420|B600)\.json", os.path.basename(path))
    with open(path) as f:
        d = json.load(f)
    assert d["core"] == CORES[m.group(3)], path
    blocks[(m.group(1), int(m.group(2)), m.group(3))] = d

digests = {json.dumps(d["digest"], sort_keys=True) for d in blocks.values()}
out = dict(digests_identical=len(digests) == 1, digest=json.loads(digests.pop()), forms={}, block_ratios={})
nb_idle = max(b for (mode, b, _) in blocks if mode == "idle")
nb_paced = max(b for (mode, b, _) in blocks if mode == "paced")

for form in FORMS:
    row = {}
    for kind in ("per_call", "mean_of_50"):
        for tag, core in CORES.items():
            vals = sum((blocks[("idle", b, tag)]["raw"][kind][form] for b in range(1, nb_idle + 1)), [])
            row.setdefault(kind, {})[core] = stats(vals)
        row[kind]["ratio"] = {s: row[kind]["6.0.0"][s] / row[kind]["4.2.0"][s]
                              for s in ("median_ms", "p99_ms", "max_ms")}
    out["forms"]["idle " + form] = row
    out["block_ratios"]["idle " + form + " per-call median"] = [
        float(np.median(blocks[("idle", b, "B600")]["raw"]["per_call"][form])
              / np.median(blocks[("idle", b, "A420")]["raw"]["per_call"][form])) for b in range(1, nb_idle + 1)]

row = {}
for tag, core in CORES.items():
    vals = sum((blocks[("paced", b, tag)]["raw"]["paced"] for b in range(1, nb_paced + 1)), [])
    row[core] = dict(stats(vals), late_frames=sum(blocks[("paced", b, tag)]["late_frames"]
                                                 for b in range(1, nb_paced + 1)))
row["ratio"] = {s: row["6.0.0"][s] / row["4.2.0"][s] for s in ("median_ms", "p99_ms", "max_ms")}
out["forms"]["paced seq_stat/n16"] = row
out["block_ratios"]["paced seq_stat/n16 median"] = [
    float(np.median(blocks[("paced", b, "B600")]["raw"]["paced"])
          / np.median(blocks[("paced", b, "A420")]["raw"]["paced"])) for b in range(1, nb_paced + 1)]
out["block_ratios"]["paced seq_stat/n16 max"] = [
    float(max(blocks[("paced", b, "B600")]["raw"]["paced"]) / max(blocks[("paced", b, "A420")]["raw"]["paced"]))
    for b in range(1, nb_paced + 1)]

# interleaved.py: cores alternated frame by frame in one process; paired ratio and bootstrap CI of the median ratio
rng = np.random.default_rng(20261209)
out["interleaved"] = {}
for mode in ("idle", "paced"):
    path = os.path.join(HERE, "interleaved", f"{mode}.json")
    if not os.path.exists(path):
        continue
    with open(path) as f:
        d = json.load(f)
    for form, r in d["results"].items():
        a, b = np.array(d["raw"]["4.2.0"][form]), np.array(d["raw"]["6.0.0"][form])
        n = min(a.size, b.size)
        a, b = a[:n], b[:n]
        boot = [np.median(b[i]) / np.median(a[i]) for i in (rng.integers(0, n, n) for _ in range(2000))]
        key = form if form.startswith("paced") else f"idle {form}"
        out["interleaved"][key] = dict(r, pairs=n, median_pair_ratio=float(np.median(b / a)),
                                       share_6_0_0_faster=float(np.mean(b < a)),
                                       median_ratio_ci95=[float(x) for x in np.percentile(boot, [2.5, 97.5])])

with open(os.path.join(HERE, "summary.json"), "w") as f:
    json.dump(out, f, indent=1)


def cells(r):
    return " | ".join(f"{r[s]:.3f}" for s in ("median_ms", "p99_ms", "max_ms"))


def ratio(r):
    return " / ".join(f"{r[s]:.3f}" for s in ("median_ms", "p99_ms", "max_ms"))


print("A/B blocks (per-call for idle forms):")
print("| Form | 4.2.0 median | p99 | max | 6.0.0 median | p99 | max | 6.0.0/4.2.0 median / p99 / max |")
print("|---|---|---|---|---|---|---|---|")
for form, r in out["forms"].items():
    rr = r["per_call"] if "per_call" in r else r
    print(f"| {form} | {cells(rr['4.2.0'])} | {cells(rr['6.0.0'])} | {ratio(rr['ratio'])} |")
print("\nA/B blocks, mean of 50 frames (the v3_timing.py measure):")
for form, r in out["forms"].items():
    if "mean_of_50" in r:
        m = r["mean_of_50"]
        print(f"| {form} | {m['4.2.0']['median_ms']:.3f} | {m['6.0.0']['median_ms']:.3f} | {m['ratio']['median_ms']:.3f} |")
print("\nInterleaved:")
for form, r in out["interleaved"].items():
    print(f"| {form} | {cells(r['4.2.0'])} | {cells(r['6.0.0'])} | {ratio(r['ratio'])} | "
          f"{r['median_pair_ratio']:.3f} | {100 * r['share_6_0_0_faster']:.0f}% | "
          f"{r['median_ratio_ci95'][0]:.3f}–{r['median_ratio_ci95'][1]:.3f} |")
print("\nlate frames, paced blocks: 4.2.0", out["forms"]["paced seq_stat/n16"]["4.2.0"]["late_frames"],
      "6.0.0", out["forms"]["paced seq_stat/n16"]["6.0.0"]["late_frames"],
      "| interleaved:", {c: out["interleaved"]["paced seq_stat/n16"][c]["late_frames"] for c in ("4.2.0", "6.0.0")})
print("digests identical:", out["digests_identical"])
for k, v in out["block_ratios"].items():
    print(k, " ".join(f"{x:.3f}" for x in v))
