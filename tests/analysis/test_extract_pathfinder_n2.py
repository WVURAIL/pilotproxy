"""Exercise both reductions on a small synthetic Pathfinder acquisition."""
import hashlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from pilotproxy.analysis import records, synthetic
from pilotproxy.relay.messages import PATHFINDER

TOOL = Path(__file__).resolve().parents[2] / "tools" / "extract_pathfinder_n2.py"


class ExtractPathfinder(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.src = self.folder / "vis_001.h5"
        self.out = self.folder / "derived"
        power = np.arange(10).reshape(5, 2)
        synthetic.write_n2(self.src, PATHFINDER, [2528, 2529, 2531, 2561, 2562],
                           [100, 200], [100, 100], power, power / 10, power=power)
        with h5py.File(self.src, "a") as h:
            h["valid_fpga_count"].attrs["unit"] = "ticks"
            h["index_map"].attrs["source"] = "fixture"
            h["flags"][2, 1, 0] = 0
            h["vis"][2, 0, 0] = 71 + 5j
            h["unrelated"] = [12]

    def command(self, mode, *extra, success=True):
        before = hashlib.sha256(self.src.read_bytes()).digest()
        cmd = [sys.executable, str(TOOL), mode, str(self.src), str(self.out), *extra]
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join([str(TOOL.parents[1] / "src"), env.get("PYTHONPATH", "")])
        run = subprocess.run(cmd, capture_output=True, text=True, env=env)
        self.assertEqual(before, hashlib.sha256(self.src.read_bytes()).digest())
        self.assertEqual(run.returncode, 0 if success else 2, run.stderr)
        return run.stderr

    def test_counts_are_equivalent_for_the_reader(self):
        self.command("counts")
        with h5py.File(self.out) as h:
            self.assertNotIn("vis", h)
            self.assertNotIn("unrelated", h)
            self.assertEqual(h["valid_fpga_count"].attrs["unit"], "ticks")
            self.assertEqual(h["index_map"].attrs["source"], "fixture")
            self.assertEqual(h.attrs["frame0_unix_ns"], synthetic.FRAME0_NS)
        orig, reduced = [records.load_n2([str(p)], PATHFINDER) for p in [self.src, self.out]]
        self.assertEqual(orig.keys(), reduced.keys())
        for k, vals in orig.items():
            for name, arr in vals.items():
                np.testing.assert_equal(reduced[k][name], arr)

    def test_autos_only_preserve_flags_ticks_and_both_edges(self):
        self.command("autos")
        with np.load(self.out, allow_pickle=False) as z:
            np.testing.assert_array_equal(z["freq_id"], [2529, 2531, 2561])
            np.testing.assert_array_equal(z["input"], [0, 1])
            np.testing.assert_array_equal(z["auto"][1], [[71, 5], [4, 5]])
            self.assertEqual(z["auto"].dtype, np.float32)
            self.assertEqual(z["flags"][1, 1, 0], 0)
            np.testing.assert_array_equal(z["fpga_start_tick"], [100, 200])
            np.testing.assert_array_equal(z["valid_fpga_count"][2], [94, 93])

    def test_pilot_override_and_repeated_ids(self):
        self.command("autos", "--pilot", "2563", "--pilot", "2563")
        with np.load(self.out) as z:
            np.testing.assert_array_equal(z["freq_id"], [2561, 2562])

    def test_no_replacement(self):
        self.out.write_bytes(b"existing")
        self.assertIn("refusing to replace", self.command("counts", success=False))
        self.assertEqual(self.out.read_bytes(), b"existing")

    def test_missing_band_and_incomplete_count_record(self):
        self.assertIn("no frequency rows", self.command("autos", "--pilot", "44", success=False))
        self.assertFalse(self.out.exists())
        with h5py.File(self.src, "a") as h:
            del h["pl_fpga_count"]
        self.assertIn("pl_fpga_count", self.command("counts", success=False))
        self.assertEqual(list(self.folder.iterdir()), [self.src])


if __name__ == "__main__":
    unittest.main()
