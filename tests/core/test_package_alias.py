# coding=utf-8
"""The deprecated names: pilot_proxy is pilotproxy, and pilot-proxy is a second name of the command."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"

ALIAS_CHECK = r"""
import warnings
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    import pilot_proxy
    import pilot_proxy.relay.preflight
    from pilot_proxy.analysis import records
    from pilot_proxy.kernel import PilotProxyKernel
    import pilot_proxy.cli as old_cli
import pilotproxy
import pilotproxy.analysis.records
import pilotproxy.cli
import pilotproxy.kernel
import pilotproxy.relay.preflight

assert pilot_proxy is pilotproxy
assert pilot_proxy.relay.preflight is pilotproxy.relay.preflight
assert records is pilotproxy.analysis.records
assert PilotProxyKernel is pilotproxy.kernel.PilotProxyKernel
assert old_cli is pilotproxy.cli
assert pilotproxy.relay.__spec__.name == "pilotproxy.relay"
deprecations = [w for w in caught if issubclass(w.category, DeprecationWarning)]
assert len(deprecations) == 1, [str(w.message) for w in deprecations]
assert "pilotproxy" in str(deprecations[0].message).replace("pilot_proxy", "")
try:
    import pilot_proxy.no_such_module
except ModuleNotFoundError:
    pass
else:
    raise AssertionError("pilot_proxy.no_such_module imported")
print("ok")
"""


def _env():
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(SRC) if not existing else str(SRC) + os.pathsep + existing
    return env


def test_pilot_proxy_gives_the_same_modules_and_warns_once():
    # a fresh interpreter, so that the first import of pilot_proxy is this one
    out = subprocess.run([sys.executable, "-c", ALIAS_CHECK], capture_output=True, text=True, env=_env(), cwd=ROOT)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "ok"


def test_python_m_runs_a_module_under_the_old_name():
    out = subprocess.run([sys.executable, "-m", "pilot_proxy.relay.preflight", "--help"],
                         capture_output=True, text=True, env=_env(), cwd=ROOT)
    assert out.returncode == 0, out.stderr
    assert out.stdout.startswith("usage:")


def test_both_commands_are_declared():
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["scripts"]
    assert scripts == {"pilotproxy": "pilotproxy.cli:main", "pilot-proxy": "pilotproxy.cli:main"}


@pytest.mark.parametrize("command", ["pilotproxy", "pilot-proxy"])
def test_both_commands_run_help(command):
    executable = Path(sys.executable).parent / command
    path = str(executable) if executable.is_file() else shutil.which(command)
    if path is None:
        pytest.skip(f"{command} is not installed in this environment")
    out = subprocess.run([path, "--help"], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.startswith(f"usage: {command}")
