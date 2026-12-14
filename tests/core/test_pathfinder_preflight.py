"""The Pathfinder preflight against fake Kotekan REST servers: a node on 127.0.0.1 and recv on 127.0.0.2."""
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PRODUCTS = ["mask"]


def node_config(stat):
    command = dict(name="cudaPilotProxyDetector", **({"dtv_stat_name": "dtv_stat"} if stat else {}))
    sent = [f"{p}_{n}" for p in PRODUCTS + (["stat"] if stat else []) for n in (0, 1)]
    return {"run_dtv_detector": {"gpu_0": {"commands": [command]}, "gpu_1": {"commands": [command]}},
            "send_dtv": {name: {} for name in sent}, "dtv_mask_enabled": {"enabled": False},
            "dtv_write_enabled": {"enabled": True}}


def recv_config(products):
    return {"buffer_recv_dtv": {p: {} for p in products}, "write_dtv": {p: {} for p in products}}


def serve(address, config):
    replies = {"/config": config, "/version": {"branch": "develop", "kotekan_version": "test", "git_commit_hash": "0"}}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps(replies[self.path]).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(address, Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.mark.parametrize("stat, recv_products, ready", [
    (False, PRODUCTS, True),                       # a detector without dtv_stat (before kotekan#1924)
    (True, PRODUCTS + ["stat"], True),
    (True, PRODUCTS, False),                       # recv rendered without dtv_stat: a v3 run would record no decision
])
def test_preflight_requires_dtv_stat_where_the_detector_writes_it(stat, recv_products, ready):
    node = serve(("127.0.0.1", 0), node_config(stat))
    port = node.server_address[1]
    try:
        recv = serve(("127.0.0.2", port), recv_config(recv_products))
    except OSError:
        node.shutdown()
        pytest.skip("127.0.0.2 is not available as a loopback address")
    try:
        done = subprocess.run([sys.executable, str(ROOT / "tools" / "pathfinder_preflight.py"), "--nodes", "127.0.0.1",
                               "--recv", "127.0.0.2", "--port", str(port)], capture_output=True, text=True, timeout=60)
    finally:
        node.shutdown()
        recv.shutdown()
    assert (done.returncode == 0) == ready, done.stdout
    assert ("stat" in done.stdout) == stat


BUNDLE = "pathfinder-p1-sweep-75ba842d"


def run_config(gate=True, bundle=BUNDLE, relay="shadow", relay_hash="6eadfa1496156779", timing=None):
    """A node's config with the gate and relay stage blocks of config/chord/pathfinder.j2."""
    config = node_config(True)
    profiles = f"/usr/local/etc/kotekan/chord/dtv_bundles/{bundle}/pilot_profiles.json"
    halves = ("half_0", "half_1")
    config["merge_dtv_mask"] = {h: {"kotekan_stage": "DtvRfiMask", "pilot_profiles_path": profiles,
                                    **({"out_dtv_gate_buf": f"gate_{h}"} if gate else {})} for h in halves}
    config["n2_accumulate"] = {h: {"kotekan_stage": "N2Accumulate", **({"in_dtv_gate_buf": f"gate_{h}"} if gate else {})}
                               for h in halves}
    if relay:
        config["receive_dtv_relay"] = {h: {"kotekan_stage": "DtvRelayReceiver", "relay_mode": relay,
                                           "relay_bundle_hash": relay_hash, "relay_sister_freq_ids": [2879],
                                           "record_dir": "/tmp/record", **(timing or {})} for h in halves}
        config["send_dtv_relay"] = {h: {"kotekan_stage": "DtvRelaySender", "relay_bundle_hash": relay_hash,
                                        "relay_multicast": False, "relay_fanout": {"29": ["10.225.1.51"]}}
                                    for h in halves}
    return config


@pytest.mark.parametrize("configs, flags, ready, text", [
    ([run_config(relay=None)], ["--gate", "--bundle", BUNDLE], True, "2 of 2 N2Accumulate read a gate buffer"),
    ([run_config(gate=False, relay=None)], ["--gate"], False, "every N2Accumulate reads the DTV gate (0 of 2)"),
    ([run_config(bundle="pathfinder-run1-day1-ef14658c", relay=None)], ["--bundle", BUNDLE], False,
     "the mask reads bundle pathfinder-p1-sweep-75ba842d (has ['pathfinder-run1-day1-ef14658c'])"),
    ([run_config(), run_config()], ["--gate", "--relay", "shadow", "--relay-hash", "6eadfa1496156779"], True,
     "sister freq ids [2879]"),
    ([run_config()], ["--relay", "shadow"], True, "record_dir /tmp/record, timing default"),
    ([run_config(timing={"ahead_frames": 4, "relay_port": 11060})], ["--relay", "shadow"], True,
     "timing {'ahead_frames': 4}"),
    ([run_config(relay=None)], ["--relay", "shadow"], False, "relay receivers and senders run"),
    ([run_config(relay="apply")], ["--relay", "shadow"], False, "the receivers in mode shadow"),
    ([run_config(), run_config(relay_hash="0000000000000000")], ["--relay", "shadow"], False,
     "every relay stage holds the same bundle hash"),
    ([run_config(relay_hash=None), run_config(relay_hash=None)], ["--relay", "shadow"], False,
     "every relay stage names its relay_bundle_hash (4 without)"),
    ([run_config(relay_hash="0000000000000000")], ["--relay-hash", "6eadfa1496156779"], False,
     "relay bundle hash 6eadfa1496156779 (has ['0000000000000000'])"),
    ([run_config(gate=False, relay=None)], [], True, "relay: none"),   # without the flags the settings are only printed
])
def test_preflight_requires_the_gate_bundle_and_relay_settings_it_is_asked_for(configs, flags, ready, text):
    servers = [serve(("127.0.0.1", 0), configs[0])]
    port = servers[0].server_address[1]
    try:
        for index, config in enumerate(configs[1:]):
            servers.append(serve((f"127.0.0.{index + 3}", port), config))
        servers.append(serve(("127.0.0.2", port), recv_config(PRODUCTS + ["stat"])))
    except OSError:
        for server in servers:
            server.shutdown()
        pytest.skip("the 127/8 loopback addresses are not available")
    nodes = ["127.0.0.1"] + [f"127.0.0.{index + 3}" for index in range(len(configs) - 1)]
    try:
        done = subprocess.run([sys.executable, str(ROOT / "tools" / "pathfinder_preflight.py"), "--nodes", *nodes,
                               "--recv", "127.0.0.2", "--port", str(port), *flags],
                              capture_output=True, text=True, timeout=60)
    finally:
        for server in servers:
            server.shutdown()
    assert (done.returncode == 0) == ready, done.stdout
    line = next((line for line in done.stdout.splitlines() if text in line), None)
    assert line is not None, done.stdout
    assert line.startswith("FAIL") == (not ready), done.stdout

