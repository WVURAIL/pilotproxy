"""tools/pathfinder_mask_schedule.sh against a stand-in choco and stand-in nodes on loopback addresses."""
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "tools" / "pathfinder_mask_schedule.sh"
NODES = ("127.0.0.1", "127.0.0.2")
pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="needs bash and the 127/8 loopback addresses")

CHOCO = '''#!/usr/bin/env python3
"""Stand-in choco: `set <target> <endpoint> <json>` writes the node's state file, unless told to lose it."""
import json, os, sys
state, (_, target, endpoint, body) = os.environ["STATE_DIR"], sys.argv[1:]
with open(f"{state}/calls.jsonl", "a") as calls:
    calls.write(json.dumps([target, endpoint, json.loads(body)]) + "\\n")
lose = f"{state}/lose.json"
plan = json.load(open(lose)) if os.path.exists(lose) else {}
key = f"{target} {endpoint} {json.dumps(json.loads(body).get('enabled'))}"
if os.environ.get("FREEZE_ON") == key:   # the schedule becomes unwritable at this switch
    os.chmod(os.environ["SCHEDULE"], 0o444)
if plan.get(key, 0) != 0:
    plan[key] -= 1   # a negative count never runs out
    json.dump(plan, open(lose, "w"))
    print("queued")
    sys.exit(0)
node = f"{state}/{target.split('/')[-1]}.json"
config = json.load(open(node)) if os.path.exists(node) else {}
config[endpoint] = json.loads(body)
json.dump(config, open(node, "w"))
'''


@pytest.fixture
def site(tmp_path):
    """Nodes whose /config is the state the stand-in choco wrote for the address the request came to."""
    class Node(BaseHTTPRequestHandler):
        def do_GET(self):
            path = tmp_path / f"{self.connection.getsockname()[0]}.json"
            body = path.read_bytes() if path.exists() else b"{}"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("0.0.0.0", 0), Node)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    choco = tmp_path / "choco"
    choco.write_text(CHOCO)
    choco.chmod(0o755)

    def run(lose=None, **settings):
        if lose:
            (tmp_path / "lose.json").write_text(json.dumps(lose))
        env = dict(os.environ, CHOCO=str(choco), STATE_DIR=str(tmp_path), SCHEDULE=str(tmp_path / "schedule.csv"),
                   TARGET=" ".join(f"cx/{node}" for node in NODES), NODES=" ".join(NODES),
                   PORT=str(server.server_address[1]), BLOCK="1", BLOCKS="2", LEAD="0", SETTLE="0", RETRIES="2")
        env.update(settings)
        done = subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True, timeout=60)
        log = tmp_path / "calls.jsonl"
        calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        schedule = Path(env["SCHEDULE"])
        rows = schedule.read_text().splitlines()[1:] if schedule.is_file() else []
        return done, calls, [row.split(",")[:2] for row in rows]

    yield run, tmp_path
    server.shutdown()


def test_every_switch_goes_to_the_named_nodes_and_is_read_back(site):
    run, state = site
    done, calls, rows = run()
    assert done.returncode == 0 and "DID NOT ARRIVE" not in done.stdout
    assert {target for target, _, _ in calls} == {f"cx/{node}" for node in NODES}   # never the whole group
    assert [enabled for _, enabled in rows] == ["false", "true", "false"]
    masks = [(target, body) for target, endpoint, body in calls if endpoint == "dtv_mask_enabled"]
    for at, enabled in rows:   # one valid time per switch, the same on every node
        assert sum(str(body["valid_at_time_ns"]) == at and body["enabled"] == (enabled == "true")
                   for _, body in masks) == len(NODES)
    for node in NODES:
        config = json.loads((state / f"{node}.json").read_text())
        assert config["dtv_mask_enabled"]["enabled"] is False and config["dtv_write_enabled"] == {"enabled": False}


def test_a_switch_choco_queued_but_did_not_deliver_is_posted_again(site):
    """With LEAD 0 the first post's time is not 1 s ahead at the retry: the opposite state goes to every node for
    that time first, then the switch with a new time."""
    run, state = site
    done, calls, rows = run(lose={"cx/127.0.0.2 dtv_mask_enabled true": 1, "cx/127.0.0.1 dtv_write_enabled true": 1})
    assert done.returncode == 0
    assert "127.0.0.2 holds dtv_mask_enabled" in done.stdout and "127.0.0.1 holds dtv_write_enabled" in done.stdout
    assert [enabled for _, enabled in rows] == ["false", "true", "false"]   # the lost post has no row
    on = [body["valid_at_time_ns"] for target, endpoint, body in calls
          if endpoint == "dtv_mask_enabled" and body["enabled"] and target == "cx/127.0.0.2"]
    assert len(on) == 2 and str(on[1]) == rows[1][0]
    assert "is less than 1 s ahead: mask false for it first" in done.stdout
    for node in NODES:   # first post, its back-out at the same time, then the new post
        masks = [body for target, endpoint, body in calls if endpoint == "dtv_mask_enabled" and target == f"cx/{node}"]
        assert [(b["enabled"], b["valid_at_time_ns"]) for b in masks[1:4]] == [(True, on[0]), (False, on[0]),
                                                                              (True, on[1])]


def test_a_retry_while_the_time_is_ahead_keeps_the_time(site):
    """With 4 s of lead the retry, 1 s after the post, comes while the first time is still ahead: it posts the same
    valid_at_time_ns, so a node that got the first post and one that got only the retry switch at the same frame.
    No back-out."""
    run, state = site
    done, calls, rows = run(lose={"cx/127.0.0.2 dtv_mask_enabled true": 1}, LEAD="4", SETTLE="1")
    assert done.returncode == 0 and "127.0.0.2 holds dtv_mask_enabled" in done.stdout
    assert "less than 1 s ahead" not in done.stdout
    assert [enabled for _, enabled in rows] == ["false", "true", "false"]
    on = [(target, body["valid_at_time_ns"]) for target, endpoint, body in calls
          if endpoint == "dtv_mask_enabled" and body["enabled"]]
    assert len(on) == 2 * len(NODES) and {at for _, at in on} == {int(rows[1][0])}


def test_a_switch_that_never_arrives_fails_the_run(site):
    run, state = site
    done, calls, rows = run(lose={"cx/127.0.0.2 dtv_mask_enabled true": -1})
    assert done.returncode == 1
    assert "mask true DID NOT ARRIVE in 3 posts" in done.stdout
    assert [enabled for _, enabled in rows] == ["false", "false"]
    assert done.stdout.rstrip().endswith("done, with switches that did not arrive")


def test_without_nodes_nothing_is_read_back(site):
    run, state = site
    done, calls, rows = run(lose={"cx/127.0.0.2 dtv_mask_enabled true": -1}, NODES="")
    assert done.returncode == 0 and "NODES is not set" in done.stdout
    assert [enabled for _, enabled in rows] == ["false", "true", "false"]


def test_a_schedule_that_cannot_be_written_switches_nothing(site):
    run, state = site
    (state / "readonly").mkdir()
    (state / "readonly").chmod(0o555)
    try:
        done, calls, rows = run(SCHEDULE=str(state / "readonly" / "schedule.csv"))
    finally:
        (state / "readonly").chmod(0o755)
    assert done.returncode == 2 and "nothing was switched" in done.stdout
    assert calls == [] and rows == []


def test_a_schedule_that_fails_during_the_run_stops_with_the_mask_off(site):
    run, state = site
    done, calls, rows = run(BLOCKS="4", FREEZE_ON="cx/127.0.0.2 dtv_mask_enabled true")
    assert done.returncode == 1 and "cannot append" in done.stdout and "stopped" in done.stdout
    assert [enabled for _, enabled in rows] == ["false"]           # written before the schedule froze
    masks = [body["enabled"] for target, endpoint, body in calls if endpoint == "dtv_mask_enabled"
             and target == "cx/127.0.0.1"]
    assert masks == [False, True, False]                            # no further blocks after the failure
    for node in NODES:
        config = json.loads((state / f"{node}.json").read_text())
        assert config["dtv_mask_enabled"]["enabled"] is False and config["dtv_write_enabled"] == {"enabled": False}
