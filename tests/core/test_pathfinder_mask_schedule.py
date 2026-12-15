"""tools/pathfinder_mask_schedule.sh against a stand-in choco and stand-in nodes on loopback addresses."""
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from pilot_proxy.analysis import records as rec

SCRIPT = Path(__file__).resolve().parents[2] / "tools" / "pathfinder_mask_schedule.sh"
NODES = ("127.0.0.1", "127.0.0.2")
pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="needs bash and the 127/8 loopback addresses")

CHOCO = '''#!/usr/bin/env python3
"""Stand-in choco: `set <target> <endpoint> <json>` writes the node's state file, unless told to lose it.

The node takes a mask post as Kotekan does: a valid_at_time_ns at or before its clock moves to the next whole 5 s at
least 1 s ahead (N2::switch_time_ns), and the moved time is what /config shows. Every mask post the node takes is
appended to <node>.posts.jsonl as [clock, enabled, switch time]."""
import json, os, sys, time
state, (_, target, endpoint, body) = os.environ["STATE_DIR"], sys.argv[1:]
with open(f"{state}/calls.jsonl", "a") as calls:
    calls.write(json.dumps([target, endpoint, json.loads(body)]) + "\\n")
key = f"{target} {endpoint} {json.dumps(json.loads(body).get('enabled'))}"
if os.environ.get("FREEZE_ON") == key:   # the schedule becomes unwritable at this switch
    os.chmod(os.environ["SCHEDULE"], 0o444)

def take(name):
    """The value of this post's entry in <name>.json, a count or [count, value], when a use is left (a negative
    count never runs out); None otherwise."""
    path = f"{state}/{name}.json"
    plan = json.load(open(path)) if os.path.exists(path) else {}
    entry = plan.get(key, 0)
    count, value = (entry, True) if isinstance(entry, int) else entry
    if count == 0:
        return None
    plan[key] = count - 1 if isinstance(entry, int) else [count - 1, value]
    json.dump(plan, open(path, "w"))
    return value

if take("lose"):
    print("queued")
    sys.exit(0)
node = target.split('/')[-1]
config = json.load(open(f"{state}/{node}.json")) if os.path.exists(f"{state}/{node}.json") else {}
update = json.loads(body)
if endpoint == "dtv_mask_enabled":
    now = time.time_ns()
    at = update["valid_at_time_ns"]
    if at <= now:
        at = ((now + 1_000_000_000) // 5_000_000_000 + 1) * 5_000_000_000
    update["valid_at_time_ns"] = at
    with open(f"{state}/{node}.posts.jsonl", "a") as posts:
        posts.write(json.dumps([now, update["enabled"], at]) + "\\n")
config[endpoint] = update
json.dump(config, open(f"{state}/{node}.json", "w"))
seconds = take("stall")
if seconds:   # the node's next read-back takes this many seconds and fails
    open(f"{state}/{node}.stall", "w").write(str(seconds))
'''


@pytest.fixture
def site(tmp_path):
    """Nodes whose /config is the state the stand-in choco wrote for the address the request came to."""
    class Node(BaseHTTPRequestHandler):
        def do_GET(self):
            node = self.connection.getsockname()[0]
            path, stall = tmp_path / f"{node}.json", tmp_path / f"{node}.stall"
            body = path.read_bytes() if path.exists() else b"{}"
            if stall.exists():
                seconds = float(stall.read_text())
                stall.unlink()
                time.sleep(seconds)
                body = b"{}"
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

    def run(lose=None, stall=None, **settings):
        for name, plan in (("lose", lose), ("stall", stall)):
            if plan:
                (tmp_path / f"{name}.json").write_text(json.dumps(plan))
        env = dict(os.environ, CHOCO=str(choco), STATE_DIR=str(tmp_path), SCHEDULE=str(tmp_path / "schedule.csv"),
                   TARGET=" ".join(f"cx/{node}" for node in NODES), NODES=" ".join(NODES),
                   PORT=str(server.server_address[1]), BLOCK="1", BLOCKS="2", LEAD="2", SETTLE="0", RETRIES="2")
        env.update(settings)
        done = subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True, timeout=90)
        log = tmp_path / "calls.jsonl"
        calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        schedule = Path(env["SCHEDULE"])
        rows = schedule.read_text().splitlines()[1:] if schedule.is_file() else []
        return done, calls, [row.split(",") for row in rows]

    yield run, tmp_path
    server.shutdown()


def masks(calls, node=None):
    """(target, enabled, valid_at_time_ns) of each mask post, in posting order, to one node or all."""
    return [(target, body["enabled"], body["valid_at_time_ns"]) for target, endpoint, body in calls
            if endpoint == "dtv_mask_enabled" and (node is None or target == f"cx/{node}")]


def labels_hold(state):
    """Every node's mask state, by Kotekan's switch history over the posts it took, equals the state the schedule
    gives wherever the schedule gives one (not unresolved), from the first switch to 10 s after the last."""
    reposts = []
    switches = rec.load_schedule(state / "schedule.csv", reposts)
    label = rec.Schedule(switches, 0, 1, reposts)
    for node in NODES:
        posts = state / f"{node}.posts.jsonl"
        if not posts.exists():
            continue
        held = []   # (time, enabled): a post drops the switches still pending at or after its own time
        for clock, enabled, at in (json.loads(x) for x in posts.read_text().splitlines()):
            held = [h for h in held if h[0] <= clock or h[0] < at] + [(at, enabled)]
        lo, hi = held[0][0], max(h[0] for h in held) + 10 * 10**9
        for t in range(lo, hi, 10**8):
            got = label.times(t, t + 1)
            if got == "unresolved":
                continue
            want = [e for at, e in held if at <= t][-1]
            assert got == ("on" if want else "off"), (node, t, got, held, switches, reposts)


def test_every_switch_goes_to_the_named_nodes_and_is_read_back(site):
    run, state = site
    done, calls, rows = run()
    assert done.returncode == 0 and "DID NOT ARRIVE" not in done.stdout
    assert {target for target, _, _ in calls} == {f"cx/{node}" for node in NODES}   # never the whole group
    assert [(enabled, status) for _, enabled, _, status in rows] == \
        [("false", "confirmed"), ("true", "confirmed"), ("false", "confirmed")]
    for at, enabled, _, _ in rows:   # one valid time per switch, the same on every node
        # a switch whose read-back is slow is posted again with the same time, so a node may get it more than once
        assert {target for target, e, t in masks(calls) if str(t) == at and e == (enabled == "true")} == \
            {f"cx/{node}" for node in NODES}
    for node in NODES:
        config = json.loads((state / f"{node}.json").read_text())
        assert config["dtv_mask_enabled"]["enabled"] is False and config["dtv_write_enabled"] == {"enabled": False}
    labels_hold(state)


def test_a_retry_while_the_time_is_ahead_keeps_the_time(site):
    """choco queued the switch for one node but did not deliver it. The retry comes while the first time is still at
    least 1 s ahead: it posts the same valid_at_time_ns, so a node that got the first post and one that got only the
    retry switch at the same frame. One confirmed row."""
    run, state = site
    done, calls, rows = run(lose={"cx/127.0.0.2 dtv_mask_enabled true": 1, "cx/127.0.0.1 dtv_write_enabled true": 1},
                            LEAD="4")
    assert done.returncode == 0
    assert "127.0.0.2 holds dtv_mask_enabled" in done.stdout and "127.0.0.1 holds dtv_write_enabled" in done.stdout
    assert "new time" not in done.stdout
    assert [(enabled, status) for _, enabled, _, status in rows] == \
        [("false", "confirmed"), ("true", "confirmed"), ("false", "confirmed")]
    on = [(target, at) for target, enabled, at in masks(calls) if enabled]
    assert len(on) == 2 * len(NODES) and {at for _, at in on} == {int(rows[1][0])}
    labels_hold(state)


def test_a_read_back_that_fails_after_the_time_passed_posts_the_same_state_with_a_new_time(site):
    """The switch reaches both nodes, but one node's read-back takes 3 s and fails, so the first time has passed at
    the retry. The script records that time as unconfirmed and posts the same state with a new time; it never posts
    the opposite state. Kotekan's stand-in moves a past time forward, so a back-out posted for the old time would
    switch the nodes back after it, which the labels check would catch."""
    run, state = site
    done, calls, rows = run(stall={"cx/127.0.0.2 dtv_mask_enabled true": [1, 3]}, BLOCK="5")
    assert done.returncode == 0 and "DID NOT ARRIVE" not in done.stdout
    assert "less than 1 s ahead: new time" in done.stdout
    assert [(enabled, status) for _, enabled, _, status in rows] == \
        [("false", "confirmed"), ("true", "unconfirmed"), ("true", "confirmed"), ("false", "confirmed")]
    assert rows[1][0] != rows[2][0]
    for node in NODES:   # the first switch, the same state twice, then the last switch: nothing in between
        assert [(e, str(t)) for _, e, t in masks(calls, node)] == [(e == "true", at) for at, e, _, _ in rows]
    labels_hold(state)
    reposts = []
    rec.load_schedule(state / "schedule.csv", reposts)
    assert reposts == [(int(rows[1][0]), int(rows[2][0]))]


@pytest.mark.parametrize("plan", [{"stall": {"cx/127.0.0.2 dtv_mask_enabled false": [1, 3]}},
                                  {"lose": {"cx/127.0.0.2 dtv_mask_enabled false": -1}}],
                         ids=["read-back-fails-once", "never-arrives"])
def test_a_first_mask_false_that_fails_never_posts_true(site, plan):
    """The startup state is unknown: the first switch, mask off, is retried as mask off only. No mask-on post comes
    before the first block switches the mask on."""
    run, state = site
    done, calls, rows = run(**plan, BLOCK="5")
    first_write = next(i for i, (_, endpoint, _) in enumerate(calls) if endpoint == "dtv_write_enabled")
    assert {e for _, endpoint, body in calls[:first_write] for e in [body.get("enabled")]
            if endpoint == "dtv_mask_enabled"} == {False}
    assert rows[0][1:4:2] == ["false", "unconfirmed"]
    if "stall" in plan:
        assert done.returncode == 0
        assert [(e, status) for _, e, _, status in rows] == \
            [("false", "unconfirmed"), ("false", "confirmed"), ("true", "confirmed"), ("false", "confirmed")]
    else:
        assert done.returncode == 1 and "mask false DID NOT ARRIVE in 3 posts" in done.stdout
        assert {(e, status) for _, e, _, status in rows if e == "false"} == {("false", "unconfirmed")}
    labels_hold(state)


def test_a_switch_that_never_arrives_fails_the_run_and_leaves_its_unconfirmed_rows(site):
    """Every post of mask on reaches one node and not the other. Each valid time given up on has an unconfirmed
    row, the run goes on and switches the mask off at the end, and exits 1."""
    run, state = site
    done, calls, rows = run(lose={"cx/127.0.0.2 dtv_mask_enabled true": -1})
    assert done.returncode == 1
    assert "mask true DID NOT ARRIVE in 3 posts" in done.stdout
    assert rows[0][1:4:2] == ["false", "confirmed"] and rows[-1][1:4:2] == ["false", "confirmed"]
    assert {(e, status) for _, e, _, status in rows[1:-1]} == {("true", "unconfirmed")}
    assert len({at for at, _, _, _ in rows[1:-1]}) == len(rows) - 2   # one row per valid time
    assert {str(at) for _, e, at in masks(calls, "127.0.0.1") if e} == {at for at, _, _, _ in rows[1:-1]}
    assert done.stdout.rstrip().endswith("done, with switches that did not arrive")
    labels_hold(state)


def test_a_post_choco_refused_everywhere_has_no_row(site):
    """choco failed for every target, so no node can hold that post: it has no row."""
    run, state = site
    fail = state / "choco-fail"
    fail.write_text("#!/bin/sh\ncase \"$*\" in *'\"enabled\": true'*) exit 1;; esac\nexec \"$REAL\" \"$@\"\n")
    fail.chmod(0o755)
    done, calls, rows = run(CHOCO=str(fail), REAL=str(state / "choco"))
    assert done.returncode == 1 and "mask true DID NOT ARRIVE" in done.stdout
    assert [(e, status) for _, e, _, status in rows] == [("false", "confirmed"), ("false", "confirmed")]


def test_a_schedule_with_another_header_switches_nothing(site):
    run, state = site
    (state / "schedule.csv").write_text("valid_at_time_ns,enabled,posted_time_ns\n1,true,0\n")
    done, calls, rows = run()
    assert done.returncode == 2 and "nothing was switched" in done.stdout and calls == []


def test_without_nodes_nothing_is_read_back(site):
    run, state = site
    done, calls, rows = run(lose={"cx/127.0.0.2 dtv_mask_enabled true": -1}, NODES="")
    assert done.returncode == 0 and "NODES is not set" in done.stdout
    assert [(e, status) for _, e, _, status in rows] == \
        [("false", "confirmed"), ("true", "confirmed"), ("false", "confirmed")]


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
    assert [r[1] for r in rows] == ["false"]                        # written before the schedule froze
    assert [e for _, e, _ in masks(calls, "127.0.0.1")] == [False, True, False]   # no further blocks after it
    for node in NODES:
        config = json.loads((state / f"{node}.json").read_text())
        assert config["dtv_mask_enabled"]["enabled"] is False and config["dtv_write_enabled"] == {"enabled": False}
