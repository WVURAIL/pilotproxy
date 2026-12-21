"""Pipelines on one machine at the real frame rate: pilots send to the sister pipelines over loopback UDP, by
multicast or by a unicast fan-out list, and each pipeline runs its network and frame-clocked threads. Also the
bundle roles, the channel membership and the preflight check."""
import hashlib
import json

import pytest

from pilotproxy.relay import messages as msg
from pilotproxy.relay import node as nd
from pilotproxy.relay import preflight
from test_receiver import BUNDLE, EPOCH, HASH, N_F, PILOT_BINS, ROLES, WORDS, profile

START, PIPELINES = 1000, 4
LISTS = [tuple(k for k in range(2048, 4096) if k % PIPELINES == p) for p in range(PIPELINES)]
OTHER_ROW = (2**63, 1)  # a dtv_stat row the publisher must not read
MULTICAST = nd.multicast_available()


def detector(c):
    """dtv_stat pair of channel c's pilot: keeps, flags, the boundary, d_rho = 0 and untested."""
    def pair(frame):
        if c == 24 and frame % 11 == 0:
            return msg.UNTESTED_PAIR
        if c == 18 and frame % 13 == 0:
            return (5, 0)
        d = 2**40 + frame
        u = WORDS[c] >> 16
        return [(u * d + 1, d), (u * d, d), (2 * u * d, d), (d // 2, d), (u * d - 1, d)][(frame * 7 + c) % 5]
    return pair


def stat_of(freqs):
    pilots = {k: detector(c) for c, k in PILOT_BINS.items()}
    return lambda frame: [pilots[k](frame) if k in pilots else OTHER_ROW for k in freqs]


def expected(c, f):
    return {msg.KEEP: msg.KEPT, msg.FLAG: msg.DTV | msg.REJECT_BIT,
            msg.NO_DECISION: msg.UNDECIDED | msg.REJECT_BIT}[msg.decide(detector(c)(f), WORDS[c])]


def run(frames, multicast, events=None, port=35200, **kwargs):
    released = {i: [] for i in range(PIPELINES)}
    pipes = nd.cluster(msg.PATHFINDER, EPOCH, LISTS, ROLES, HASH, stat_of, multicast=multicast,
                       port=port + (0 if multicast else 50), **kwargs)
    for i, p in enumerate(pipes):
        p.receiver.on_release = lambda s, st, tw, tr, ta, i=i: released[i].append((s // N_F, st, tr - tw))
    nd.run(pipes, frames, START, events)
    return pipes, released


def test_a_failed_worker_fails_the_run():
    """A release callback that raises on one pipeline: run stops every pipeline and raises it, rather than
    returning with the frame still queued."""
    pipes = nd.cluster(msg.PATHFINDER, EPOCH, LISTS, ROLES, HASH, stat_of, multicast=False, port=35400,
                       period=0.01)

    def fail(s, *_):
        if s // N_F >= START + 5:
            raise RuntimeError("callback failed")
    pipes[1].receiver.on_release = fail
    with pytest.raises(RuntimeError, match="callback failed"):
        nd.run(pipes, 40, START)
    assert all(p.stop.is_set() for p in pipes)
    ok = nd.cluster(msg.PATHFINDER, EPOCH, LISTS, ROLES, HASH, stat_of, multicast=False, port=35450, period=0.01)
    nd.run(ok, 10, START)


transports = [pytest.param(True, marks=pytest.mark.skipif(not MULTICAST, reason="no loopback multicast")), False]


def only_start_up_refusals(receiver):
    """A pilot's first packet can reach a pipeline whose clock thread has not yet written its first frame, when
    the host is busy. It is refused, and its decision comes again in the next packet, which the tests assert frame
    by frame. No other refusal is allowed."""
    return receiver.refused == ({"ahead": receiver.unstarted} if receiver.unstarted else {})


@pytest.mark.parametrize("multicast", transports, ids=["multicast", "unicast"])
def test_every_pipeline_releases_every_frame_with_its_pilot_s_decision(multicast):
    pipes, released = run(80, multicast)
    holds = []
    for i, p in enumerate(pipes):
        assert p.receiver.local == [18, 24, 29] and only_start_up_refusals(p.receiver)
        for f, st, hold in released[i]:
            assert st == {c: expected(c, f) for c in (18, 24, 29)}
            holds.append(hold)
        assert len(released[i]) >= 78  # the last frames may still be waiting when the run stops
        assert p.dropped == 0
    holds.sort()
    print(f"hold from write to release: median {1e3 * holds[len(holds) // 2]:.2f} ms, max {1e3 * holds[-1]:.2f} ms")
    assert holds[-1] < 2 * msg.FRAME_SECONDS


def test_pilots_are_bound_as_the_detector_binds_them():
    pipes = nd.cluster(msg.PATHFINDER, EPOCH, LISTS, ROLES, HASH, stat_of, multicast=False, port=35300)
    owners = {c: [p.name for p in pipes if c in p.bound] for c in (18, 24, 29, 37)}
    assert owners == {18: ["gpu3"], 24: ["gpu3"], 29: ["gpu1"], 37: []}  # the control is bound but not relayed
    assert pipes[3].dest[18] == [(nd.LOOPBACK, 35300 + j) for j in (0, 1, 2)]
    for p in pipes:
        p.close()


def test_silent_pilot_puts_its_channel_in_link_down_and_never_holds_the_writer():
    def stop():
        pipes_box[0][1].publishing = False  # channel 29's pilot
    pipes_box = []
    released = {i: [] for i in range(PIPELINES)}
    pipes = nd.cluster(msg.PATHFINDER, EPOCH, LISTS, ROLES, HASH, stat_of, multicast=False, port=35400)
    pipes_box.append(pipes)
    for i, p in enumerate(pipes):
        p.receiver.on_release = lambda s, st, tw, tr, ta, i=i: released[i].append((s // N_F - START, st, tr - tw))
    nd.run(pipes, 60, START, {1: {30: stop}})
    for i in (0, 2, 3):
        codes = {f: st[29] for f, st, _ in released[i]}
        assert all(codes[f] == expected(29, START + f) for f in range(3, 29))
        assert {codes[f] for f in range(32, 58)} == {msg.LINK_DOWN | msg.REJECT_BIT}
        assert all(st[18] == expected(18, START + f) for f, st, _ in released[i] if 3 <= f < 58)
        assert max(h for _, _, h in released[i]) < 3 * msg.FRAME_SECONDS
        assert pipes[i].receiver.counts[msg.TIMEOUT] <= 3  # the frames waiting when the pilot stopped
        assert len(released[i]) >= 58


def test_permanent_list_masks_a_listed_pilot_s_channel():
    permanent = frozenset({PILOT_BINS[29], 2870, 2049})
    roles = msg.bundle_roles(BUNDLE, permanent)
    pipes = nd.cluster(msg.PATHFINDER, EPOCH, LISTS, roles, HASH, stat_of, multicast=False, port=35500,
                       permanent=permanent)
    rows = {i: [] for i in range(PIPELINES)}
    for i, p in enumerate(pipes):
        p.receiver.on_release = lambda s, st, tw, tr, ta, i=i, p=p: rows[i].append((s // N_F, st, p.receiver.decision_frame(st)))
    nd.run(pipes, 30, START)
    assert not any(29 in p.bound for p in pipes)
    for i, p in enumerate(pipes):
        assert p.receiver.local == [18, 24]
        f, st, row = rows[i][-1]
        for k, code in zip(p.coarse_freq, row):
            channels = msg.bin_channels(msg.PATHFINDER, k)
            if k in permanent or 29 in channels:
                assert code == msg.MASKED | msg.REJECT_BIT
            elif {18, 24} & set(channels):
                (c,) = {18, 24} & set(channels)
                assert code == expected(c, f)
            else:
                assert code == msg.NOT_RELAYED


def test_unicast_port_is_bound_once():
    first = nd.receive_socket(35650)
    with pytest.raises(OSError):
        nd.receive_socket(35650)
    first.close()


def test_receive_sockets_split_the_groups():
    if not MULTICAST:
        pytest.skip("no loopback multicast")
    socks = nd.receive_sockets(35600, [msg.group(c) for c in range(14, 37)])
    assert len(socks) == 2  # 23 groups, at most 20 per socket
    for s in socks:
        s.close()


def test_multicast_pipelines_with_no_group_open_no_socket_and_share_the_host():
    # each pipeline holds only its own pilot bin: no group to join, so nothing binds the port
    lists = [(PILOT_BINS[29],), (PILOT_BINS[18],)]
    pipes = nd.cluster(msg.PATHFINDER, EPOCH, lists, ROLES, HASH, stat_of, multicast=True, port=35680)
    released = {i: [] for i in range(len(pipes))}
    for i, p in enumerate(pipes):
        assert p.rx == []
        p.receiver.on_release = lambda s, st, tw, tr, ta, i=i: released[i].append((s // N_F, st))
    nd.run(pipes, 12, START)
    for i, c in enumerate((29, 18)):
        assert pipes[i].receiver.local == [c]
        assert len(released[i]) >= 10
        assert all(st == {c: expected(c, f)} for f, st in released[i])  # the local feed decides every frame


def test_group_of_each_channel():
    assert msg.group(14) == "239.77.0.14" and msg.group(36, "239.1.2.250") == "239.1.3.30"


def test_bundle_roles():
    bundle = dict(profiles=[profile(18, 2531), profile(24, 2715, power_limit_multiplier_q16=90000),
                            profile(37, 3115, status="control"), profile(29, 2869, status="pending_campaign")])
    roles = msg.bundle_roles(bundle, frozenset({2869}))
    assert roles.words == {18: 70000, 24: 90000} and roles.masked == {29}
    assert roles.pilots == {18: 2531, 24: 2715, 37: 3115}
    with pytest.raises(ValueError, match="pending_campaign"):
        msg.bundle_roles(bundle)
    old = profile(18, 2531)
    old["fine_calibration"]["decision_version"] = "fine_decision_v2"
    with pytest.raises(ValueError, match="fine_decision_v3"):
        msg.bundle_roles(dict(profiles=[old]))
    with pytest.raises(ValueError, match="receiver_channel_id"):
        msg.bundle_roles(dict(profiles=[profile(18, None)]))
    only = profile(18, 2531, power_limit_multiplier_q16=90000)  # the word without cfar_multiplier_q16, as in Kotekan
    del only["fine_calibration"]["cfar_multiplier_q16"]
    assert msg.bundle_roles(dict(profiles=[only])).words == {18: 90000}


def test_bundle_roles_with_mask_control():
    """mask_control relays the control like a calibrated channel; without it the control is only bound."""
    control = profile(37, 3115, status="control", power_limit_multiplier_q16=76891)
    bundle = dict(profiles=[profile(18, 2531), control])
    assert msg.bundle_roles(bundle) == msg.Roles({18: 70000}, frozenset(), {18: 2531, 37: 3115})
    assert msg.bundle_roles(bundle, mask_control=True) == msg.Roles({18: 70000, 37: 76891}, frozenset(),
                                                                    {18: 2531, 37: 3115})
    assert msg.bundle_roles(bundle, frozenset({3115})).masked == frozenset()
    assert msg.bundle_roles(bundle, frozenset({3115}), True) == msg.Roles({18: 70000}, frozenset({37}), {18: 2531})
    control["fine_calibration"]["decision_version"] = "fine_decision_v2"
    assert 37 not in msg.bundle_roles(bundle).words
    with pytest.raises(ValueError, match="fine_decision_v3"):
        msg.bundle_roles(bundle, mask_control=True)


@pytest.mark.parametrize("multicast", transports, ids=["multicast", "unicast"])
def test_masked_control_reaches_its_sisters(multicast):
    roles = msg.bundle_roles(BUNDLE, mask_control=True)
    word = roles.words[37]

    def stat(freqs):
        rows = stat_of(freqs)
        return lambda f: [detector(29)(f) if k == 3115 else row for k, row in zip(freqs, rows(f))]

    released = {i: [] for i in range(PIPELINES)}
    pipes = nd.cluster(msg.PATHFINDER, EPOCH, LISTS, roles, HASH, stat, multicast=multicast,
                       port=35700 + (0 if multicast else 50))
    assert [p.name for p in pipes if 37 in p.bound] == ["gpu3"]
    for i, p in enumerate(pipes):
        p.receiver.on_release = lambda s, st, tw, tr, ta, i=i: released[i].append((s // N_F, st))
    nd.run(pipes, 40, START)
    want = {msg.KEEP: msg.KEPT, msg.FLAG: msg.DTV | msg.REJECT_BIT, msg.NO_DECISION: msg.UNDECIDED | msg.REJECT_BIT}
    for i, p in enumerate(pipes):
        assert p.receiver.local == [18, 24, 29, 37] and only_start_up_refusals(p.receiver)
        assert len(released[i]) >= 38
        assert all(st[37] == want[msg.decide(detector(29)(f), word)] for f, st in released[i])


def test_bin_channels_are_exact():
    pathfinder = {k: msg.bin_channels(msg.PATHFINDER, k) for k in range(4096)}
    straddling = [k for k, cs in pathfinder.items() if len(cs) == 2]
    assert len(straddling) == 23 and straddling[0] == 2437 and pathfinder[2437] == (14, 15)
    assert msg.bin_channels(msg.CHIME_UPGRADE, 768) == (18, 19)  # its center is the 500 MHz edge
    assert sum(len(msg.bin_channels(msg.CHIME_UPGRADE, f)) == 2 for f in range(1024)) == 23
    assert all(len(msg.bin_channels(msg.PATHFINDER, k)) == 1 for k in PILOT_BINS.values())
    chime_pilots = {c: round((800 - (470 + 6 * (c - 14) + 0.309441)) / 0.390625) for c in range(14, 38)}
    assert {c: f for c, f in chime_pilots.items() if len(msg.bin_channels(msg.CHIME_UPGRADE, f)) == 2} == {
        15: 829, 18: 783, 26: 660, 29: 614, 32: 568}
    assert all(c in msg.bin_channels(msg.CHIME_UPGRADE, f) for c, f in chime_pilots.items())


def test_preflight_checks_the_deployment(tmp_path, capsys):
    """preflight names a pilot on no node or on two, a relay_bundle_hash that is not the installed bundle's, a
    channel outside 14 to 37 and parameters that break a constraint."""
    bundle, weights = tmp_path / "pilot_profiles.json", tmp_path / "weights.bin"
    bundle.write_text(json.dumps(BUNDLE))
    weights.write_bytes(bytes(range(256)))
    lists = tmp_path / "f.json"

    def check(freqs, *options):
        lists.write_text(json.dumps(freqs))
        return preflight.main([str(bundle), str(lists), *options])

    pilots = [2531, 2715, 2869]
    assert check([pilots, [2048]]) == 0
    assert check({"cx01/gpu0": pilots, "cx01/gpu1": [2048]}) == 0
    assert check([pilots[:2], [2048]]) == 1  # 29 on no node
    assert "channel 29: pilot coarse_freq 2869 is on no node" in capsys.readouterr().out
    assert check([pilots, [2869]]) == 1  # 29 on two nodes
    installed = int.from_bytes(hashlib.sha256(bundle.read_bytes() + weights.read_bytes()).digest()[:8], "big")
    assert msg.bundle_hash(str(bundle), str(weights)) == installed
    assert check([pilots], "--bundle-hash", f"{installed:016x}") == 0
    assert check([pilots], "--bundle-hash", f"{installed ^ 1:016x}") == 1
    assert check([pilots], "--spare", "4") == 1
    assert check([pilots]) == 0  # the control is not relayed, so its pilot need not be held
    assert check([pilots], "--mask-control") == 1
    assert "channel 37: pilot coarse_freq 3115 is on no node" in capsys.readouterr().out
    assert check([pilots + [3115]], "--mask-control") == 0
    capsys.readouterr()
    channel_38 = profile(38, 2048, power_limit_multiplier_q16=1 << 16)
    bundle.write_text(json.dumps(dict(profiles=BUNDLE["profiles"] + [channel_38])))
    assert check([pilots]) == 2
    assert "outside 14 to 37" in capsys.readouterr().err


def test_preflight_refuses_a_key_or_a_freq_given_twice_and_names_a_moved_pilot(tmp_path, capsys):
    bundle, lists = tmp_path / "pilot_profiles.json", tmp_path / "f.json"
    bundle.write_text(json.dumps(BUNDLE))
    lists.write_text(json.dumps([[2531, 2715, 2869], [2048]]))
    assert preflight.main([str(bundle), str(lists), "--instrument", "pathfinder"]) == 0
    lists.write_text('{"cx01/gpu0": [2531, 2715, 2869], "cx01/gpu0": [2048]}')
    assert preflight.main([str(bundle), str(lists)]) == 2
    assert "key ['cx01/gpu0'] given twice" in capsys.readouterr().err
    lists.write_text(json.dumps([[2531, 2715, 2869, 2869], [2048]]))
    assert preflight.main([str(bundle), str(lists)]) == 2
    assert "coarse_freq names [2869] more than once" in capsys.readouterr().err
    lists.write_text(json.dumps([[2531, 2715, 2870], [2048]]))
    moved = dict(profiles=[dict(r, receiver_channel_id=2870) if r["physical_channel"] == 29 else r
                           for r in BUNDLE["profiles"]])
    bundle.write_text(json.dumps(moved))
    assert preflight.main([str(bundle), str(lists)]) == 0  # without --instrument the location is not checked
    assert preflight.main([str(bundle), str(lists), "--instrument", "pathfinder"]) == 1
    assert "channel 29: receiver_channel_id 2870 is not its pilot bin 2869" in capsys.readouterr().out


def test_preflight_fails_a_bundle_that_relays_no_channel(tmp_path, capsys):
    """Nothing to check is not a pass: a bundle with no profile, one whose pilots are all in P, and the
    frequency lists given as the bundle."""
    bundle, lists = tmp_path / "pilot_profiles.json", tmp_path / "f.json"
    lists.write_text(json.dumps({"cx01/gpu0": [2531, 2715, 2869], "cx01/gpu1": [2048]}))
    bundle.write_text(json.dumps(dict(profiles=[])))
    assert preflight.main([str(bundle), str(lists)]) == 1
    assert "the bundle relays no channel" in capsys.readouterr().out
    bundle.write_text(json.dumps(BUNDLE))
    assert preflight.main([str(bundle), str(lists)]) == 0
    assert preflight.main([str(bundle), str(lists), "--permanent", "2531", "2715", "2869"]) == 1
    assert "the bundle relays no channel" in capsys.readouterr().out
    assert preflight.main([str(lists), str(lists)]) == 2  # the frequency lists as the bundle
    assert "not a pilot_profiles.json" in capsys.readouterr().err
    lists.write_text(json.dumps([[2531, 2715, 2869], [2048]]))
    assert preflight.main([str(lists), str(lists)]) == 2  # a list of lists
    assert preflight.main([str(bundle), str(bundle)]) == 2  # the bundle as the frequency lists
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("profiles, reason", [
    (BUNDLE["profiles"] + [profile(29, 2870, power_limit_multiplier_q16=1 << 16)], "twice"),
    (BUNDLE["profiles"] + [profile(30, PILOT_BINS[29], power_limit_multiplier_q16=1 << 16)], "twice"),
    (BUNDLE["profiles"] + [profile(20, 2600, status="control")], "only 37"),
    (BUNDLE["profiles"][:3] + [profile(37, 3115)], "only 37"),
], ids=["physical-channel", "receiver-channel-id", "control-20", "calibrated-37"])
def test_bundle_is_refused_where_the_detector_refuses_it(profiles, reason, tmp_path, capsys):
    with pytest.raises(ValueError, match=reason):
        msg.bundle_roles(dict(profiles=profiles))
    (tmp_path / "b.json").write_text(json.dumps(dict(profiles=profiles)))
    (tmp_path / "f.json").write_text(json.dumps([[2531, 2715, 2869]]))
    assert preflight.main([str(tmp_path / "b.json"), str(tmp_path / "f.json")]) == 2
    assert reason in capsys.readouterr().err
