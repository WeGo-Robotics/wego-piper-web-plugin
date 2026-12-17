"""tracker — 시뮬 녹화에서 실제로 관찰한 녹화 상태 순서로 시험한다."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracker import Tracker  # noqa: E402


def S(state, phase, ep):
    return {"state": state, "phase": phase, "current_episode": ep}


def run(seq):
    t = Tracker()
    out = []
    for s in seq:
        out += t.update(s)
    return out, t


def test_normal_three_episodes_with_rerecord():
    # 시뮬 시험 그대로: 0 → 1(안 움직임) → 리셋 중 [다시 찍기] → 1 → 2 → 끝(state idle, phase recording)
    seq = [S("running", "idle", 0), S("running", "recording", 0), S("running", "resetting", 0),
           S("running", "recording", 1), S("running", "resetting", 1), S("running", "recording", 1),
           S("running", "resetting", 1), S("running", "recording", 2), S("idle", "recording", 2)]
    ev, t = run(seq)
    assert ev == [("new",), ("start", 0, False), ("finish", 0, False),
                  ("saved", 0), ("start", 1, False), ("finish", 1, False),
                  ("rerecord", 1), ("start", 1, False), ("finish", 1, False),
                  ("saved", 1), ("start", 2, False), ("finish", 2, True), ("saved", 2), ("end", 2, True)]
    assert t.phase == "idle"


def test_crash_aborts_without_finish():
    ev, _ = run([S("running", "recording", 0), S("error", "recording", 0)])
    assert ev == [("start", 0, True), ("abort", 0), ("end", 0, False)]


def test_started_mid_recording_is_partial():
    ev, _ = run([S("running", "recording", 3)])
    assert ev == [("start", 3, True)]


def test_started_before_recording_is_not_partial():
    ev, _ = run([S("idle", "idle", 0), S("running", "recording", 0)])
    assert ev == [("new",), ("start", 0, False)]


def test_last_episode_via_saving_done():
    ev, _ = run([S("idle", "idle", 0), S("running", "recording", 0), S("running", "saving", 0), S("running", "done", 0)])
    assert ev == [("new",), ("start", 0, False), ("finish", 0, True), ("saved", 0), ("end", 0, True)]


def test_missed_reset_line_still_closes_episode():
    ev, _ = run([S("idle", "idle", 0), S("running", "recording", 0), S("running", "recording", 1)])
    assert ev == [("new",), ("start", 0, False), ("finish", 0, False), ("saved", 0), ("start", 1, False)]


def test_stop_during_reset_ends_recording_once():
    # 정지(escape)를 리셋 시간에 누르면 phase 는 resetting 에 멈추고 state 만 idle 이 된다
    ev, _ = run([S("idle", "idle", 0), S("running", "recording", 0), S("running", "resetting", 0),
                 S("idle", "resetting", 0), S("idle", "resetting", 0)])
    assert ev == [("new",), ("start", 0, False), ("finish", 0, False), ("saved", 0), ("end", 0, True)]


def test_crash_during_reset_is_not_saved():
    ev, _ = run([S("idle", "idle", 0), S("running", "recording", 0), S("running", "resetting", 0), S("error", "resetting", 0)])
    assert ev == [("new",), ("start", 0, False), ("finish", 0, False), ("end", 0, False)]


def test_can_rerecord_only_in_reset():
    t = Tracker()
    t.update(S("idle", "idle", 0)); t.update(S("running", "recording", 0))
    assert not t.can_rerecord
    t.update(S("running", "resetting", 0))
    assert t.can_rerecord
    t.update(S("running", "recording", 1))
    assert not t.can_rerecord
