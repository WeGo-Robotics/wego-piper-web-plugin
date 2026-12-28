"""`handover-switch` — 한 팔이 "움직였다가 시작 자세로 돌아와 멈췄다" 를 가려내는 판정."""

from __future__ import annotations

import importlib.util
from pathlib import Path

PLUGIN = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("handover_main", PLUGIN / "main.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


REST = {"joint1": 0.0, "joint2": -100.0, "joint3": 100.0, "joint4": 0.0, "joint5": 30.0, "joint6": 0.0}


def _run(watch, poses, hz=10.0):
    """표본을 차례로 넣어 처음 끝났다고 한 번호를 돌려준다(없으면 None)."""
    for i, p in enumerate(poses):
        if watch.feed(i / hz, {**REST, **p}):
            return i
    return None


def _watch():
    return _load().DoneWatch(home_tol=12, moved_min=20, settle_s=1.0, still_eps=1.5)


def test_it_does_not_finish_before_the_arm_has_moved():
    assert _run(_watch(), [{}] * 60) is None                       # 가만히 서 있기만 — 시작하자마자 전환하지 않는다


def test_it_finishes_after_the_arm_leaves_and_returns_and_stays_still():
    out = [{"joint2": -100 + 3 * i} for i in range(30)]            # 나갔다가
    back = [{"joint2": -10 - 3 * i} for i in range(30)]            # 돌아오고
    still = [{"joint2": -100}] * 30                                # 멈춘다
    got = _run(_watch(), out + back + still)
    assert got is not None and got >= 60 + 9                       # 멈춘 지 1초(10표본) 가까이 된 뒤에야


def test_it_waits_while_the_arm_is_still_moving_near_home():
    out = [{"joint2": -100 + 3 * i} for i in range(30)]
    wobble = [{"joint2": -100 + (i % 2) * 4} for i in range(40)]  # 집 근처지만 계속 흔들린다
    assert _run(_watch(), out + wobble) is None


def test_it_does_not_finish_when_the_arm_stops_far_from_home():
    out = [{"joint2": -100 + 3 * i} for i in range(30)]
    assert _run(_watch(), out + [{"joint2": -10}] * 40) is None


def test_the_wrist_does_not_block_arrival_but_must_be_still():
    out = [{"joint2": -100 + 3 * i} for i in range(30)]
    back = [{"joint2": -100}] * 5
    wrist_off = [{"joint2": -100, "joint4": 18}] * 30              # 손목만 시작과 18 다름 — 도착으로 본다
    assert _run(_watch(), out + back + wrist_off) is not None


def test_the_manifest_is_valid():
    from piper_plugin.manifest import load_manifest

    m = load_manifest(PLUGIN)
    assert m.name == "handover-switch"


def _bare(ckpt_a="", ckpt_b="", policies=None):
    mod = _load()
    p = object.__new__(mod.HandoverSwitch)
    p.ckpt_a, p.ckpt_b, p.note = ckpt_a, ckpt_b, ""
    p._pol = {"policies": policies or {}}
    p.log = type("L", (), {"info": lambda *a, **k: None})()
    return p


def test_roles_are_found_by_checkpoint_path_whatever_the_policy_names_are():
    p = _bare("/m/a", "/m/b", {"main": "/m/a/", "second": "/m/b"})        # 끝의 / 는 무시
    assert p._roles() == ("main", "second")


def test_roles_wait_when_a_chosen_checkpoint_is_not_loaded():
    p = _bare("/m/a", "/m/b", {"main": "/m/a"})
    assert p._roles() is None and "체크포인트" in p.note


def test_roles_fall_back_to_the_names_A_and_B_when_no_checkpoint_is_chosen():
    assert _bare(policies={"A": "/x", "B": "/y"})._roles() == ("A", "B")
    assert _bare(policies={"main": "/x"})._roles() is None


class _R:
    ok, status = True, 200


def _machine():
    """A→B→A 되풀이를 확인하는 가짜 — 팔 상태와 `active` 를 시험이 직접 넣는다."""
    mod = _load()
    p = object.__new__(mod.HandoverSwitch)
    mk = lambda: mod.DoneWatch(12, 20, 1.0, 1.5)
    p.watch, p.dry = {"a": mk(), "b": mk()}, False
    p.a, p.b, p.phase, p.cycles, p.note, p.active = "main", "policy_2", "waiting", 0, "", "main"
    p._t_phase, p._grace, p._policy_at = 0.0, (0.0, ""), 0.0
    p._pol = {"running": True, "policies": {"main": "/x", "policy_2": "/y"}}
    p.ckpt_a, p.ckpt_b = "/x", "/y"
    p.log = type("L", (), {"info": lambda *a, **k: None, "warning": lambda *a, **k: None})()
    p.sleep = lambda s: None
    p.joints = dict(REST)
    p.calls = []
    p.robot = type("Rb", (), {"set_policy": lambda s, n: (p.calls.append(n), p.__dict__.update(active=n), _R())[2],
                               "hold": lambda s, on=True: p.calls.append("hold")})()
    p._arm_joints = lambda side: p.joints
    return p


def _drive(p, side_moves, t0):
    """한 팔이 나갔다 돌아와 멈추는 시간표를 흘려 보낸다."""
    t = t0
    for i in range(30):                                 # 나감
        p.joints = {**REST, "joint2": -100 + 3 * i}; t += 0.1; p._running(t)
    for i in range(30):                                 # 돌아옴
        p.joints = {**REST, "joint2": -10 - 3 * i}; t += 0.1; p._running(t)
    for _ in range(25):                                 # 멈춤
        p.joints = dict(REST); t += 0.1; p._running(t)
    return t


def test_the_loop_goes_a_then_b_then_back_to_a_without_stopping_the_inference():
    p = _machine()
    p._waiting(0.0)
    assert p.phase == "a_running"
    t = _drive(p, "left", 0.0)
    assert p.calls == ["policy_2"] and p.phase == "b_running"
    t = _drive(p, "right", t)
    assert p.calls == ["policy_2", "main"] and p.phase == "a_running" and p.cycles == 1
    _drive(p, "left", t)                                # 다음 회차도 이어진다
    assert p.calls[-1] == "policy_2" and p.cycles == 1 and p.phase == "b_running"
    assert "stop_inference" not in p.calls


def test_it_waits_a_few_seconds_while_the_wrapper_is_still_swapping_the_policy():
    p = _machine()
    p._waiting(0.0)
    p.robot.set_policy = lambda n: (p.calls.append(n), _R())[1]     # active 는 아직 옛 이름
    p._switch_to("policy_2", "b_running", 1.0)
    p.active = "main"
    p._running(2.0)                                                  # 1초 뒤 — 기다린다
    assert p.phase == "b_running"
    p._running(7.0)                                                  # 6초가 지나도 옛 이름이면 손으로 바뀐 것으로 본다
    assert p.phase == "waiting" or p.phase != "b_running"


def test_a_hand_picked_b_is_watched_and_returns_to_a():
    p = _machine()
    p.active = "policy_2"                                  # 사람이 B 를 골랐다
    p._waiting(0.0)
    assert p.phase == "b_running"
    _drive(p, "right", 0.0)
    assert p.calls == ["main"] and p.cycles == 1 and p.phase == "a_running"


def test_a_long_wait_neither_holds_nor_gives_up():
    p = _machine()
    p._waiting(0.0)
    p._running(10_000.0)                                   # 아무리 오래 걸려도 계속 본다
    assert p.phase == "a_running" and p.calls == []
