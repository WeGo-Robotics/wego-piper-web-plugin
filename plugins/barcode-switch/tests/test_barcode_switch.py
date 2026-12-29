"""`barcode-switch` — QR 번호에 맞는 정책으로 바꾸는 흐름."""

from __future__ import annotations

import importlib.util
from pathlib import Path

PLUGIN = Path(__file__).resolve().parents[1]
REST = {"joint1": 0.0, "joint2": -100.0, "joint3": 100.0, "joint4": 0.0, "joint5": 30.0, "joint6": 0.0}


def _load():
    spec = importlib.util.spec_from_file_location("barcode_switch_main", PLUGIN / "main.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _R:
    ok, status = True, 200


class _Det:
    def __init__(self, objects):
        self.objects = objects


def _seen(code, size):
    return {"code": code, "bbox": [0, 0, size, size]}


def _machine():
    mod = _load()
    p = object.__new__(mod.BarcodeSwitch)
    mk = lambda: mod.DoneWatch(12, 20, 1.0, 1.5)
    p.watch, p.dry = {"a": mk(), "b": mk()}, False
    p.ckpt_a, p.table = "/a", {"ITEM-01": "/red", "ITEM-02": "/yellow"}
    p.a, p.names, p.code, p.area, p._b = "", {}, "", 0.0, ""
    p.phase, p.cycles, p.note, p.active = "waiting", 0, "", "main"
    p._t_phase, p._grace, p._policy_at = 0.0, (0.0, ""), 0.0
    p._pol = {"running": True, "policies": {"main": "/a", "p2": "/red/", "p3": "/yellow"}}
    p.log = type("L", (), {"info": lambda *a, **k: None, "warning": lambda *a, **k: None})()
    p.sleep = lambda s: None
    p.joints, p.seen, p.calls = dict(REST), [], []
    p.robot = type("Rb", (), {"set_policy": lambda s, n: (p.calls.append(n), p.__dict__.update(active=n), _R())[2],
                               "hold": lambda s, on=True: p.calls.append("hold")})()
    p._arm_joints = lambda side: p.joints
    p.detections = lambda name, fresh_s=None: _Det(p.seen)
    return p


def _drive(p, t, seen=()):
    """한 팔이 나갔다 돌아와 멈춘다. `seen` 은 팔이 나가 있는 동안 카메라에 보이는 것."""
    def step(t):
        if p.phase.endswith("_running"):                # 실제 루프도 이 단계에서만 `_running` 을 부른다
            p._running(t)
    for i in range(30):
        p.joints, p.seen = {**REST, "joint2": -100 + 3 * i}, list(seen); t += 0.1; step(t)
    for i in range(30):
        p.joints, p.seen = {**REST, "joint2": -10 - 3 * i}, []; t += 0.1; step(t)
    for _ in range(25):
        p.joints = dict(REST); t += 0.1; step(t)
    return t


def test_the_code_picks_the_policy_and_it_returns_to_a():
    p = _machine()
    p._waiting(0.0)
    t = _drive(p, 0.0, [_seen("ITEM-02", 100)])
    assert p.calls == ["p3"] and p.phase == "b_running"
    t = _drive(p, t)
    assert p.calls == ["p3", "main"] and p.cycles == 1 and p.code == ""
    _drive(p, t, [_seen("ITEM-01", 100)])
    assert p.calls[-1] == "p2"


def test_the_last_code_read_wins_over_an_earlier_bigger_one():
    p = _machine()
    p._waiting(0.0)
    t = 0.0
    for i in range(30):                                     # 팔이 나가 있는 동안: 먼저 큰 ITEM-01, 나중에 작은 ITEM-02
        p.joints = {**REST, "joint2": -100 + 3 * i}
        p.seen = [_seen("ITEM-01", 200)] if i < 15 else [_seen("ITEM-02", 60)]
        t += 0.1
        p._running(t)
    assert p.code == "ITEM-02"


def test_the_biggest_code_in_one_frame_wins():
    p = _machine()
    p._waiting(0.0)
    _drive(p, 0.0, [_seen("ITEM-01", 40), _seen("ITEM-02", 200)])
    assert p.calls == ["p3"]


def test_without_a_code_it_holds_instead_of_switching():
    p = _machine()
    p._waiting(0.0)
    _drive(p, 0.0, [_seen("UNKNOWN", 100)])
    assert p.calls == ["hold"] and p.phase == "alarm"


def test_it_waits_until_every_chosen_checkpoint_is_loaded():
    p = _machine()
    del p._pol["policies"]["p3"]
    p._waiting(0.0)
    assert p.phase == "waiting" and "ITEM-02" in p.note


def test_the_manifest_is_valid():
    from piper_plugin.manifest import load_manifest

    m = load_manifest(PLUGIN)
    assert m.name == "barcode-switch"
