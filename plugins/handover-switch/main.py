#!/usr/bin/env python3
"""handover-switch — 한 추론에 올려 둔 정책 A·B 를 이어 준다 (A→B 전환, B 가 끝나면 정지).

시작: 추론은 추론 화면에서 사람이 시작한다(체크포인트·팔·카메라·파라미터는 거기서). 설정에서는 어느 체크포인트가
  A(왼팔)·B(오른팔) 역할인지만 목록에서 고른다 — 올려 둔 정책 이름이 무엇이든 체크포인트 경로로 찾는다.
  비워 두면 정책 이름 `A`·`B` 를 찾는다. 팔은 상태를 내는 팔로워(왼·오른)를 자동으로 잡는다.

흐름
  waiting   추론이 돌고 올린 정책에 A·B 가 있고 지금 정책이 A 일 때까지 기다린다
  a_running A 의 팔(왼팔)이 시작 자세에서 `moved_min` 이상 벗어났다가 `home_tol` 안으로 돌아와
            `settle_s` 동안 `still_eps` 안에서 멈추면 → `set_policy(B)`
  b_running B 의 팔(오른팔)이 같은 판정을 통과하면 → `set_policy(A)` 로 돌아가 다음 회차 (끝낸 횟수 +1).
            추론은 멈추지 않는다 — 기존 추론처럼 계속 돌고, 끝내는 것은 사람이 추론 화면에서 정지한다
  시간 제한은 없다 — 끝날 때까지 계속 본다. 팔이 이상하면 사람이 추론 화면에서 정지하거나 E-stop 을 누른다

팔은 직접 움직이지 않는다
(`self.robot.*` REST 와 `self.arm()` 읽기만). 에피소드 사이에 팔을 원점으로 되돌리지 않고 이어 녹화했으므로
"시작 자세" 는 A 를 시작할 때 팔이 있던 자리로 잡는다 — 고정 원점이 아니다. 손목(관절4~6)은 에피소드 끝마다
최대 20 쯤 어긋나서 도착 판정에서 뺀다(정지 판정에는 넣는다).
"""

from __future__ import annotations

import time
from collections import deque

from piper_plugin import Plugin

BODY = ("joint1", "joint2", "joint3")                       # 도착 판정에 쓰는 관절
ALL = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")   # 정지 판정에 쓰는 관절
NAME_A, NAME_B = "A", "B"                                  # 체크포인트를 안 골랐을 때 찾는 정책 이름
SWITCH_GRACE_S = 5.0                                        # 정책을 바꾼 뒤 `active` 가 따라오길 기다리는 시간
STALE_S = 1.0                                               # 이보다 낡은 팔 상태는 모른다고 본다


def _norm(path) -> str:
    """체크포인트 경로 비교용 — 끝의 `/` 를 뗀다."""
    return str(path or "").strip().rstrip("/")


class DoneWatch:
    """팔 하나가 "움직였다가 시작 자세로 돌아와 멈췄다" 를 판정한다 — 시각은 부르는 쪽이 넣는다(시험용)."""

    def __init__(self, home_tol: float, moved_min: float, settle_s: float, still_eps: float):
        self.home_tol, self.moved_min, self.settle_s, self.still_eps = home_tol, moved_min, settle_s, still_eps
        self.start: dict[str, float] | None = None
        self.moved = 0.0            # 시작 자세에서 가장 멀리 갔던 거리
        self.dist = 0.0             # 지금 거리
        self._win: deque[tuple[float, dict[str, float]]] = deque()

    def reset(self) -> None:
        self.start, self.moved, self.dist = None, 0.0, 0.0
        self._win.clear()

    def feed(self, t: float, joints: dict[str, float]) -> bool:
        """한 표본을 넣고, 끝났으면 True."""
        pose = {j: float(joints[j]) for j in ALL if j in joints}
        if self.start is None:
            self.start = pose
        self.dist = max(abs(pose[j] - self.start[j]) for j in BODY if j in pose and j in self.start)
        self.moved = max(self.moved, self.dist)
        self._win.append((t, pose))
        while self._win and t - self._win[0][0] > self.settle_s:
            self._win.popleft()
        if self.moved < self.moved_min or self.dist > self.home_tol:
            return False
        # 창이 settle_s 를 거의 다 덮어야 한다 — 막 돌아온 순간의 한 표본으로 끝내지 않는다
        if t - self._win[0][0] < self.settle_s * 0.9:
            return False
        span = max(max(p[j] for _, p in self._win if j in p) - min(p[j] for _, p in self._win if j in p)
                   for j in ALL if j in pose)
        return span <= self.still_eps


class HandoverSwitch(Plugin):
    def setup(self):
        self.iface = self._follower_ifaces()
        if self.iface is None:
            self.stop("왼팔·오른팔 팔로워를 못 찾았다 — 두 팔이 다 연결돼 상태를 내는지 보라 (robotd)")
        c = self.config
        self.ckpt_a, self.ckpt_b = _norm(c.get("ckpt_a")), _norm(c.get("ckpt_b"))
        if bool(self.ckpt_a) != bool(self.ckpt_b):
            self.stop("체크포인트 A·B 를 둘 다 고르거나 둘 다 비워라 — 비우면 정책 이름 A·B 를 찾는다")
        if self.ckpt_a and self.ckpt_a == self.ckpt_b:
            self.stop("체크포인트 A 와 B 가 같다 — 서로 다른 것을 골라라")
        self.a, self.b = NAME_A, NAME_B                    # 올려 둔 정책에서 찾으면 그 이름으로 바뀐다
        mk = lambda: DoneWatch(float(c["home_tol"]), float(c["moved_min"]), float(c["settle_s"]), float(c["still_eps"]))
        self.watch = {"a": mk(), "b": mk()}
        self.dry = bool(c.get("dry_run"))
        self.interval = 1.0 / max(float(c["poll_hz"]), 1.0)
        self.phase = "waiting"
        self.cycles = 0
        self.note = ""
        self.active = ""
        self._t_phase = 0.0
        self._grace = (0.0, "")
        self._policy_at = 0.0
        self._state_at = 0.0
        self._pol: dict | None = None
        self.log.info("A(왼팔 %s) → B(오른팔 %s) · 접힌 자세 ±%.0f · 정지 %.1f초%s", self.iface["left"], self.iface["right"],
                      float(c["home_tol"]), float(c["settle_s"]), " · 드라이런" if self.dry else "")
        self.state(phase=self.phase, cycles=0, note="")

    def _follower_ifaces(self) -> dict[str, str] | None:
        """상태를 내는 팔로워의 왼·오른 인터페이스 — 팔 슬롯을 사람이 고르지 않아도 되게 한다(추론 화면에 이미 있다)."""
        r = self.api.get("/api/plugins/topics")
        if not r.ok:
            return None
        out: dict[str, str] = {}
        for iface, info in ((r.json() or {}).get("arms") or {}).items():
            if info.get("role") == "follower" and info.get("side") in ("left", "right"):
                out.setdefault(info["side"], iface)
        return out if len(out) == 2 else None

    # ── 읽기 ──

    def _refresh_policy(self, t: float) -> None:
        if t - self._policy_at < 0.5:
            return
        self._policy_at = t
        p = self.robot.policy()
        self._pol = p if (p and p.get("running")) else None
        self.active = str((self._pol or {}).get("active") or "")

    def _roles(self) -> tuple[str, str] | None:
        """올려 둔 정책에서 A·B 역할의 이름을 찾는다 — 체크포인트를 골랐으면 경로로, 아니면 이름 `A`·`B` 로."""
        pols = (self._pol or {}).get("policies") or {}
        if self.ckpt_a:
            by_path = {_norm(v): k for k, v in pols.items()}
            a, b = by_path.get(self.ckpt_a), by_path.get(self.ckpt_b)
            if a and b:
                return a, b
            self._say("추론에 올린 정책에 선택한 체크포인트 A·B 가 다 있어야 한다 (추론 화면의 첫 정책·[+ 함께 올릴 정책])")
            return None
        if NAME_A in pols and NAME_B in pols:
            return NAME_A, NAME_B
        self._say(f"올려 둔 정책 이름에 {NAME_A}·{NAME_B} 가 다 있어야 한다 (지금: {', '.join(sorted(pols)) or '하나뿐'})")
        return None

    def _arm_joints(self, side: str) -> dict[str, float] | None:
        s = self.arm(self.iface[side]).read()
        if s is None or not s.fresh(STALE_S):
            return None
        return s.joints

    def _say(self, text: str) -> None:
        if text != self.note:
            self.note = text
            if text:
                self.log.info("%s", text)

    # ── 단계 ──

    def _go(self, phase: str, t: float) -> None:
        self.phase = phase
        self._t_phase = t
        for w in self.watch.values():
            w.reset()

    def loop(self):
        t = time.monotonic()
        self._refresh_policy(t)
        if self.phase == "waiting":
            self._waiting(t)
        elif self.phase in ("a_running", "b_running"):
            self._running(t)
        elif self.phase in ("alarm", "done"):
            # 추론이 끝났거나, 사람이 유지를 풀었으면(손으로 이어 가겠다는 뜻) 다시 본다
            # (유지를 건 직후 몇 초는 화면 값이 따라오길 기다린다)
            if self._pol is None or (not self._pol.get("holding") and t - self._t_phase > SWITCH_GRACE_S):
                self._go("waiting", t)
        self._publish_state(t)
        rest = self.interval - (time.monotonic() - t)
        if rest > 0:
            self.sleep(rest)

    def _waiting(self, t: float) -> None:
        if self._pol is None:
            self._say("추론이 돌고 있지 않다 — 추론 화면에서 A 정책을 첫 정책으로 시작하면 이어서 본다")
            return
        roles = self._roles()
        if roles is None:
            return
        self.a, self.b = roles
        if self.active == self.b:                           # 손으로 B 를 골랐다 — B 부터 본다
            self._say("")
            self._go("b_running", t)
            self.log.info("B(%s) 부터 본다 — 오른팔이 움직였다 접힌 자세로 돌아와 멈추면 A(%s) 로 돌아간다", self.b, self.a)
            return
        if self.active != self.a:
            self._say(f"지금 정책이 {self.active or '?'} 이다 — A({self.a}) 나 B({self.b}) 여야 한다")
            return
        self._say("")
        self._go("a_running", t)
        self.log.info("A(%s) 시작 — 왼팔이 움직였다 접힌 자세로 돌아와 멈추면 B(%s) 로 바꾼다", self.a, self.b)

    def _running(self, t: float) -> None:
        key, name, side = ("a", self.a, "left") if self.phase == "a_running" else ("b", self.b, "right")
        if self._pol is None:
            self.log.info("추론이 끝났다 — 다시 기다린다")
            self._go("waiting", t)
            return
        until, old = self._grace
        if self.active != name and self.active == old and t < until:
            return                                          # 방금 바꿨다 — 래퍼가 갈아끼우는 중
        if self.active != name:                             # 누가 손으로 바꿨다 — 손대지 않고 처음부터 본다
            self.log.info("정책이 %s 로 바뀌었다 — 처음부터 다시 본다", self.active)
            self._go("waiting", t)
            return
        joints = self._arm_joints(side)
        if joints is None:
            self._say(f"{side} 팔 상태가 안 읽힌다 (robotd·연결)")
            return
        self._say("")
        if self.watch[key].feed(t, joints):
            self._finish(key, t)

    def _finish(self, key: str, t: float) -> None:
        w = self.watch[key]
        if key == "a":
            self.log.info("A 끝 (%.1f초, 최대 이동 %.0f) → B(%s) 로 바꾼다", t - self._t_phase, w.moved, self.b)
            if self.dry:
                self.log.info("드라이런 — 바꾸지 않는다")
                self._go("done", t)
                return
            self._switch_to(self.b, "b_running", t)
        else:
            self.cycles += 1
            self.log.info("B 끝 (%.1f초, 최대 이동 %.0f) → A(%s) 로 돌아가 다음 회차 (%d회 끝)", t - self._t_phase, w.moved,
                          self.a, self.cycles)
            if self.dry:
                self.log.info("드라이런 — 바꾸지 않는다")
                self._go("done", t)
                return
            self._switch_to(self.a, "a_running", t)

    def _switch_to(self, name: str, phase: str, t: float) -> None:
        """정책을 바꾸고 다음 단계로 — 세 번까지 다시 해 보고 안 되면 유지한 채 알린다."""
        for _ in range(3):
            r = self.robot.set_policy(name)
            if r.ok:
                break
            self.sleep(0.5)
        else:
            self._alarm(f"정책을 {name} 로 못 바꿨다 ({r.status}) — 유지한다", t)
            return
        self._go(phase, t)
        self._policy_at = 0.0                               # 확인 — 바로 다시 읽는다
        # 래퍼는 돌던 추론이 끝난 뒤에 갈아끼운다 — 그동안 `active` 가 옛 이름일 수 있다. 몇 초는 기다려 준다
        self._grace = (t + SWITCH_GRACE_S, self.active)

    def _alarm(self, text: str, t: float) -> None:
        self.log.warning("%s", text)
        self.note = text
        if not self.dry:
            self.robot.hold(True)
        self._go("alarm", t)

    def _publish_state(self, t: float) -> None:
        if t - self._state_at < 0.5 and self.phase == self._state.get("phase"):
            return
        self._state_at = t
        key = "a" if self.phase == "a_running" else "b" if self.phase == "b_running" else ""
        w = self.watch.get(key)
        self.state(phase=self.phase, active=self.active, cycles=self.cycles, note=self.note,
                   moved=round(w.moved, 1) if w else 0, home_dist=round(w.dist, 1) if w else 0,
                   elapsed_s=round(t - self._t_phase, 1) if key else 0)


if __name__ == "__main__":
    raise SystemExit(HandoverSwitch.main())
