#!/usr/bin/env python3
"""barcode-switch — QR 번호에 맞는 오른팔 정책으로 바꿔 잇는다 (A → B_<번호> → A …).

시작: 추론은 추론 화면에서 사람이 시작한다 — 첫 정책이 왼팔(A), [+ 함께 올릴 정책] 에 물건별 오른팔 정책들.
  설정에서는 바코드 번호마다 어느 체크포인트인지 고른다(올려 둔 정책 이름은 상관없다, 경로로 찾는다).
  "바코드 읽기" 플러그인이 켜져 있어야 한다(검출 `barcode`).

흐름
  waiting    추론이 돌고 설정한 체크포인트가 다 올라와 있고 지금 정책이 A 일 때까지
  a_running  왼팔이 움직이는 동안 읽힌 번호를 기억한다. 왼팔이 돌아와 멈추면 → 그 번호의 정책으로.
             번호를 하나도 못 읽었으면 유지한 채 알린다 — 사람이 추론 화면에서 맞는 정책을 고르고 유지를 푼다
  b_running  오른팔이 돌아와 멈추면 → A 로 돌아가 다음 물건

번호를 읽자마자 바꾸지 않는다 — 왼팔이 아직 물건을 들고 있다.
번호는 **가장 나중에 읽힌 것**을 쓴다 — 왼팔이 들어 보인 것이 마지막에 읽힌다. 한 화면에 여러 개가 보이면 그중 가장 크게 보이는 것.
팔은 직접 움직이지 않는다. 시간 제한은 없다. 끝내는 것은 사람이 추론 화면에서 정지한다.
"""

from __future__ import annotations

import time
from collections import deque

from piper_plugin import Plugin

BODY = ("joint1", "joint2", "joint3")                       # 도착 판정에 쓰는 관절
ALL = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")   # 정지 판정에 쓰는 관절
SLOTS = 4
DETECTIONS = "barcode"                                      # 바코드 읽기 플러그인의 검출 이름
SWITCH_GRACE_S = 5.0                                        # 정책을 바꾼 뒤 `active` 가 따라오길 기다리는 시간
STALE_S = 1.0                                               # 이보다 낡은 팔 상태·검출은 쓰지 않는다


def _norm(path) -> str:
    return str(path or "").strip().rstrip("/")


class DoneWatch:
    """팔 하나가 "움직였다가 시작 자세로 돌아와 멈췄다" 를 판정한다 — `handover-switch` 와 같은 판정."""

    def __init__(self, home_tol: float, moved_min: float, settle_s: float, still_eps: float):
        self.home_tol, self.moved_min, self.settle_s, self.still_eps = home_tol, moved_min, settle_s, still_eps
        self.start: dict[str, float] | None = None
        self.moved = 0.0
        self._win: deque[tuple[float, dict[str, float]]] = deque()

    def reset(self) -> None:
        self.start, self.moved = None, 0.0
        self._win.clear()

    def feed(self, t: float, joints: dict[str, float]) -> bool:
        pose = {j: float(joints[j]) for j in ALL if j in joints}
        if self.start is None:
            self.start = pose
        dist = max(abs(pose[j] - self.start[j]) for j in BODY if j in pose and j in self.start)
        self.moved = max(self.moved, dist)
        self._win.append((t, pose))
        while self._win and t - self._win[0][0] > self.settle_s:
            self._win.popleft()
        if self.moved < self.moved_min or dist > self.home_tol:
            return False
        if t - self._win[0][0] < self.settle_s * 0.9:
            return False
        span = max(max(p[j] for _, p in self._win if j in p) - min(p[j] for _, p in self._win if j in p)
                   for j in ALL if j in pose)
        return span <= self.still_eps


class BarcodeSwitch(Plugin):
    def setup(self):
        c = self.config
        self.ckpt_a = _norm(c.get("ckpt_a"))
        self.table: dict[str, str] = {}                     # 바코드 번호 → 체크포인트
        for i in range(1, SLOTS + 1):
            code, ckpt = str(c.get(f"code_{i}") or "").strip(), _norm(c.get(f"ckpt_{i}"))
            if not ckpt:
                continue                                    # 모델을 안 고른 칸은 안 쓴다
            if not code or code in self.table:
                self.stop(f"{i}번 바코드 번호가 비었거나 겹친다")
            self.table[code] = ckpt
        if not self.ckpt_a or not self.table:
            self.stop("왼팔 모델과 오른팔 모델(하나 이상)을 설정에서 골라라")
        if self.ckpt_a in self.table.values():
            self.stop("오른팔 모델에 왼팔 모델과 같은 것이 있다")
        self.iface = self._follower_ifaces()
        if self.iface is None:
            self.stop("왼팔·오른팔 팔로워를 못 찾았다 — 두 팔이 다 연결돼 상태를 내는지 보라 (robotd)")
        mk = lambda: DoneWatch(float(c["home_tol"]), float(c["moved_min"]), float(c["settle_s"]), float(c["still_eps"]))
        self.watch = {"a": mk(), "b": mk()}
        self.dry = bool(c.get("dry_run"))
        self.interval = 1.0 / max(float(c["poll_hz"]), 1.0)
        self.a = ""                                         # A 의 정책 이름
        self.names: dict[str, str] = {}                     # 번호 → 올려 둔 정책 이름
        self.code, self.area = "", 0.0                      # 이번 회차에 읽은 번호와 그 크기
        self.phase, self.cycles, self.note, self.active = "waiting", 0, "", ""
        self._b = ""                                        # 지금 보고 있는 B 정책 이름
        self._t_phase, self._grace, self._policy_at = 0.0, (0.0, ""), 0.0
        self._pol: dict | None = None
        self.log.info("번호 %d개: %s%s", len(self.table), ", ".join(self.table), " · 드라이런" if self.dry else "")
        self.state(phase=self.phase, cycles=0, code="", note="")

    def _follower_ifaces(self) -> dict[str, str] | None:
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

    def _roles(self) -> bool:
        """올려 둔 정책에서 설정한 체크포인트들의 이름을 찾는다 — 하나라도 없으면 시작하지 않는다."""
        by_path = {_norm(v): k for k, v in ((self._pol or {}).get("policies") or {}).items()}
        missing = [code for code, ckpt in self.table.items() if ckpt not in by_path]
        if self.ckpt_a not in by_path:
            missing.insert(0, "왼팔")
        if missing:
            self._say(f"추론에 안 올라온 모델이 있다: {', '.join(missing)} (추론 화면의 첫 정책·[+ 함께 올릴 정책])")
            return False
        self.a = by_path[self.ckpt_a]
        self.names = {code: by_path[ckpt] for code, ckpt in self.table.items()}
        return True

    def _arm_joints(self, side: str) -> dict[str, float] | None:
        s = self.arm(self.iface[side]).read()
        if s is None or not s.fresh(STALE_S):
            return None
        return s.joints

    def _read_code(self) -> None:
        """지금 보이는 번호 중 아는 것을 기억한다 — 이번 회차에서 가장 나중에 읽힌 것이 이긴다.
        한 화면에 여러 개면 그중 가장 크게 보이는 것(카메라 앞에 들어 보인 것)."""
        det = self.detections(DETECTIONS, fresh_s=STALE_S)
        best: tuple[str, float] | None = None
        for o in (det.objects if det else []):
            code = str(o.get("code") or "")
            if code not in self.table:
                continue
            x1, y1, x2, y2 = o["bbox"]
            area = (x2 - x1) * (y2 - y1)
            if best is None or area > best[1]:
                best = (code, area)
        if best is not None:
            if best[0] != self.code:
                self.log.info("번호 읽음: %s", best[0])
            self.code, self.area = best

    def _say(self, text: str) -> None:
        if text != self.note:
            self.note = text
            if text:
                self.log.info("%s", text)

    # ── 단계 ──

    def _go(self, phase: str, t: float) -> None:
        self.phase, self._t_phase = phase, t
        for w in self.watch.values():
            w.reset()
        if phase == "a_running":
            self.code, self.area = "", 0.0                  # 지난 물건의 번호를 넘겨받지 않는다

    def loop(self):
        t = time.monotonic()
        self._refresh_policy(t)
        if self.phase == "waiting":
            self._waiting(t)
        elif self.phase in ("a_running", "b_running"):
            self._running(t)
        elif self._pol is None or (not self._pol.get("holding") and t - self._t_phase > SWITCH_GRACE_S):
            self._go("waiting", t)                          # alarm·done: 추론이 끝났거나 사람이 유지를 풀었다
        self.state(phase=self.phase, active=self.active, cycles=self.cycles, code=self.code, note=self.note)
        rest = self.interval - (time.monotonic() - t)
        if rest > 0:
            self.sleep(rest)

    def _waiting(self, t: float) -> None:
        if self._pol is None:
            self._say("추론이 돌고 있지 않다 — 추론 화면에서 왼팔 모델을 첫 정책으로 시작하라")
            return
        if not self._roles():
            return
        if self.active == self.a:
            self._say("")
            self._go("a_running", t)
        elif self.active in self.names.values():            # 사람이 오른팔 정책을 골랐다 — 그것부터 본다
            self._say("")
            self._b = self.active
            self._go("b_running", t)
        else:
            self._say(f"지금 정책이 {self.active or '?'} 이다 — 설정한 모델 중 하나여야 한다")

    def _running(self, t: float) -> None:
        key, name, side = ("a", self.a, "left") if self.phase == "a_running" else ("b", self._b, "right")
        if self._pol is None:
            self.log.info("추론이 끝났다 — 다시 기다린다")
            self._go("waiting", t)
            return
        until, old = self._grace
        if self.active != name and self.active == old and t < until:
            return                                          # 방금 바꿨다 — 래퍼가 갈아끼우는 중
        if self.active != name:
            self.log.info("정책이 %s 로 바뀌었다 — 처음부터 다시 본다", self.active)
            self._go("waiting", t)
            return
        joints = self._arm_joints(side)
        if joints is None:
            self._say(f"{side} 팔 상태가 안 읽힌다 (robotd·연결)")
            return
        self._say("")
        done = self.watch[key].feed(t, joints)
        # 왼팔이 움직인 뒤에 읽은 것만 — 시작 전에 비치던 것은 이번 물건이 아닐 수 있다
        if key == "a" and self.watch["a"].moved >= self.watch["a"].moved_min:
            self._read_code()
        if done:
            self._finish(key, t)

    def _finish(self, key: str, t: float) -> None:
        if key == "a":
            if not self.code:
                self._alarm("QR 번호를 못 읽었다 — 유지한다. 추론 화면에서 맞는 오른팔 정책을 고르고 [유지 풀기]", t)
                return
            target, phase = self.names[self.code], "b_running"
            self.log.info("왼팔 끝 · 번호 %s → %s", self.code, target)
        else:
            self.cycles += 1
            target, phase = self.a, "a_running"
            self.log.info("오른팔 끝 → %s (%d개 분류)", target, self.cycles)
        if self.dry:
            self.log.info("드라이런 — 바꾸지 않는다")
            self._go("done", t)
            return
        self._switch_to(target, phase, t)

    def _switch_to(self, name: str, phase: str, t: float) -> None:
        for _ in range(3):
            r = self.robot.set_policy(name)
            if r.ok:
                break
            self.sleep(0.5)
        else:
            self._alarm(f"정책을 {name} 로 못 바꿨다 ({r.status}) — 유지한다", t)
            return
        if phase == "b_running":
            self._b = name
        self._go(phase, t)
        self._policy_at = 0.0
        self._grace = (t + SWITCH_GRACE_S, self.active)

    def _alarm(self, text: str, t: float) -> None:
        self.log.warning("%s", text)
        self.note = text
        if not self.dry:
            self.robot.hold(True)
        self._go("alarm", t)


if __name__ == "__main__":
    raise SystemExit(BarcodeSwitch.main())
