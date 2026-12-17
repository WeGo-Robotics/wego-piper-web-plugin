"""녹화 상태(`GET /api/recording/status`)의 변화를 에피소드 사건으로 바꾼다.

녹화 상태 해석은 오류가 나기 쉬운 부분이라 게이트웨이·팔과 떼어 내
순수 계산으로 두고, 실제로 관찰한 상태 순서로 시험한다(tests/test_tracker.py).

관찰한 사실 (Studio v0.5.28, `backend/app/services/record_manager.py`):
- phase: idle → (resetting: 첫 에피소드 전 준비 대기) → recording → resetting → recording …
  마지막 에피소드 뒤에는 리셋이 없다 — 저장·마무리가 끝나 프로세스가 내려갈 때까지 recording 으로 보인다
- current_episode 는 0부터. 다시 찍으면 같은 번호로 recording 이 다시 온다
- 녹화 프로세스가 끝나면 phase 는 마지막 값(recording)에 멈추고 state 만 바뀐다
  (정상 종료 → idle, 죽음 → error. 유닛(systemd)으로 도는 설치에서는 죽어도 idle 이라 구분되지 않는다)
- LeRobot 은 리셋 시간이 끝난 뒤 저장한다 → resetting 동안은 아직 저장 전이다

사건:
  ("start", ep, partial)   에피소드 시작. partial = 플러그인이 녹화 도중에 켜져 앞부분이 없다
  ("finish", ep, last)     에피소드 끝. 점검할 때. last = 리셋 시간 없이 바로 저장되는 마지막 에피소드
  ("abort", ep)            녹화가 죽었다. 이 에피소드는 저장되지 않는다
  ("rerecord", ep)         끝낸 에피소드를 같은 번호로 다시 찍기 시작했다(← 키나 [다시 찍기])
  ("saved", ep)            끝낸 에피소드가 저장됐다(다음 에피소드로 넘어감 또는 녹화 끝)
  ("new",)                 새 녹화의 첫 에피소드다. 그 "start" 바로 앞에 온다(플러그인이 녹화 도중에 켜졌으면 오지 않는다)
  ("end", ep, ok)          녹화가 끝났다. ep = 마지막 에피소드 번호. ok=False 는 오류로 끝남(마지막 것이 저장됐는지 모른다).
                           리셋 시간에 정지해도 온다 — 정지(escape)는 리셋 중이던 에피소드를 저장하고 끝낸다.
                           첫 에피소드 전에 취소한 녹화에는 오지 않는다
"""

from __future__ import annotations

ENDED = {"saving", "done", "uploading"}


class Tracker:
    def __init__(self) -> None:
        self.phase = "idle"           # 마지막으로 본 (보정한) phase
        self.episode: int | None = None
        self.finished: int | None = None   # 끝냈지만 아직 저장 확인 안 된 에피소드
        self.first = True             # 아직 상태를 한 번도 못 봤다
        self.fresh = False            # 새 녹화가 시작됐는데 아직 첫 에피소드 전이다
        self.started = False          # 이번 녹화에서 에피소드를 하나라도 찍었다

    @staticmethod
    def effective_phase(status: dict) -> str:
        phase = status.get("phase") or "idle"
        state = status.get("state")
        if state not in (None, "running", "starting") and phase in ("recording", "resetting"):
            return "error" if state == "error" else "ended"
        return phase

    def update(self, status: dict) -> list[tuple]:
        phase = self.effective_phase(status)
        ep = status.get("current_episode")
        prev, prev_ep = self.phase, self.episode
        first, self.first = self.first, False
        ev: list[tuple] = []
        if prev in ENDED | {"idle"} and phase in ("recording", "resetting"):
            self.fresh, self.started = not first, first      # 처음 본 상태가 녹화 중이면 이미 찍은 것이 있을 수 있다

        if prev == "recording":
            if phase == "recording" and ep != prev_ep:
                # 경계 줄(resetting)을 못 보고 다음 에피소드로 넘어갔다
                ev.append(("finish", prev_ep, False))
                ev.append(("saved", prev_ep))
                ev.append(("start", ep, False))
            elif phase == "error":
                ev.append(("abort", prev_ep))
            elif phase in ENDED or phase == "ended":
                ev.append(("finish", prev_ep, True))
                ev.append(("saved", prev_ep))
            elif phase == "resetting":
                ev.append(("finish", prev_ep, False))
                self.finished = prev_ep
            elif phase == "idle":
                ev.append(("finish", prev_ep, False))
                self.finished = prev_ep
        elif phase == "recording":
            if self.finished is not None and ep == self.finished:
                ev.append(("rerecord", ep))
            elif self.finished is not None:
                ev.append(("saved", self.finished))
            self.finished = None
            if self.fresh:
                ev.append(("new",))
            self.fresh, self.started = False, True
            ev.append(("start", ep, first))
        elif self.finished is not None and phase in ENDED | {"ended", "error"}:
            # 리셋 시간 뒤 녹화가 끝났다 — 리셋 중이던 에피소드는 저장됐다(error 면 저장 여부를 모른다)
            if phase != "error":
                ev.append(("saved", self.finished))
            self.finished = None

        if self.started and prev in ("recording", "resetting") and phase in ENDED | {"ended", "error"}:
            self.started = False
            ev.append(("end", ep, phase != "error"))

        self.phase = "idle" if phase in ("ended", "error") else phase
        self.episode = ep
        return ev

    @property
    def can_rerecord(self) -> bool:
        """지금 [다시 찍기]가 통하는가 — 리셋 시간 안에서만."""
        return self.phase == "resetting" and self.finished is not None
