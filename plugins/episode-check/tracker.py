"""녹화 상태(`GET /api/recording/status`)의 변화를 에피소드 사건으로 바꾼다.

녹화 상태 해석은 오류가 나기 쉬운 부분이라 게이트웨이·팔과 떼어 내
순수 계산으로 두고, 실제로 관찰한 상태 순서로 시험한다(tests/test_tracker.py).

관찰한 사실 (Studio v0.5.28, `backend/app/services/record_manager.py`):
- phase: idle → recording → resetting → (saving) → recording … 마지막은 recording → saving → done
- current_episode 는 0부터. 다시 찍으면 같은 번호로 recording 이 다시 온다
- 녹화 프로세스가 끝나면 phase 는 마지막 값(recording)에 멈추고 state 만 바뀐다
  (정상 종료 → idle, 죽음 → error)
- LeRobot 은 리셋 시간이 끝난 뒤 저장한다 → resetting 동안은 아직 저장 전이다

사건:
  ("start", ep, partial)   에피소드 시작. partial = 플러그인이 녹화 도중에 켜져 앞부분이 없다
  ("finish", ep, last)     에피소드 끝. 점검할 때. last = 리셋 시간 없이 바로 저장되는 마지막 에피소드
  ("abort", ep)            녹화가 죽었다. 이 에피소드는 저장되지 않는다
  ("rerecord", ep)         끝낸 에피소드를 같은 번호로 다시 찍기 시작했다(← 키나 [다시 찍기])
  ("saved", ep)            끝낸 에피소드가 저장됐다(다음 에피소드로 넘어감 또는 녹화 끝)
"""

from __future__ import annotations

ENDED = {"saving", "done", "uploading"}


class Tracker:
    def __init__(self) -> None:
        self.phase = "idle"           # 마지막으로 본 (보정한) phase
        self.episode: int | None = None
        self.finished: int | None = None   # 끝냈지만 아직 저장 확인 안 된 에피소드
        self.first = True             # 아직 상태를 한 번도 못 봤다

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
            ev.append(("start", ep, first))
        elif self.finished is not None and phase in ENDED | {"ended", "error"}:
            # 리셋 시간 뒤 녹화가 끝났다 — 리셋 중이던 에피소드는 저장됐다(error 면 저장 여부를 모른다)
            if phase != "error":
                ev.append(("saved", self.finished))
            self.finished = None

        self.phase = "idle" if phase in ("ended", "error") else phase
        self.episode = ep
        return ev

    @property
    def can_rerecord(self) -> bool:
        """지금 [다시 찍기]가 통하는가 — 리셋 시간 안에서만."""
        return self.phase == "resetting" and self.finished is not None
