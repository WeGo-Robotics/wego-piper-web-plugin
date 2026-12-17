#!/usr/bin/env python3
"""outcome-check — 회차가 성공했는지를 전후 사진으로 판정한다. **0.1 은 촬영 칸만이다.**

판정 모델을 믿기 전에 **진짜 실패**(떨어짐·걸침·쥔 채 멈춤) 사진으로 재야 하는데 우리 데이터셋에는 성공 시연뿐이다.
그래서 먼저 시험 묶음을 만든다: [시작 사진] → 물체를 옮긴다 → [끝 사진] → 정답 버튼. 누르는 순간 한 쌍이 저장된다.

- **밖으로 보내지 않는다.** 네트워크를 쓰는 코드가 없다(권한도 없음). 사진은 런타임 폴더 `cases/` 와 [내려받기] 뿐이다.
- **찍는 것은 누른 뒤의 프레임이다.** 발행자가 죽은 세그먼트는 옛 프레임을 계속 돌려주므로, 누른 시각보다 나중에
  찍힌 프레임(`wall_ns`)이 올 때까지 기다리고 안 오면 실패라고 말한다.
- 사진 크기는 모델이 받는 범위(한 변 280~1568px)에 맞춰 저장한다 — 사람이 본 사진과 나중에 보낼 사진이 같아야 한다.

    piper-plugin run plugins/outcome-check --camera watch=<스트림>      → http://127.0.0.1:8765/
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel

from piper_plugin import Plugin
from piper_plugin.image import encode_bgr
from piper_plugin.ui import forwarded_prefix

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cases import KINDS, Cases, parse_goals  # noqa: E402

MIN_SIDE, MAX_SIDE = 280, 1568
STALE_S = 1.0


def fit(frame):
    """긴 변을 1568 아래로 줄인다. 짧은 변이 280 아래면 ValueError — 나중에 보낼 때 거절될 사진이다."""
    h, w = frame.shape[:2]
    if max(h, w) > MAX_SIDE:
        import cv2

        k = MAX_SIDE / max(h, w)
        frame = cv2.resize(frame, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
        h, w = frame.shape[:2]
    if min(h, w) < MIN_SIDE:
        raise ValueError(f"사진이 너무 작다 ({w}×{h}) — 짧은 변이 {MIN_SIDE}px 이상이어야 한다")
    return frame


class Studio:
    """카메라 루프가 올린 최신 프레임과 찍는 중인 한 쌍. 화면 스레드와 루프가 같이 쓴다."""

    def __init__(self, cases: Cases, tasks: list[str], goals: dict[str, int], camera: str) -> None:
        self.cases, self.tasks, self.goals, self.camera = cases, tasks, goals, camera
        self._cv = threading.Condition()
        self._frame, self._wall_ns = None, 0
        self._draft: dict[str, bytes] = {}

    def feed(self, frame, wall_ns: int) -> None:
        with self._cv:
            self._frame, self._wall_ns = frame, wall_ns
            self._cv.notify_all()

    def age_s(self) -> float | None:
        with self._cv:
            return None if self._frame is None else max(0.0, time.time() - self._wall_ns / 1e9)

    def live(self) -> bool:
        age = self.age_s()
        return age is not None and age < STALE_S

    def preview(self) -> bytes | None:
        if not self.live():
            return None                                     # 얼어붙은 화면을 지금 장면처럼 보여 주지 않는다
        with self._cv:
            frame = self._frame
        return encode_bgr(frame, 75)

    def shoot(self, which: str, timeout_s: float = 2.0) -> None:
        pressed = time.time_ns()
        with self._cv:
            if not self._cv.wait_for(lambda: self._frame is not None and self._wall_ns > pressed, timeout_s):
                raise TimeoutError("새 프레임이 안 온다 — 카메라가 연결돼 있는지 보라")
            frame = self._frame
        jpeg = encode_bgr(fit(frame), 95)
        if not jpeg:
            raise ValueError("사진을 만들지 못했다")
        with self._cv:
            if which == "before":
                self._draft = {"before": jpeg}              # 새 시작 사진이면 앞서 찍은 끝 사진은 짝이 아니다
            elif "before" not in self._draft:
                raise ValueError("시작 사진을 먼저 찍는다")
            else:
                self._draft["after"] = jpeg

    def draft(self, which: str) -> bytes | None:
        with self._cv:
            return self._draft.get(which)

    def save(self, task: str, kind: str, keep_before: bool) -> dict:
        if task not in self.tasks:
            raise ValueError("작업을 고르지 않았다")
        with self._cv:
            if set(self._draft) != {"before", "after"}:
                raise ValueError("시작 사진과 끝 사진이 다 있어야 저장한다")
            row = self.cases.add(task=task, kind=kind, camera=self.camera, **self._draft)
            # 락을 쥔 채 비운다 — 버튼을 두 번 눌러도 같은 쌍이 두 번 저장되지 않는다
            self._draft = {"before": self._draft["before"]} if keep_before else {}
        return row

    def snapshot(self) -> dict:
        n = self.cases.counts()
        with self._cv:
            drafted = {k: hash(v) for k, v in self._draft.items()}
        return {
            "camera": self.camera, "live": self.live(), "tasks": self.tasks, "draft": drafted,
            "kinds": [{"key": k, "label": name, "ok": ok, "n": n[k], "goal": self.goals.get(k, 0)}
                      for k, (name, ok) in KINDS.items()],
            "rows": [{"episode": r["episode"], "task": r["task"], "kind": KINDS[r["kind"]][0], "ok": r["label"], "at": r["at"]}
                     for r in reversed(self.cases.rows())],
        }

    def left(self) -> int:
        n = self.cases.counts()
        return sum(max(0, g - n[k]) for k, g in self.goals.items())


# 모듈 맨 위에 둔다 — 주석이 문자열이라 함수 안의 이름을 FastAPI 가 못 찾는다(422)
class Shot(BaseModel):
    which: str


class Save(BaseModel):
    task: str
    kind: str
    keep_before: bool = False


class Delete(BaseModel):
    episode: int


def build_app(studio: Studio) -> FastAPI:
    app = FastAPI()
    page = (Path(__file__).resolve().parent / "ui.html").read_text(encoding="utf-8")

    def jpeg(data: bytes | None) -> Response:
        if data is None:
            raise HTTPException(404, "사진이 없다")
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request):
        return page.replace("__PREFIX__", json.dumps(forwarded_prefix(request.scope)))

    @app.get("/api/state")
    def state():
        return studio.snapshot()

    @app.get("/api/live.jpg")
    def live():
        return jpeg(studio.preview())

    @app.get("/api/draft/{which}.jpg")
    def draft(which: str):
        return jpeg(studio.draft(which))

    @app.get("/api/cases/{episode}/{which}.jpg")
    def case_image(episode: int, which: str):
        return jpeg(studio.cases.image(episode, which))

    @app.post("/api/shoot")
    def shoot(body: Shot):
        if body.which not in ("before", "after"):
            raise HTTPException(400, "before 또는 after")
        try:
            studio.shoot(body.which)
        except TimeoutError as e:
            raise HTTPException(503, str(e)) from e
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        return studio.snapshot()

    @app.post("/api/save")
    def save(body: Save):
        try:
            studio.save(body.task, body.kind, body.keep_before)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        return studio.snapshot()

    @app.post("/api/delete")
    def delete(body: Delete):
        if not studio.cases.delete(body.episode):
            raise HTTPException(404, "그 쌍이 없다")
        return studio.snapshot()

    @app.get("/api/export.zip")
    def export():
        name = time.strftime("outcome-cases-%Y%m%d-%H%M.zip")
        return Response(studio.cases.export(), media_type="application/zip",
                        headers={"Content-Disposition": f'attachment; filename="{name}"'})

    return app


class OutcomeCheck(Plugin):
    def setup(self):
        tasks = list(dict.fromkeys(t.strip() for t in str(self.config.get("tasks") or "").splitlines() if t.strip()))
        if not tasks:
            self.stop("작업 지시문이 비어 있다 — 설정에 한 줄 이상 적는다")
        try:
            goals = parse_goals(str(self.config.get("goals") or ""))
        except ValueError as e:
            self.stop(str(e))
        cases = Cases(self.env.runtime_dir / "cases")
        self.cam = self.camera("watch")
        self.studio = Studio(cases, tasks, goals, self.cam.stream)
        self.log.info("저장 자리: %s (지금 %d쌍)", cases.root, len(cases.rows()))
        self.serve_ui(build_app(self.studio))

    def loop(self):
        got = self.cam.read_new(timeout_s=0.5)
        if got is not None:
            frame, _, wall_ns = got
            self.studio.feed(frame.copy(), wall_ns)
        self.state(camera="나온다" if self.studio.live() else "프레임이 안 온다",
                   saved=len(self.studio.cases.rows()), left=self.studio.left())
        self.sleep(0.05)


if __name__ == "__main__":
    raise SystemExit(OutcomeCheck.main())
