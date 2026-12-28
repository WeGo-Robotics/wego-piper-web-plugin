#!/usr/bin/env python3
"""grid-guide — 카메라 영상 위에 바둑판 격자와 칸 번호를 그려 보여 준다.

수집할 때 사람이 물품을 놓는 자리를 "B3 칸" 처럼 말할 수 있게 하는 도우미다. 영상만 읽고 그린 그림을
프리뷰(`det_grid_guide`)로 내보낸다 — 녹화되는 영상은 건드리지 않으므로 데이터셋에 격자가 섞이지 않는다.

칸 이름은 체스처럼 가로가 글자(A, B, C …), 세로가 숫자(1, 2, 3 …)이다. 왼쪽 위가 A1.
"""

from __future__ import annotations

import threading
import time

import cv2
import numpy as np
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, Response

from piper_plugin import Plugin

LINE = (255, 255, 255)        # 격자선
SHADOW = (0, 0, 0)            # 글자·선의 그림자 — 밝은 곳과 어두운 곳에서 다 보이게
ALPHA = 0.45                  # 선의 진하기 — 작을수록 연하다


def col_name(c: int) -> str:
    """0 → A, 25 → Z."""
    return chr(ord("A") + c)


def cell_name(c: int, r: int) -> str:
    """(가로 0, 세로 0) → 'A1'."""
    return f"{col_name(c)}{r + 1}"


def quad_px(w: int, h: int, pts_pct) -> list[tuple[float, float]]:
    """네 모서리(왼위·오른위·오른아래·왼아래, 화면 %) → px."""
    return [(w * x / 100.0, h * y / 100.0) for x, y in pts_pct]


def draw_grid(frame, cols: int, rows: int, quad, line_px: int = 2, labels: bool = True):
    """프레임 사본 위에 `cols × rows` 격자를 그려 돌려준다. `quad` 는 네 모서리 px — 비스듬한 카메라도 바닥에 맞춘다."""
    img = frame.copy()
    src = np.float32([[0, 0], [cols, 0], [cols, rows], [0, rows]])
    H = cv2.getPerspectiveTransform(src, np.float32(quad))

    def P(c: float, r: float) -> tuple[int, int]:
        v = H @ np.array([c, r, 1.0])
        return int(round(v[0] / v[2])), int(round(v[1] / v[2]))

    thick = max(1, int(line_px))
    lines = [(P(i, 0), P(i, rows)) for i in range(cols + 1)] + [(P(0, j), P(cols, j)) for j in range(rows + 1)]
    ov = img.copy()                                # 선만 따로 그려 반투명하게 얹는다 — 물품이 가려 보이지 않게
    for a, b in lines:
        cv2.line(ov, a, b, LINE, thick, cv2.LINE_AA)
    cv2.polylines(ov, [np.array([P(0, 0), P(cols, 0), P(cols, rows), P(0, rows)], np.int32)], True, LINE, thick, cv2.LINE_AA)
    img = cv2.addWeighted(ov, ALPHA, img, 1 - ALPHA, 0)
    if labels:
        mid = P(cols / 2, rows / 2)
        cell = min(abs(P(cols / 2 + 1, rows / 2)[0] - mid[0]) + 1, abs(P(cols / 2, rows / 2 + 1)[1] - mid[1]) + 1)
        scale = max(0.4, min(cell, 200) / 90.0)    # 칸 크기에 맞춰 글자 크기를 정한다
        t = max(1, int(round(scale * 1.5)))
        for r in range(rows):
            for c in range(cols):
                text = cell_name(c, r)
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, t)
                cx, cy = P(c + 0.5, r + 0.5)       # 칸 한가운데에 — 물품에 가려지는 걸 보면 그 칸인 걸 안다
                org = (cx - tw // 2, cy + th // 2)
                cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, SHADOW, t + 2, cv2.LINE_AA)
                cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), t, cv2.LINE_AA)
    return img


PAGE = """<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>격자 도우미</title>
<style>
  html, body { margin: 0; height: 100%; background: #000; overflow: hidden; font: 13px sans-serif; color: #ddd; }
  #stage { position: fixed; inset: 0 0 44px 0; }
  img { width: 100%; height: 100%; object-fit: contain; display: block; user-select: none; -webkit-user-drag: none; }
  .h { position: absolute; width: 22px; height: 22px; margin: -11px 0 0 -11px; border-radius: 50%;
       background: rgba(255,200,0,.85); border: 2px solid #000; cursor: grab; touch-action: none; }
  .h:active { cursor: grabbing; }
  #bar { position: fixed; left: 0; right: 0; bottom: 0; height: 44px; background: #111; display: flex; gap: 10px;
         align-items: center; padding: 0 12px; }
  #bar input { width: 52px; background: #222; color: #fff; border: 1px solid #444; border-radius: 4px; padding: 3px 5px; }
  #bar button { background: #2a6; color: #fff; border: 0; border-radius: 4px; padding: 6px 14px; cursor: pointer; }
  #bar button.sub { background: #444; }
  #msg { color: #9c9; margin-left: auto; }
  #wait { position: fixed; left: 12px; top: 10px; color: #888; }
</style></head><body>
<div id="stage"><img id="v" alt=""></div>
<div id="wait">영상을 기다리는 중…</div>
<div id="bar">
  <span>가로 칸</span><input id="cols" type="number" min="1" max="26">
  <span>세로 칸</span><input id="rows" type="number" min="1" max="26">
  <span style="color:#999">노란 점 4개를 끌어 격자를 바닥에 맞춥니다</span>
  <button id="save">저장</button><button id="reset" class="sub">되돌리기</button>
  <span id="msg"></span>
</div>
<script>
var img = document.getElementById('v'), wait = document.getElementById('wait'), stage = document.getElementById('stage');
var msg = document.getElementById('msg'), colsEl = document.getElementById('cols'), rowsEl = document.getElementById('rows');
var prev = null, corners = null, saved = null, handles = [], pushT = null;

function tick() {
  fetch('frame.jpg?t=' + Date.now(), { cache: 'no-store' }).then(function (r) {
    if (!r.ok || r.status === 204) throw new Error(r.status);
    return r.blob();
  }).then(function (b) {
    var u = URL.createObjectURL(b);
    img.src = u; wait.style.display = 'none';
    if (prev) URL.revokeObjectURL(prev);
    prev = u; setTimeout(tick, 100);
  }).catch(function () { wait.style.display = 'block'; setTimeout(tick, 1000); });
}

// 그림이 상자 안에 비율을 지키며 들어가므로, 실제 그려진 사각형을 구해 % 와 화면 좌표를 바꾼다
function rect() {
  var W = stage.clientWidth, H = stage.clientHeight, nw = img.naturalWidth, nh = img.naturalHeight;
  if (!nw || !nh) return { x: 0, y: 0, w: W, h: H };
  var s = Math.min(W / nw, H / nh), w = nw * s, h = nh * s;
  return { x: (W - w) / 2, y: (H - h) / 2, w: w, h: h };
}
function place() {
  var r = rect();
  handles.forEach(function (el, i) {
    el.style.left = (r.x + corners[i][0] / 100 * r.w) + 'px';
    el.style.top = (r.y + corners[i][1] / 100 * r.h) + 'px';
  });
}
function push() {
  clearTimeout(pushT);
  pushT = setTimeout(function () {
    fetch('layout', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ cols: +colsEl.value, rows: +rowsEl.value, corners: corners }) });
  }, 40);
}
function clamp(v) { return Math.max(0, Math.min(100, v)); }
function makeHandles() {
  for (var i = 0; i < 4; i++) (function (i) {
    var el = document.createElement('div'); el.className = 'h'; stage.appendChild(el); handles.push(el);
    el.addEventListener('pointerdown', function (e) {
      el.setPointerCapture(e.pointerId);
      function move(ev) {
        var r = rect(), sr = stage.getBoundingClientRect();
        corners[i] = [Math.round(clamp((ev.clientX - sr.left - r.x) / r.w * 100) * 10) / 10,
                      Math.round(clamp((ev.clientY - sr.top - r.y) / r.h * 100) * 10) / 10];
        place(); push(); msg.textContent = '저장 안 됨';
      }
      function up() { el.removeEventListener('pointermove', move); el.removeEventListener('pointerup', up); }
      el.addEventListener('pointermove', move); el.addEventListener('pointerup', up);
    });
  })(i);
}
function load() {
  return fetch('layout').then(function (r) { return r.json(); }).then(function (d) {
    corners = d.corners; colsEl.value = d.cols; rowsEl.value = d.rows;
    saved = JSON.parse(JSON.stringify(d));
    if (!handles.length) makeHandles();
    place();
  });
}
[colsEl, rowsEl].forEach(function (e) { e.addEventListener('input', function () { push(); msg.textContent = '저장 안 됨'; }); });
img.addEventListener('load', place); window.addEventListener('resize', place);

document.getElementById('reset').onclick = function () {
  corners = JSON.parse(JSON.stringify(saved.corners)); colsEl.value = saved.cols; rowsEl.value = saved.rows;
  place(); push(); msg.textContent = '되돌렸습니다';
};
// 저장 — 플러그인 설정(게이트웨이)에 써 두면 다음 실행에도 이 모양으로 켜진다
document.getElementById('save').onclick = function () {
  fetch('/api/plugins/grid-guide').then(function (r) { return r.json(); }).then(function (p) {
    var s = p.saved || {}, cfg = Object.assign({}, s.config || {});
    cfg.cols = +colsEl.value; cfg.rows = +rowsEl.value;
    ['tl', 'tr', 'br', 'bl'].forEach(function (k, i) { cfg[k + '_x'] = corners[i][0]; cfg[k + '_y'] = corners[i][1]; });
    return fetch('/api/plugins/grid-guide/config', { method: 'PUT', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ config: cfg, cameras: s.cameras || {}, inputs: s.inputs || {}, arms: s.arms || {} }) });
  }).then(function (r) {
    if (!r.ok) throw new Error(r.status);
    saved = { cols: +colsEl.value, rows: +rowsEl.value, corners: JSON.parse(JSON.stringify(corners)) };
    msg.textContent = '저장했습니다';
  }).catch(function (e) { msg.textContent = '저장 실패 (' + e.message + ')'; });
};
load(); tick();
</script></body></html>"""


class Latest:
    """마지막으로 그린 프레임 — 그리는 루프와 UI 서버 스레드가 함께 본다. 보내는 순간에만 JPEG 으로 굽는다."""

    def __init__(self):
        self._lock = threading.Lock()
        self._img = None

    def put(self, img) -> None:
        with self._lock:
            self._img = img

    def jpeg(self) -> bytes | None:
        with self._lock:
            img = self._img
        if img is None:
            return None
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return buf.tobytes() if ok else None


class Layout:
    """격자 모양(칸 수·모서리) — 그리는 루프와 UI 서버 스레드가 함께 본다. UI 에서 끌면 바로 바뀐다."""

    KEYS = ("tl", "tr", "br", "bl")

    def __init__(self, cols: int, rows: int, corners):
        self._lock = threading.Lock()
        self.cols, self.rows, self.corners = cols, rows, [tuple(c) for c in corners]

    def get(self):
        with self._lock:
            return self.cols, self.rows, list(self.corners)

    def set(self, cols: int, rows: int, corners) -> None:
        with self._lock:
            self.cols, self.rows, self.corners = cols, rows, [tuple(c) for c in corners]


def build_app(latest: Latest, layout: Layout) -> FastAPI:
    """검출 화면만 크게 보여 주는 창 — `ui: server`. 경로는 상대로 써서 게이트웨이 프록시 아래에서도 맞는다."""
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/", response_class=HTMLResponse)
    def index():
        return PAGE

    @app.get("/layout")
    def get_layout():
        cols, rows, corners = layout.get()
        return {"cols": cols, "rows": rows, "corners": corners}

    @app.post("/layout")
    def set_layout(body: dict):
        try:
            cols, rows = int(body["cols"]), int(body["rows"])
            corners = [(float(x), float(y)) for x, y in body["corners"]]
            if len(corners) != 4 or not (1 <= cols <= 26 and 1 <= rows <= 26):
                raise ValueError
            if not all(0 <= v <= 100 for c in corners for v in c):
                raise ValueError
        except (KeyError, TypeError, ValueError):
            return Response(status_code=400)
        layout.set(cols, rows, corners)
        return {"ok": True}

    @app.get("/frame.jpg")
    def frame():
        data = latest.jpeg()
        if data is None:
            return Response(status_code=204)
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    return app


class GridGuide(Plugin):
    def setup(self):
        self.cam = self.camera("watch")
        cfg = self.config
        corners = [(float(cfg[f"{k}_x"]), float(cfg[f"{k}_y"])) for k in Layout.KEYS]
        self.layout = Layout(int(cfg["cols"]), int(cfg["rows"]), corners)
        self.line_px = int(cfg["line_px"])
        self.labels = bool(cfg["labels"])
        self.pw = int(cfg["preview_width"])
        self.interval = 1.0 / max(float(cfg["fps"]), 1.0)
        self._last = time.monotonic()
        self.latest = Latest()
        self.serve_ui(build_app(self.latest, self.layout))
        cols, rows, _ = self.layout.get()
        self.log.info("격자 %d×%d (가로 A~%s, 세로 1~%d)", cols, rows, col_name(cols - 1), rows)
        self.state(phase="drawing", grid=f"{cols}×{rows}")

    def loop(self):
        t0 = time.monotonic()
        got = self.cam.read_new(timeout_s=1.0)
        if got is None:
            self.state(phase="waiting_camera")
            return
        frame, _seq, _ns = got
        h, w = frame.shape[:2]
        if w > self.pw:                            # 보내기 전에 줄인다 — 줄인 뒤에 그려야 선이 또렷하다
            frame = cv2.resize(frame, (self.pw, int(h * self.pw / w)), interpolation=cv2.INTER_AREA)
            h, w = frame.shape[:2]
        # ⚠ 이름이 `det_` 로 시작해야 화면이 읽는다 — 화면은 `/api/vision/preview/<이름에서 det_ 뺀 것>` 을 부르고
        #   게이트웨이가 `det_` 를 다시 붙여 버스 키를 찾는다. 안 붙이면 영상이 항상 검은 채다.
        cols, rows, corners = self.layout.get()
        out = draw_grid(frame, cols, rows, quad_px(w, h, corners), self.line_px, self.labels)
        self.latest.put(out)
        self.publish_preview("det_grid_guide", out)
        now = time.monotonic()
        self.state(phase="drawing", fps=round(1.0 / max(now - self._last, 1e-3), 1))
        self._last = now
        rest = self.interval - (now - t0)
        if rest > 0:
            self.sleep(rest)


if __name__ == "__main__":
    raise SystemExit(GridGuide.main())
