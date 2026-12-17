#!/usr/bin/env python3
"""episode-compare (정리본 비교) — 정리본과 원본의 에피소드 표를 Studio API 로 읽어, 에피소드별 영상 구간을 화면에 넘긴다.

- 읽는 곳: `GET /api/datasets/{id}` (권한 `datasets.read`). 데이터셋 폴더를 직접 열지 않고, 아무것도 쓰지 않는다.
- 원본: 설정 `source` 에 고른 것. 비우면 정리본의 `trim.source`(자르기 표식), 그것도 없으면 이름에서 `_trim` 을 뗀 것.
- 잘린 양: 정리본의 `trim.episodes`(에피소드별 `lead_cut`·`tail_cut`)가 있으면 그대로 쓰고, 없으면 두 에피소드 표에서 센다.
  앞 = (정리본 영상 시작 시각 − 원본 영상 시작 시각) × fps, 뒤 = 원본 길이 − 정리본 길이 − 앞.
- 영상은 화면이 Studio 의 데이터셋 영상 경로(`/api/datasets/{id}/videos/{cam}/{chunk}/{file}`, 구간 요청 지원)로 직접 받는다.
"""

from __future__ import annotations

import http.client
import sys
from pathlib import Path
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parent))
from piper_plugin import Plugin  # noqa: E402
from compare_core import NotReady, build_items, guess_source  # noqa: E402


class Main(Plugin):
    def _dataset(self, repo_id: str) -> dict:
        try:
            r = self.api.get(f"/api/datasets/{quote(repo_id, safe='/')}", timeout_s=30)
        except (OSError, http.client.HTTPException) as e:     # 게이트웨이 연결 끊김·시간 초과 — 플러그인을 죽이지 않고 이유를 보여 준다
            raise NotReady("읽기 실패", f"{repo_id} 를 읽지 못했습니다 ({e})") from e
        if r.status == 404:
            raise NotReady("데이터셋 없음", f"{repo_id} 를 찾지 못했습니다")
        if not r.ok or not isinstance(r.json(), dict):
            raise NotReady("읽기 실패", f"{repo_id} 를 읽지 못했습니다 ({r.status} {r.detail})")
        return r.json()

    def setup(self):
        try:
            self._prepare()
        except NotReady as e:
            self.state(phase=e.phase, detail=e.detail, items=None, warn="")
            self.log.warning("%s: %s", e.phase, e.detail)

    def _prepare(self) -> None:
        dst_id = str(self.config.get("trimmed") or "").strip()
        if not dst_id:
            raise NotReady("데이터셋을 고르세요", "설정 탭에서 정리본 데이터셋을 고른 뒤 다시 시작하세요")
        dst = self._dataset(dst_id)
        src_id = str(self.config.get("source") or "").strip() or guess_source(dst_id, dst)
        if not src_id:
            raise NotReady("원본을 고르세요", f"{dst_id} 의 원본을 알 수 없습니다 — 설정 탭에서 원본 데이터셋을 고르세요")
        if src_id == dst_id:
            raise NotReady("원본을 고르세요", "원본과 정리본이 같은 데이터셋입니다")
        src = self._dataset(src_id)
        items = build_items(src_id, dst_id, src, dst)
        if not items:
            raise NotReady("비교할 것 없음", f"{src_id} 와 {dst_id} 에 함께 있는 에피소드가 없습니다")
        cut = sum(1 for x in items if not x["skipped"])
        marked = str((dst.get("trim") or {}).get("source") or "")
        # 고른 원본이 자르기 기록과 다르면 에피소드 번호가 어긋날 수 있다 — 막지는 않고 알린다
        warn = (f"자르기 기록의 원본은 {marked} 입니다 — 고른 원본({src_id})과 에피소드가 맞지 않을 수 있습니다"
                if marked and marked != src_id else "")
        self.state(phase="준비됨", source=src_id, trimmed=dst_id, items=items, warn=warn,
                   detail=f"{src_id} ↔ {dst_id} · 에피소드 {len(items)}개 중 {cut}개 잘림" + (f" · 주의: {warn}" if warn else ""))
        self.log.info("비교 준비: %s ↔ %s (%d개)", src_id, dst_id, len(items))

    def loop(self):
        self.sleep(2.0)


if __name__ == "__main__":
    raise SystemExit(Main.main())
