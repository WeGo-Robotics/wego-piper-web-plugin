"""Studio 데이터셋 API 의 응답을 계산에 쓰는 모양으로 바꾼다 (네트워크 없음, 시험하기 쉽다).

- 프레임별 상태·명령: `GET /api/datasets/{id}/episodes/{ep}/bundle` 의 `state_action.csv`
  (열: frame_index, timestamp, phase, state.<이름>…, action.<이름>…).
- 에피소드별 영상 위치: `GET /api/datasets/{id}` 의 `episodes`.
"""

from __future__ import annotations

import csv
import io
import zipfile

import numpy as np


def state_action(bundle_zip: bytes) -> tuple[np.ndarray, np.ndarray]:
    """묶음 zip → (상태[N, D], 명령[N, D]). 프레임 순서대로."""
    with zipfile.ZipFile(io.BytesIO(bundle_zip)) as z:
        if "state_action.csv" not in z.namelist():
            raise ValueError("묶음에 state_action.csv 가 없습니다 — 데이터 표를 읽지 못했습니다")
        text = z.read("state_action.csv").decode("utf-8")
    rows = list(csv.reader(io.StringIO(text)))
    if len(rows) < 2:
        raise ValueError("state_action.csv 가 비었습니다")
    head = rows[0]
    si = [i for i, h in enumerate(head) if h.startswith("state.")]
    ai = [i for i, h in enumerate(head) if h.startswith("action.")]
    if not si or not ai:
        raise ValueError("state_action.csv 에 상태·명령 열이 없습니다")
    fi = head.index("frame_index")
    body = sorted(rows[1:], key=lambda r: int(r[fi]))
    st = np.array([[float(r[i]) for i in si] for r in body], dtype=np.float64)
    ac = np.array([[float(r[i]) for i in ai] for r in body], dtype=np.float64)
    return st, ac


def video_refs(dataset_id: str, detail: dict) -> dict[int, list[dict]]:
    """에피소드별 카메라 영상 위치 — 화면은 Studio 의 데이터셋 영상 경로로 직접 받는다."""
    cams = [k for k, v in (detail.get("features") or {}).items() if isinstance(v, dict) and v.get("dtype") == "video"]
    out: dict[int, list[dict]] = {}
    for r in detail.get("episodes") or []:
        try:
            out[int(r["episode_index"])] = [{
                "name": c.split(".")[-1],
                "url": f"/api/datasets/{dataset_id}/videos/{c}/{int(r[f'videos/{c}/chunk_index'])}/{int(r[f'videos/{c}/file_index'])}",
                "t0": float(r[f"videos/{c}/from_timestamp"])} for c in cams]
        except (KeyError, TypeError, ValueError):
            continue
    return out


def image_cams(detail: dict) -> list[str]:
    """묶음 API 의 `cams` 에 줄 카메라 이름 (`observation.images.` 뒤)."""
    pre = "observation.images."
    return [k[len(pre):] for k in (detail.get("features") or {}) if k.startswith(pre)]
