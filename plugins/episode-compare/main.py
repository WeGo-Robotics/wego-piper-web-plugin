#!/usr/bin/env python3
"""episode-compare (정리본 비교) — 정리본의 meta/trim_report.json 으로 원본을 찾고, 에피소드별 영상 구간을 화면에 넘긴다.

영상은 Studio 의 데이터셋 영상 경로(GET /api/datasets/<id>/videos/<cam>/<chunk>/<file>, 구간 요청 지원)로 화면이 직접 받는다.
플러그인은 두 데이터셋의 에피소드 표만 읽고 쓰지 않는다.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from piper_plugin import Plugin  # noqa: E402

LEROBOT_ROOT = Path(os.environ.get("HF_HOME", "/data/hf")) / "lerobot"


def episodes(root: Path) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(f) for f in sorted((root / "meta" / "episodes").rglob("*.parquet"))]).set_index("episode_index")


def build_items(src_id: str, dst_id: str, rep: dict) -> list[dict]:
    src, dst = LEROBOT_ROOT / src_id, LEROBOT_ROOT / dst_id
    info = json.loads((src / "meta" / "info.json").read_text())
    cams = [k for k, v in info["features"].items() if v.get("dtype") == "video"]
    fps = float(rep["summary"]["fps"])
    ea, eb = episodes(src), episodes(dst)
    out = []
    for ep_s, r in rep["episodes"].items():
        ep = int(ep_s)
        row = []
        for c in cams:
            ch, fi = int(ea.loc[ep, f"videos/{c}/chunk_index"]), int(ea.loc[ep, f"videos/{c}/file_index"])
            dch, dfi = int(eb.loc[ep, f"videos/{c}/chunk_index"]), int(eb.loc[ep, f"videos/{c}/file_index"])
            row.append({"name": c.split(".")[-1],
                        "src": f"/api/datasets/{src_id}/videos/{c}/{ch}/{fi}",
                        "dst": f"/api/datasets/{dst_id}/videos/{c}/{dch}/{dfi}",
                        "a0": float(ea.loc[ep, f"videos/{c}/from_timestamp"]), "a1": float(ea.loc[ep, f"videos/{c}/to_timestamp"]),
                        "b0": float(eb.loc[ep, f"videos/{c}/from_timestamp"]), "b1": float(eb.loc[ep, f"videos/{c}/to_timestamp"])})
        out.append({"episode": ep, "lead_cut_s": r["lead_cut_s"], "tail_cut_s": r["tail_cut_s"],
                    "before_s": round(r["before"] / fps, 2), "after_s": round(r["after"] / fps, 2),
                    "skipped": r["skipped"], "cams": row})
    return out


class Main(Plugin):
    def setup(self):
        dst_id = str(self.config.get("trimmed") or "").strip()
        if not dst_id:
            self.state(phase="데이터셋을 고르세요", detail="설정 탭에서 정리본 데이터셋을 고른 뒤 다시 시작하세요", items=None)
            return
        rep_path = LEROBOT_ROOT / dst_id / "meta" / "trim_report.json"
        if not rep_path.exists():
            self.state(phase="정리본이 아님", detail=f"{dst_id} 에 trim_report.json 이 없습니다 — 정리본 만들기로 만든 데이터셋을 고르세요", items=None)
            return
        rep = json.loads(rep_path.read_text())
        src_id = str(Path(rep["source"]).relative_to(LEROBOT_ROOT)) if rep["source"].startswith(str(LEROBOT_ROOT)) else ""
        if not src_id or not (LEROBOT_ROOT / src_id / "meta" / "info.json").exists():
            self.state(phase="원본 없음", detail=f"원본 {rep['source']} 을 찾지 못했습니다", items=None)
            return
        items = build_items(src_id, dst_id, rep)
        s = rep["summary"]
        self.state(phase="준비됨", source=src_id, trimmed=dst_id, items=items, summary=s,
                   detail=f"{src_id} ↔ {dst_id} · 에피소드 {len(items)}개 · 프레임 −{s['removed_pct']}%")
        self.log.info("비교 준비: %s ↔ %s (%d개)", src_id, dst_id, len(items))

    def loop(self):
        self.sleep(2.0)


if __name__ == "__main__":
    raise SystemExit(Main.main())
