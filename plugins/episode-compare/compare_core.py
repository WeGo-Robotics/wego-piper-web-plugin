"""정리본 비교의 계산 — Studio API 가 준 데이터셋 정보(dict)만 받는다. 파일·네트워크를 쓰지 않아 시험하기 쉽다."""

from __future__ import annotations

from urllib.parse import quote

TRIM_SUFFIX = "_trim"


class NotReady(Exception):
    """화면에 그대로 보일 이유 — (단계, 내용)."""

    def __init__(self, phase: str, detail: str) -> None:
        super().__init__(detail)
        self.phase, self.detail = phase, detail


def video_cams(ds: dict) -> list[str]:
    return [k for k, v in (ds.get("features") or {}).items() if isinstance(v, dict) and v.get("dtype") == "video"]


def episode_rows(ds: dict) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for row in ds.get("episodes") or []:
        if isinstance(row, dict) and "episode_index" in row:
            out[int(row["episode_index"])] = row
    return out


def guess_source(trimmed_id: str, ds: dict) -> str:
    trim = ds.get("trim") or {}
    if trim.get("source"):
        return str(trim["source"])
    if trimmed_id.endswith(TRIM_SUFFIX):
        return trimmed_id[: -len(TRIM_SUFFIX)]
    return ""


def build_items(src_id: str, dst_id: str, src: dict, dst: dict) -> list[dict]:
    """에피소드마다 원본·정리본의 카메라 영상 위치와 시각(a0/a1, b0/b1), 잘린 초. 정리본에 있는 에피소드만.
    영상 주소 끝의 `?v=<rev>` 는 Studio 화면과 같은 판 번호 — 같은 이름으로 다시 만든 뒤 브라우저가 옛 영상을 쓰지 않게 한다."""
    fps = float(dst.get("fps") or src.get("fps") or 0)
    if fps <= 0:
        raise NotReady("fps 없음", f"{dst_id} 의 fps 를 읽지 못했습니다")
    cams = [c for c in video_cams(dst) if c in video_cams(src)]
    if not cams:
        raise NotReady("영상 없음", f"{src_id} 와 {dst_id} 에 같은 카메라 영상이 없습니다")
    ea, eb = episode_rows(src), episode_rows(dst)
    cuts = ((dst.get("trim") or {}).get("episodes")) or {}
    va, vb = f"/api/datasets/{quote(src_id, safe='/')}/videos", f"/api/datasets/{quote(dst_id, safe='/')}/videos"
    ra, rb = quote(str(src.get("rev") or 0)), quote(str(dst.get("rev") or 0))
    out = []
    for ep in sorted(eb):
        if ep not in ea:
            continue
        a, b = ea[ep], eb[ep]
        try:
            row = []
            for c in cams:
                row.append({"name": c.split(".")[-1],
                            "src": f"{va}/{quote(c)}/{int(a[f'videos/{c}/chunk_index'])}/{int(a[f'videos/{c}/file_index'])}?v={ra}",
                            "dst": f"{vb}/{quote(c)}/{int(b[f'videos/{c}/chunk_index'])}/{int(b[f'videos/{c}/file_index'])}?v={rb}",
                            "a0": float(a[f"videos/{c}/from_timestamp"]), "a1": float(a[f"videos/{c}/to_timestamp"]),
                            "b0": float(b[f"videos/{c}/from_timestamp"]), "b1": float(b[f"videos/{c}/to_timestamp"])})
            n_src, n_dst = int(a["length"]), int(b["length"])
        except (KeyError, TypeError, ValueError):
            continue
        cut = cuts.get(str(ep))
        if isinstance(cut, dict) and "lead_cut" in cut and "tail_cut" in cut:
            lead, tail = int(cut["lead_cut"]), int(cut["tail_cut"])
        else:
            lead = max(0, round((row[0]["b0"] - row[0]["a0"]) * fps))
            tail = max(0, n_src - n_dst - lead)
        out.append({"episode": ep, "lead_cut_s": round(lead / fps, 2), "tail_cut_s": round(tail / fps, 2),
                    "before_s": round(n_src / fps, 2), "after_s": round(n_dst / fps, 2),
                    "skipped": "" if lead or tail else "자른 곳 없음", "cams": row})
    return out
