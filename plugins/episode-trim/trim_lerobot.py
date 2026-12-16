"""LeRobot v3.0 데이터셋의 정리본을 만든다 — 시작·끝 정지만 자르고, 영상은 다시 만들지 않는다 (DESIGN.md 3장).

v3.0 은 에피소드마다 영상의 시작·끝 시각(videos/<cam>/from_timestamp, to_timestamp)을 표에 적는다. 남는 프레임이
한 덩어리이면 그 시각과 표(parquet)만 고쳐 원본 영상을 그대로 쓸 수 있다 → 빠르고, 남는 프레임은 원본과 픽셀까지 같다.

원본은 읽기만 한다. 새 폴더를 만들고, 같은 이름이 있으면 거절한다.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from trim_core import TrimParams, apply_manual, plan

NUMERIC_SKIP = {"timestamp", "frame_index", "episode_index", "index", "task_index"}


def _read_parquets(root: Path, sub: str) -> list[tuple[Path, pd.DataFrame]]:
    return [(f, pd.read_parquet(f)) for f in sorted((root / sub).rglob("*.parquet"))]


def analyze_dataset(src: Path, p: TrimParams, manual: dict | None = None) -> tuple[dict, dict[int, object]]:
    """미리보기 — 에피소드마다 얼마나 잘리는지. 아무것도 쓰지 않는다.

    manual: {에피소드: [남길 첫 프레임, 남길 마지막 프레임]} — 사람이 바꾼 범위. 자동값은 계획에 함께 남는다.
    """
    info = json.loads((src / "meta" / "info.json").read_text())
    fps = float(info["fps"])
    data = pd.concat([d for _, d in _read_parquets(src, "data")], ignore_index=True).sort_values("index")
    plans = {}
    for ep, g in data.groupby("episode_index", sort=True):
        st = np.stack(g["observation.state"].to_numpy())
        ac = np.stack(g["action"].to_numpy())
        pl = plan(st, ac, fps, p)
        rng = (manual or {}).get(int(ep)) or (manual or {}).get(str(int(ep)))
        if rng:
            apply_manual(pl, st, fps, p, int(rng[0]), int(rng[1]))
        plans[int(ep)] = pl
    tot0 = sum(x.n_before for x in plans.values()); tot1 = sum(x.n_after for x in plans.values())
    summary = {"episodes": len(plans), "frames_before": tot0, "frames_after": tot1,
               "removed_pct": round(100 * (tot0 - tot1) / max(tot0, 1), 1),
               "lead_cut_s_median": round(float(np.median([x.lead_cut for x in plans.values()])) / fps, 2),
               "tail_cut_s_median": round(float(np.median([x.tail_cut for x in plans.values()])) / fps, 2),
               "skipped": {ep: x.skipped for ep, x in plans.items() if x.skipped},
               "middle_pauses": sum(len(x.middle_pauses) for x in plans.values()), "fps": fps,
               "review": sorted(ep for ep, x in plans.items() if x.review),
               "manual": sorted(ep for ep, x in plans.items() if x.manual)}
    return summary, plans


def _episode_stats(rows: pd.DataFrame, features: dict) -> dict:
    """수치 특성의 에피소드 통계 — LeRobot 의 계산 함수를 그대로 쓴다(학습 정규화가 같은 방식으로 읽는다)."""
    from lerobot.datasets.compute_stats import compute_episode_stats

    ep_data, feats = {}, {}
    for k, ft in features.items():
        if ft.get("dtype") in ("video", "image", "string") or k not in rows:
            continue
        v = rows[k].to_numpy()
        ep_data[k] = np.stack(v).astype(np.float32) if v.dtype == object else v.astype(np.float32 if ft["dtype"].startswith("float") else np.int64)
        feats[k] = ft
    return compute_episode_stats(ep_data, feats)


def _link_or_copy_tree(src: Path, dst: Path) -> None:
    """영상은 바뀌지 않으므로 같은 디스크면 하드링크(공간·시간 절약), 안 되면 복사."""
    for f in src.rglob("*"):
        t = dst / f.relative_to(src)
        if f.is_dir():
            t.mkdir(parents=True, exist_ok=True)
            continue
        t.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(f, t)
        except OSError:
            shutil.copy2(f, t)


def build(src: Path, dst: Path, p: TrimParams, note: str = "", manual: dict | None = None) -> dict:
    if p.middle:
        raise ValueError("중간 멈춤 압축은 영상을 새로 만들어야 해서 이 도구(1단계)에서는 지원하지 않는다")
    if dst.exists():
        raise FileExistsError(f"이미 있는 이름입니다: {dst.name} — 다른 이름을 고르세요(원본·기존 사본을 덮어쓰지 않는다)")
    t0 = time.time()
    info = json.loads((src / "meta" / "info.json").read_text())
    if not str(info.get("codebase_version", "")).startswith("v3"):
        raise ValueError(f"LeRobot v3 데이터셋만 지원합니다 (이 데이터셋: {info.get('codebase_version')})")
    fps = float(info["fps"])
    feats = info["features"]
    summary, plans = analyze_dataset(src, p, manual)
    for ep, pl in plans.items():
        assert pl.contiguous, f"에피소드 {ep}: 남는 프레임이 한 덩어리가 아님"

    tmp = dst.with_name(dst.name + ".building")
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / "meta").mkdir(parents=True)

    # 1) 데이터 표 — 남는 줄만, 시각·번호를 다시 매긴다. 파일 나눔(chunk/file)은 원본 그대로
    data_files = _read_parquets(src, "data")
    allrows = pd.concat([d.assign(_file=str(f.relative_to(src))) for f, d in data_files], ignore_index=True).sort_values("index")
    kept = []
    for ep, g in allrows.groupby("episode_index", sort=True):
        pl = plans[int(ep)]
        g = g.iloc[np.flatnonzero(pl.keep)].copy()
        g["frame_index"] = np.arange(len(g), dtype=np.int64)
        g["timestamp"] = (g["frame_index"] / fps).astype(np.float32)
        kept.append(g)
    new = pd.concat(kept, ignore_index=True)
    new["index"] = np.arange(len(new), dtype=np.int64)
    for rel, g in new.groupby("_file", sort=False):
        out = tmp / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        g.drop(columns=["_file"]).reset_index(drop=True).to_parquet(out, index=False)

    # 2) 에피소드 표 — 길이, 전체 번호 범위, 영상 시작·끝 시각, 수치 통계
    ep_files = _read_parquets(src, "meta/episodes")
    cams = [k for k, v in feats.items() if v.get("dtype") == "video"]
    bounds = new.groupby("episode_index")["index"].agg(["min", "max"])
    for f, e in ep_files:
        e = e.copy()
        upd: dict[str, list] = {}
        for i in range(len(e)):
            row = e.iloc[i]
            ep = int(row["episode_index"]); pl = plans[ep]
            first, n = pl.first, pl.n_after
            vals = {"length": n, "dataset_from_index": int(bounds.loc[ep, "min"]),
                    "dataset_to_index": int(bounds.loc[ep, "max"]) + 1}
            for c in cams:
                f0 = float(row[f"videos/{c}/from_timestamp"]) + first / fps
                vals[f"videos/{c}/from_timestamp"] = f0
                vals[f"videos/{c}/to_timestamp"] = f0 + n / fps
            for k, d in _episode_stats(new[new.episode_index == ep], feats).items():
                for sk, sv in d.items():
                    vals[f"stats/{k}/{sk}"] = np.asarray(sv).reshape(-1)    # 표에는 1차원 목록으로 저장돼 있다
            for col, v in vals.items():
                if col in e.columns:
                    upd.setdefault(col, list(e[col]))[i] = v
        for col, v in upd.items():
            e[col] = pd.Series(v, index=e.index, dtype=e[col].dtype)
        out = tmp / f.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        e.to_parquet(out, index=False)

    # 3) 전체 통계 — 수치 특성은 새 에피소드 통계를 모은 값, 영상 통계는 원본(잘린 프레임은 정지 장면이라 차이가 작다 — 근사)
    from lerobot.datasets.compute_stats import aggregate_stats

    stats = json.loads((src / "meta" / "stats.json").read_text())
    per_ep = [_episode_stats(g, feats) for _, g in new.groupby("episode_index", sort=True)]
    agg = aggregate_stats(per_ep)
    for k, d in agg.items():
        stats[k] = {sk: np.asarray(sv).tolist() for sk, sv in d.items()}
    (tmp / "meta" / "stats.json").write_text(json.dumps(stats, indent=4))

    # 4) 정보·기타 메타, 영상(그대로)
    info["total_frames"] = int(len(new))
    (tmp / "meta" / "info.json").write_text(json.dumps(info, indent=4))
    for name in os.listdir(src / "meta"):
        s = src / "meta" / name
        if s.is_file() and name not in ("info.json", "stats.json", "piper_notes.json", "trim_report.json"):
            shutil.copy2(s, tmp / "meta" / name)
    if (src / "videos").exists():
        _link_or_copy_tree(src / "videos", tmp / "videos")

    report = {"source": str(src), "made_at": time.strftime("%Y-%m-%d %H:%M:%S"), "tool": "episode-trim",
              "rule": "시작·끝 정지만 자름(두 팔·그리퍼 상태와 명령 모두 정지, 움직임은 min_move_s 이상), 영상 재인코딩 없음. "
                      "사람이 바꾼 에피소드는 episodes.<n>.manual 에 자동값과 바꾼 값이 함께 있다",
              "params": p.__dict__, "summary": summary,
              "episodes": {ep: pl.to_dict(fps) for ep, pl in plans.items()}}
    (tmp / "meta" / "trim_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    old = {}
    try:
        old = json.loads((src / "meta" / "piper_notes.json").read_text())
    except (OSError, ValueError):
        pass
    (tmp / "meta" / "piper_notes.json").write_text(json.dumps({
        "name": f"{old.get('name') or src.name} — 정리본(시작·끝 정지 {p.keep_s:g}초만 남김)",
        "description": (note + " " if note else "") + f"원본 {src.name} 에서 시작·끝 정지를 잘라 낸 사본(원본은 그대로). "
                       f"프레임 {summary['frames_before']}→{summary['frames_after']} (−{summary['removed_pct']}%). "
                       f"규칙·에피소드별 범위는 meta/trim_report.json."}, ensure_ascii=False, indent=1))
    tmp.rename(dst)                    # 다 만든 뒤에 이름을 붙인다 — 중간에 실패하면 반쯤 만든 사본이 목록에 안 보인다
    report["seconds"] = round(time.time() - t0, 1)
    return report


def verify(src: Path, dst: Path, per_episode: int = 3) -> dict:
    """새 사본을 LeRobot 으로 다시 열어, 남긴 프레임이 원본의 같은 프레임과 같은지(상태·명령·영상 픽셀) 본다."""
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    rep = json.loads((dst / "meta" / "trim_report.json").read_text())
    a = LeRobotDataset("verify/src", root=src)
    b = LeRobotDataset("verify/dst", root=dst)
    cams = [k for k, v in a.meta.features.items() if v.get("dtype") == "video"]
    ea, eb = a.meta.episodes, b.meta.episodes
    checked, bad = 0, []
    for ep, r in rep["episodes"].items():
        ep = int(ep)
        a0, b0 = int(ea[ep]["dataset_from_index"]), int(eb[ep]["dataset_from_index"])
        n = int(eb[ep]["dataset_to_index"]) - b0
        for j in sorted({0, n // 2, n - 1})[:per_episode]:
            x, y = a[a0 + r["first_kept"] + j], b[b0 + j]
            same = torch.equal(x["observation.state"], y["observation.state"]) and torch.equal(x["action"], y["action"])
            same = same and all(torch.equal(x[c], y[c]) for c in cams)
            checked += 1
            if not same:
                bad.append((ep, j))
    return {"checked_frames": checked, "mismatches": bad, "ok": not bad}
