#!/usr/bin/env python3
"""저장된 LeRobot 데이터셋에 녹화 점검(analysis.analyze)을 돌린다 — 기준값 검증용.

플러그인이 녹화 중에 하는 것과 같은 순서로 돈다: 에피소드를 번호 순서대로 하나씩 점검하고,
"사용 가능"·"트리밍 대상"인 에피소드의 측정값을 비교 기준(ref)에 쌓는다.

    (SDK 개발 환경에서) pip install pandas pyarrow
    python tools/check_dataset.py <데이터셋 폴더>... [--csv 결과.csv] [--config '{"lead_check_s": 1.5}']

데이터셋은 읽기만 한다. `observation.state` 의 이름(`left_joint1.pos` …, 한 팔이면 `joint1.pos` …)으로
팔을 나눈다. 목표 좌표(`target.*`) 같은 다른 열은 쓰지 않는다.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis import Limits, admit, analyze, review  # noqa: E402

JOINTS = [f"joint{i}" for i in range(1, 7)] + ["gripper"]


def arm_columns(names: list[str]) -> dict[str, list[int]]:
    """state 이름 → {팔: [joint1..6, gripper 의 열 번호]}."""
    idx = {n: i for i, n in enumerate(names)}
    arms = {}
    for prefix, arm in (("left_", "left"), ("right_", "right"), ("", "arm")):
        cols = [idx.get(f"{prefix}{j}.pos") for j in JOINTS]
        if all(c is not None for c in cols):
            arms[arm] = cols
    if "left" in arms or "right" in arms:
        arms.pop("arm", None)
    return arms


def load(ds: Path):
    info = json.loads((ds / "meta" / "info.json").read_text())
    names = info["features"]["observation.state"]["names"]
    files = sorted((ds / "data").rglob("*.parquet"))
    if not files:
        return info, None, {}
    df = pd.concat([pd.read_parquet(f, columns=["observation.state", "timestamp", "episode_index", "frame_index"])
                    for f in files], ignore_index=True)
    return info, df, arm_columns(names)


def check(ds: Path, lim: Limits) -> list[dict]:
    info, df, arms = load(ds)
    if df is None or not arms:
        return []
    rows, ref, mets = [], [], []
    for ep, g in df.sort_values(["episode_index", "frame_index"]).groupby("episode_index", sort=True):
        state = np.stack(g["observation.state"].to_numpy())
        t = g["timestamp"].to_numpy(dtype=float)
        res = analyze(t, {a: state[:, c] for a, c in arms.items()}, ref, lim)
        m = res.metrics
        m["admitted"] = admit(res)
        m["relative_codes"] = [f.code for f in res.findings if f.code in REL]
        if m["admitted"]:
            ref.append(m)
        mets.append(m)
        rows.append({"dataset": ds.name, "episode": int(ep), "verdict": res.verdict,
                     "codes": ",".join(f.code for f in res.findings if f.code != "ok"),
                     "reasons": " / ".join(f.text for f in res.findings if f.code != "ok"),
                     **{k: m.get(k) for k in ("duration_s", "lead_idle_s", "tail_idle_s", "active_s", "pauses",
                                              "length_ratio", "jitter", "jitter_ratio", "sample_hz")},
                     "moved_arms": ",".join(m.get("moved_arms", [])),
                     "grip_closed": ",".join(a for a, v in (m.get("gripper") or {}).items() if v["closed"])})
    # 녹화가 끝난 뒤 다시 보기 — 플러그인 세션 요약과 같은 규칙
    for i, new in review(mets, lim).items():
        rows[i]["review"] = ",".join(f.code for f in new)
    return rows


REL = {"start_pose", "pauses", "too_long", "long", "short", "jitter"}


def summarize(rows: list[dict]) -> str:
    df = pd.DataFrame(rows)
    out = []
    for name, g in df.groupby("dataset", sort=False):
        c = Counter(g["verdict"])
        codes = Counter(x for s in g["codes"] for x in s.split(",") if x)
        q = lambda col: g[col].dropna().quantile([0.5, 0.9]).round(2).tolist() if g[col].notna().any() else "-"  # noqa: E731
        out.append(f"{name}: {len(g)}개 | 사용 {c.get('사용 가능', 0)} · 트리밍 {c.get('트리밍 대상', 0)} · 검토 {c.get('검토 필요', 0)} · 재녹화 {c.get('재녹화 필요', 0)}"
                   f" | 시작정지 중앙/90% {q('lead_idle_s')} | 끝정지 {q('tail_idle_s')} | 동작 {q('active_s')}"
                   f" | 걸린 항목 {dict(codes.most_common())}")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("datasets", nargs="+", type=Path)
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--config", default="{}", help="Limits 덮어쓰기 JSON")
    a = ap.parse_args(argv)
    lim = Limits.from_config(json.loads(a.config))
    rows = []
    for ds in a.datasets:
        rows += check(ds, lim)
    if not rows:
        print("점검할 에피소드가 없습니다")
        return 1
    print(summarize(rows))
    if a.csv:
        pd.DataFrame(rows).to_csv(a.csv, index=False, encoding="utf-8-sig")
        print(f"\n에피소드별 결과: {a.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
