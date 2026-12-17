"""녹화 점검 — 에피소드 하나의 팔 기록을 받아 판정과 이유를 낸다.

게이트웨이·버스·카메라를 모르는 순수 계산이다. 플러그인(main.py)도, 저장된 데이터셋을 돌리는
검증 스크립트(tools/check_dataset.py)도 이 함수 하나를 쓴다. 그래야 녹화 중 판정과 나중 검증이
같은 규칙이다.

입력 값의 눈금은 PIPER Studio 의 정규화 눈금이다: 관절 -100..100, 그리퍼 0(닫힘)..100(열림).
플러그인 SDK 의 `ArmState.joints` 와 데이터셋 `observation.state` 가 같은 눈금이다.

판정 규칙과 근거는 DESIGN.md 「판정 기준」 표에 있다. 기준값은 config 로 바꿀 수 있고, 기본값은
사내 데이터셋 검증으로 맞춘다(DESIGN.md 「검증」).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

GOOD, NOTE, CHECK, REDO = "사용 가능", "트리밍 대상", "검토 필요", "재녹화 필요"
# 판정 네 단계 — 원칙: 재녹화는 편집으로 못 고치는 것에만 권한다:
#   사용 가능 · 트리밍 대상(정지 구간만 잘라 내면 됨 — 다시 찍지 않는다, 알림 없음) · 검토 필요(사람이 보고 정함) ·
#   재녹화 필요(편집으로 못 고침: 안 움직임, 안 집음, 크게 헤맴)
# 트리밍 대상 = 사람 눈에는 괜찮아 보이지만 학습에는 해로운 정지 습관. 카드에만 보이고 알림은 띄우지 않는다.
#   사람 판정 대조에서 1.6~2초의 시작 전 정지는 사람이 문제로 보지 않았다(DESIGN.md 「검증」).
#   경고가 너무 잦으면 초보자는 경고를 무시하게 된다 → 가벼운 정지는 트리밍 대상으로 내리고 세션 요약에서 습관으로 묶어 알린다.
_RANK = {GOOD: 0, NOTE: 1, CHECK: 2, REDO: 3}


@dataclass
class Limits:
    """판정 기준. 단위: 속도는 정규화 눈금/초, 시간은 초."""

    move_speed: float = 3.0        # 이보다 빠르면 "움직인다"
    move_hold_s: float = 0.2       # 이만큼 이어져야 움직임으로 친다 (손떨림·잡음 제외)
    lead_note_s: float = 1.5       # 시작 전 정지가 이보다 길면 트리밍 대상 (정상 데이터셋 90번째 백분위 1.1~1.5초, 실측)
    tail_check_s: float = 3.0      # 끝난 뒤 정지가 이보다 길면 트리밍 대상
    pause_s: float = 1.0           # 동작 중 이보다 긴 멈춤을 "중간 멈춤"으로 센다
    pause_check_n: int = 2         # 중간 멈춤이 최소 이만큼은 돼야 트리밍 대상
    pause_extra_n: int = 2         # 앞 에피소드들의 보통 횟수보다 이만큼 더 멈추면 트리밍 대상
    grip_delta: float = 8.0        # 열린 값에서 이만큼 닫혀야 "닫았다"로 본다 (큰 사과는 85→70~74, 실측)
    end_delta: float = 15.0        # 끝 그리퍼 값이 시작 값과 이만큼 다르면 기록(판정에는 안 씀 — 헛경보가 많았다, DESIGN.md 「검증」)
    start_pose_check: float = 20.0 # 시작 관절이 앞 에피소드들의 시작 자세(중앙값)와 이만큼 다르면 검토 필요
    expect_grip: bool = True       # 이 작업은 집기가 있다
    length_check_ratio: float = 1.6  # 동작 시간이 기준의 이 배 이상(또는 1/배 이하)이면 검토 필요
    length_redo_ratio: float = 2.5   # 이 배 이상이면 다시 찍기 권장
    jitter_check_ratio: float = 2.0  # 떨림 지수가 기준의 이 배 이상이면 검토 필요
    min_ref: int = 3               # 비교 기준이 되는 앞 에피소드가 이만큼 쌓여야 길이·떨림을 비교한다
    ref_window: int = 20           # 비교 기준으로 쓰는 최근 에피소드 수 (손에 익어 가는 것을 따라간다)
    gap_check_s: float = 0.5       # 팔 값이 이보다 오래 끊기면 검토 필요

    @classmethod
    def from_config(cls, cfg: dict) -> "Limits":
        known = {k: v for k, v in (cfg or {}).items() if k in cls.__dataclass_fields__}
        return cls(**known)


@dataclass
class Finding:
    level: str      # GOOD / NOTE / CHECK / REDO
    code: str       # 기계가 읽는 이름 (기록·집계용)
    text: str       # 사람이 읽는 한 줄

    def to_dict(self) -> dict:
        return {"level": self.level, "code": self.code, "text": self.text}


@dataclass
class Result:
    verdict: str
    findings: list[Finding] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"verdict": self.verdict,
                "findings": [f.to_dict() for f in self.findings],
                "metrics": self.metrics}


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """참(True)이 이어진 구간 [시작, 끝) 목록."""
    if mask.size == 0:
        return []
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def _moving_mask(t: np.ndarray, speed: np.ndarray, lim: Limits) -> np.ndarray:
    """속도가 기준을 넘고 그 상태가 move_hold_s 이상 이어진 표본만 참."""
    raw = speed > lim.move_speed
    out = np.zeros_like(raw)
    for a, b in _runs(raw):
        if t[b - 1] - t[a] >= lim.move_hold_s:
            out[a:b] = True
    return out


def _speed(t: np.ndarray, q: np.ndarray) -> np.ndarray:
    """관절 6개 중 가장 빠른 관절의 속도(눈금/초). 표본 수 N 에 맞춰 첫 값을 복제한다."""
    if len(t) < 2:
        return np.zeros(len(t))
    dt = np.diff(t)
    dt[dt <= 0] = np.nan
    v = np.abs(np.diff(q, axis=0)) / dt[:, None]
    v = np.nan_to_num(np.nanmax(v, axis=1), nan=0.0)
    # 5표본 이동 중앙값 — 한 표본짜리 튐(통신 지연 뒤 몰려 온 값)이 움직임으로 보이지 않게
    k = 5
    if len(v) >= k:
        pad = np.pad(v, (k // 2, k // 2), mode="edge")
        v = np.median(np.lib.stride_tricks.sliding_window_view(pad, k), axis=1)
    return np.concatenate(([v[0]], v))


def analyze(t, arms: dict, ref: list[dict] | None = None, limits: Limits | None = None) -> Result:
    """에피소드 하나를 점검한다.

    t     : 표본 시각(초), 길이 N, 증가 순서
    arms  : {팔 이름: (N, 7) 배열 — joint1..joint6, gripper}
    ref   : 앞 에피소드들의 metrics 목록 (길이·떨림 비교 기준). 다시 찍은 것은 빼고 넘긴다
    """
    lim = limits or Limits()
    t = np.asarray(t, dtype=float)
    findings: list[Finding] = []
    m: dict = {"samples": int(len(t))}

    if len(t) < 10 or not arms:
        return Result(CHECK, [Finding(CHECK, "too_short", "팔 기록이 너무 짧아 점검하지 못했습니다")], m)

    t = t - t[0]
    m["duration_s"] = round(float(t[-1]), 2)

    # 표본 끊김 — 팔 상태가 안 왔으면 아래 판정이 모두 흔들린다
    gaps = np.diff(t)
    m["max_gap_s"] = round(float(gaps.max()), 3)
    m["sample_hz"] = round(float((len(t) - 1) / t[-1]), 1) if t[-1] > 0 else 0.0
    if gaps.max() > lim.gap_check_s:
        findings.append(Finding(CHECK, "gap", f"팔 값이 {gaps.max():.1f}초 끊긴 구간이 있습니다 — 팔 연결을 확인하세요"))

    # 움직임 — 두 팔이면 어느 한 팔이라도 움직이면 움직이는 것 (쉬는 팔은 내내 정지다)
    # 그리퍼만 움직이는 순간(집는 동안)도 움직임이다 — 관절 6개 + 그리퍼 7개 중 가장 빠른 것
    speeds = {name: _speed(t, np.asarray(a, dtype=float)[:, :7]) for name, a in arms.items()}
    speed = np.max(np.vstack(list(speeds.values())), axis=0)
    moving = _moving_mask(t, speed, lim)
    runs = _runs(moving)
    m["moved_arms"] = [n for n, s in speeds.items() if _moving_mask(t, s, lim).any()]

    if not runs:
        findings.append(Finding(REDO, "no_motion", "팔이 움직이지 않았습니다"))
        return Result(REDO, findings, m)

    onset, end = runs[0][0], runs[-1][1] - 1
    lead, tail = float(t[onset]), float(t[-1] - t[end])
    active = float(t[end] - t[onset])
    m.update(lead_idle_s=round(lead, 2), tail_idle_s=round(tail, 2), active_s=round(active, 2))

    # 정지 구간은 잘라 내면 되므로(사내 실험: 정지 압축 뒤 출발 지연 20초 이상 → 2.5초, Cowling 2026) 길어도 재녹화를 요구하지 않는다
    if lead > lim.lead_note_s:
        findings.append(Finding(NOTE, "lead_idle", f"시작 후 {lead:.1f}초 대기 — 트리밍으로 정리됩니다. 다음부터는 녹화가 시작되면 바로 움직이세요"))
    if tail > lim.tail_check_s:
        findings.append(Finding(NOTE, "tail_idle", f"작업 후 {tail:.1f}초 정지 — 트리밍으로 정리됩니다. 끝나면 바로 다음(→)으로 넘기세요"))

    # 중간 멈춤 — 동작 사이의 정지 구간
    pauses = [float(t[b] - t[a - 1]) for (_, a), (b, _) in zip(runs[:-1], runs[1:])]
    spans = [(float(t[a - 1]), float(t[b])) for (_, a), (b, _) in zip(runs[:-1], runs[1:])]
    long_pauses = [p for p in pauses if p >= lim.pause_s]
    m["pause_spans"] = [[round(x, 1), round(y, 1)] for x, y in spans if y - x >= lim.pause_s]
    m["pauses"] = len(long_pauses)
    m["pause_total_s"] = round(sum(long_pauses), 2)
    # 실동작 시간 — 동작 구간에서 멈춘 시간을 뺀 것. 길이 비교는 이것으로 한다(멈춤은 트리밍으로 줄어들므로 헤맴과 구분)
    m["moving_s"] = round(max(0.0, active - sum(long_pauses)), 2)

    # 떨림 지수 — 움직이는 구간에서 관절 가속도 크기의 평균 (기준과 상대 비교만 한다)
    jit = []
    for a in arms.values():
        q = np.asarray(a, dtype=float)[onset:end + 1, :6]
        if len(q) >= 3:
            jit.append(float(np.mean(np.abs(np.diff(q, n=2, axis=0)))))
    m["jitter"] = round(max(jit), 4) if jit else 0.0

    # 그리퍼 — 어느 팔이라도 "열린 상태에서 닫는" 동작이 있었는가, 시작과 다른 상태로 끝났는가
    #   시작 값과 비교하면 안 된다: 닫힌 채 시작해서 열고→집는 작업자도 있다(사내 데이터 실측)
    grip = {}
    for name, a in arms.items():
        g = np.asarray(a, dtype=float)[:, 6]
        seg = g[onset:end + 1]
        drop = float(np.max(np.maximum.accumulate(seg) - seg)) if len(seg) else 0.0
        g0, gend = float(g[0]), float(g[-1])
        grip[name] = {"start": round(g0, 1), "min": round(float(seg.min()), 1), "max": round(float(seg.max()), 1),
                      "end": round(gend, 1), "close_drop": round(drop, 1),
                      "closed": drop >= lim.grip_delta, "end_differs": abs(gend - g0) >= lim.end_delta}
    m["gripper"] = grip
    if lim.expect_grip and not any(v["closed"] for v in grip.values()):
        findings.append(Finding(REDO, "no_grip", "그리퍼가 닫히지 않았습니다 — 물체를 집지 않은 에피소드입니다"))
    # (끝 그리퍼가 시작과 다른가는 기록만 한다 — 볼트·너트 작업 16개 중 4개 헛경보, DESIGN.md 「검증」)

    # 시작 자세 — 첫 표본의 관절(팔 이름 순서로 이어 붙임)을 앞 에피소드들의 시작 자세와 비교한다
    names = sorted(arms)
    m["start_pose"] = [round(float(v), 2) for n in names for v in np.asarray(arms[n], dtype=float)[0, :6]]
    m["arm_names"] = names

    # 앞 에피소드와 비교 (시작 자세·중간 멈춤·길이·떨림) — 측정값만으로 하므로 나중에 다시 돌릴 수 있다(review)
    findings += relative_findings(m, ref, lim)

    verdict = max((f.level for f in findings), key=_RANK.get, default=GOOD)
    if verdict == GOOD:
        findings.append(Finding(GOOD, "ok", "문제를 찾지 못했습니다"))
    return Result(verdict, findings, m)


def admit(res: "Result") -> bool:
    """비교 기준에 넣을 에피소드인가 — 사용 가능·트리밍 대상만 넣는다.

    "검토 필요"까지 넣으면 이상한 에피소드가 기준을 끌고 간다(처음 몇 개가 나쁘면 그 뒤 판정이 다 틀어진다).
    """
    return res.verdict in (GOOD, NOTE) and bool(res.metrics.get("active_s"))


def relative_findings(m: dict, ref: list[dict] | None, lim: Limits) -> list[Finding]:
    """앞 에피소드들(ref)과 비교하는 항목. 측정값(m)만 쓴다.

    기준은 최근 lim.ref_window 개만 쓴다 — 녹화할수록 손에 익어 동작이 달라지므로, 오래된 서툰 에피소드가
    기준에 남아 있으면 지금 실력과 안 맞는다(DESIGN.md 「판정 기준」).
    """
    out: list[Finding] = []
    ref = [r for r in (ref or []) if r.get("active_s")][-lim.ref_window:]
    m["ref_n"] = len(ref)
    if len(ref) < lim.min_ref or not m.get("active_s"):
        return out
    # 길이는 실동작 시간으로 비교한다 — 오래 서 있던 것(트리밍으로 고쳐짐)과 헤맨 것(못 고침)을 가른다
    def mv(r):
        return float(r.get("moving_s", r.get("active_s")) or 0)
    active = mv(m)

    # 시작 자세 — 기준들의 시작 자세 중앙값과 가장 큰 관절 차이
    sp = m.get("start_pose") or []
    refs_sp = [r["start_pose"] for r in ref if len(r.get("start_pose") or []) == len(sp)]
    if sp and len(refs_sp) >= lim.min_ref:
        dev = np.abs(np.asarray(sp) - np.median(np.asarray(refs_sp, dtype=float), axis=0))
        m["start_pose_dev"] = round(float(dev.max()), 1)
        if dev.max() > lim.start_pose_check:
            k = int(dev.argmax())
            names = m.get("arm_names") or ["팔"] * (len(sp) // 6 or 1)
            out.append(Finding(CHECK, "start_pose", f"시작 자세가 평소와 다릅니다({names[k // 6]} 관절{k % 6 + 1}, {dev.max():.0f} 눈금 차이) — 일부러 다른 자세에서 시작한 것이 아니면 원위치에서 시작하세요"))

    # 중간 멈춤 — 몇 번 멈추는 것이 정상인지는 작업마다 다르다(사과 3~6번, 바코드 1~2번 실측)
    ref_p = [r["pauses"] for r in ref if "pauses" in r]
    if len(ref_p) >= lim.min_ref and "pauses" in m:
        usual = float(np.median(ref_p))
        m["pauses_usual"] = usual
        if m["pauses"] >= max(lim.pause_check_n, usual + lim.pause_extra_n):
            spans = ", ".join(f"{x:.0f}~{y:.0f}초" for x, y in (m.get("pause_spans") or [])[:4])
            out.append(Finding(NOTE, "pauses", f"동작 중간에 {m['pauses']}번 멈춤(보통 {usual:.0f}번 — {spans}) — 멈춘 구간은 트리밍으로 압축됩니다. 머뭇거리지 말고 이어서 움직이세요"))

    # 길이 — 이 에피소드와 두 번째로 가까운 기준의 길이와 비교.
    #   중앙값과 비교하면 길이가 두 종류인 작업(바코드: 약 14초 / 약 25초)에서 짧은 쪽이 전부 걸렸다(DESIGN.md 「검증」)
    #   단, 비슷한 길이(±30%)가 기준의 1/4 이상일 때만 "길이 종류"로 인정한다. 그보다 적으면 서툴던 몇 개끼리
    #   서로를 정상으로 만들어 버린다(처음 3개가 모두 길었던 경우) → 그때는 전체 중앙값과 비교한다.
    lens = np.array([mv(r) for r in ref], dtype=float)
    logd = np.abs(np.log(np.maximum(lens, 1e-3) / max(active, 1e-3)))
    support = int((logd < np.log(1.3)).sum())
    if support >= max(2, int(np.ceil(0.25 * len(lens)))):
        med = float(lens[np.argsort(logd)[min(1, len(lens) - 1)]])
    else:
        med = float(np.median(lens))
    ratio = active / med if med > 0 else 1.0
    m["length_ratio"] = round(ratio, 2)
    if ratio >= lim.length_redo_ratio:
        out.append(Finding(REDO, "too_long", f"실제로 움직인 시간이 비슷한 에피소드보다 {ratio:.1f}배 깁니다({active:.1f}초, 가장 가까운 것 {med:.1f}초) — 헤맨 시연은 편집으로 고칠 수 없습니다"))
    elif ratio >= lim.length_check_ratio:
        out.append(Finding(CHECK, "long", f"실제로 움직인 시간이 비슷한 에피소드보다 {ratio:.1f}배 깁니다({active:.1f}초, 가장 가까운 것 {med:.1f}초)"))
    elif ratio <= 1 / lim.length_check_ratio:
        out.append(Finding(CHECK, "short", f"실제로 움직인 시간이 비슷한 에피소드의 {ratio:.1f}배로 짧습니다({active:.1f}초, 가장 가까운 것 {med:.1f}초) — 끝까지 했는지 확인하세요"))

    # 떨림
    jref = [r["jitter"] for r in ref if r.get("jitter")]
    if jref and m.get("jitter"):
        jr = m["jitter"] / float(np.median(jref))
        m["jitter_ratio"] = round(jr, 2)
        if jr >= lim.jitter_check_ratio:
            out.append(Finding(CHECK, "jitter", f"움직임 떨림이 평소보다 {jr:.1f}배 큽니다 — 천천히 일정하게 움직이세요"))
    return out


def review(metrics: list[dict], lim: Limits | None = None) -> dict[int, list[Finding]]:
    """다시 보기 — 녹화가 끝난 뒤 이번 녹화 전체를 기준으로 상대 항목을 다시 판정한다.

    녹화 중에는 "앞 에피소드"만 기준이라, 처음 몇 개가 서툴렀거나 점점 손에 익어 달라졌으면 그때는 못 잡는다.
    끝난 뒤에는 자기를 뺀 나머지 전부(사용 가능·트리밍 대상이었던 것)를 기준으로 다시 보고, 그때와 달리 걸리는 것만 돌려준다.
    돌려주는 것: {metrics 목록의 위치: 새로 걸린 항목}.
    """
    lim = lim or Limits()
    wide = Limits(**{**lim.__dict__, "ref_window": 10 ** 6})
    pool = [i for i, x in enumerate(metrics) if x.get("admitted")]
    out: dict[int, list[Finding]] = {}
    for i, x in enumerate(metrics):
        others = [metrics[j] for j in pool if j != i]
        then = set(x.get("relative_codes") or [])
        now = relative_findings(dict(x), others, wide)
        new = [f for f in now if f.code not in then]
        if new:
            out[i] = new
    return out
