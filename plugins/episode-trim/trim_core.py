"""정리본 만들기 — 에피소드 하나에서 남길 프레임을 정한다 (순수 계산, LeRobot·영상과 무관).

규칙과 근거는 DESIGN.md 2·4장. 요약:
- 정지 = 두 팔 관절·그리퍼의 상태(observation.state)와 명령(action)이 **모두** 거의 안 변함 (Meituan-R0, Phoenix).
  명령까지 보는 이유: 상태는 멈췄어도 사람이 리더 팔을 움직이기 시작했으면 그 프레임은 출발의 일부다.
  그리퍼 열고 닫기는 정지가 아니다(그리퍼 값이 상태·명령에 들어 있다 — SAIL, Retiming).
- 움직임은 min_move_s 이상 이어져야 움직임으로 친다 — 잡음 한 프레임이 정지 구간을 끊지 않게 (Spa-Bench 5프레임 연속).
- 기본은 시작 전·끝난 뒤 정지만 자른다 (Meituan-R0, Phoenix). 중간 멈춤은 보고만 한다 (Chen IROS 2025: 일괄 제거 시 성능 하락).
- 출발 직전·멈춘 직후 keep_s 는 남긴다 (Spa-Bench 5프레임, 사내 편집 실험 0.53초, Studio feature/target-conditioning.md A-6 "고정 길이").
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class TrimParams:
    still_speed: float = 4.5     # 눈금/초. 상태·명령의 모든 값이 이보다 느리게 변하면 정지 (사내 편집 실험: 15fps 에서 프레임당 0.3)
    min_move_s: float = 0.2      # 움직임이 이만큼 이어져야 움직임 (녹화 점검 move_hold_s 와 같다)
    keep_s: float = 0.5          # 출발 직전·멈춘 직후 남기는 길이(초) (사내 편집 실험: 8프레임 = 0.53초)
    min_after_s: float = 1.0     # 자른 뒤 이보다 짧아지면 자르지 않는다
    lead: bool = True            # 시작 전 정지를 줄인다
    tail: bool = True            # 끝난 뒤 정지를 줄인다
    middle: bool = False         # 중간 멈춤을 줄인다 — 영상을 새로 만들어야 해서 이 도구 1단계에서는 쓰지 않는다
    review_drift: float = 1.0    # 잘릴 구간 안에서 관절이 남는 경계 장면보다 이만큼 넘게 달라지면 "확인 권장" (실측 99% 0.55 눈금)
    review_cut_s: float = 3.0    # 한쪽에서 이보다 길게 잘리면 "확인 권장" (실측 90% 시작 1.3초·끝 2.1초)


@dataclass
class TrimPlan:
    keep: np.ndarray                         # bool[N] — 남길 프레임
    n_before: int
    n_after: int
    lead_cut: int = 0                        # 시작 전에서 뺀 프레임 수
    tail_cut: int = 0
    middle_cut: int = 0
    middle_pauses: list[tuple[int, int]] = field(default_factory=list)   # 중간 멈춤 [시작, 끝) — 보고용
    skipped: str = ""                        # 자르지 않은 이유 (있으면 원본 그대로)
    lead_drift: float = 0.0                  # 잘린 시작 구간 안에서 관절이 남은 첫 장면과 가장 많이 다른 정도(눈금)
    tail_drift: float = 0.0
    moving: list[tuple[int, int]] = field(default_factory=list)   # 움직임 구간 [시작, 끝) — 화면의 편집 경고용
    review: list[str] = field(default_factory=list)              # "확인 권장" 이유
    manual: dict | None = None               # 사람이 바꾼 값 (자동값과 함께 기록)

    @property
    def first(self) -> int:
        idx = np.flatnonzero(self.keep)
        return int(idx[0]) if len(idx) else 0

    @property
    def last(self) -> int:
        idx = np.flatnonzero(self.keep)
        return int(idx[-1]) if len(idx) else self.n_before - 1

    @property
    def contiguous(self) -> bool:
        """남는 프레임이 한 덩어리인가 — 그렇다면 영상을 새로 만들지 않고 앞뒤만 잘라 낼 수 있다."""
        idx = np.flatnonzero(self.keep)
        return len(idx) > 0 and int(idx[-1] - idx[0] + 1) == len(idx)

    def to_dict(self, fps: float) -> dict:
        return {"before": self.n_before, "after": self.n_after, "lead_cut": self.lead_cut, "tail_cut": self.tail_cut,
                "middle_cut": self.middle_cut, "first_kept": self.first, "last_kept": self.last, "skipped": self.skipped,
                "lead_drift": round(self.lead_drift, 2), "tail_drift": round(self.tail_drift, 2),
                "review": self.review, "manual": self.manual,
                "lead_cut_s": round(self.lead_cut / fps, 2), "tail_cut_s": round(self.tail_cut / fps, 2),
                "middle_pauses_s": [[round(a / fps, 1), round(b / fps, 1)] for a, b in self.middle_pauses]}


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def still_mask(state: np.ndarray, action: np.ndarray, fps: float, p: TrimParams) -> np.ndarray:
    """프레임 i 가 정지인가. 짧은 움직임(잡음)은 정지로 되돌린다."""
    thr = p.still_speed / fps
    ds = np.r_[0.0, np.abs(np.diff(np.asarray(state, float), axis=0)).max(axis=1)]
    da = np.r_[0.0, np.abs(np.diff(np.asarray(action, float), axis=0)).max(axis=1)]
    still = (ds < thr) & (da < thr)
    m = max(1, int(round(p.min_move_s * fps)))
    for a, b in _runs(~still):
        if b - a < m:
            still[a:b] = True
    return still


def plan(state: np.ndarray, action: np.ndarray, fps: float, p: TrimParams | None = None) -> TrimPlan:
    p = p or TrimParams()
    n = len(state)
    keep = np.ones(n, bool)
    out = TrimPlan(keep=keep, n_before=n, n_after=n)
    if n == 0:
        out.skipped = "빈 에피소드"
        return out
    still = still_mask(state, action, fps, p)
    if still.all():
        out.skipped = "전부 정지 — 일부러 찍은 것(목표 없음 등)인지 검토"
        return out
    k = max(1, int(round(p.keep_s * fps)))
    for a, b in _runs(still):
        is_lead, is_tail = a == 0, b == n
        if not is_lead and not is_tail:
            if b - a > k:
                out.middle_pauses.append((a, b))
            if not p.middle or b - a <= k:
                continue
        if b - a <= k or (is_lead and not p.lead) or (is_tail and not p.tail):
            continue
        cut = (a, b - k) if is_lead else (a + k, b)     # 시작 전은 출발 직전 k 를, 나머지는 멈춘 직후 k 를 남긴다
        keep[cut[0]:cut[1]] = False
        size = cut[1] - cut[0]
        if is_lead:
            out.lead_cut += size
        elif is_tail:
            out.tail_cut += size
        else:
            out.middle_cut += size
    if keep.sum() < p.min_after_s * fps:
        out.keep[:] = True
        out.lead_cut = out.tail_cut = out.middle_cut = 0
        out.skipped = f"자르면 {p.min_after_s:g}초보다 짧아짐 — 검토"
    out.n_after = int(out.keep.sum())
    out.moving = _runs(~still)
    _review(out, state, fps, p)
    return out


def _review(out: TrimPlan, state: np.ndarray, fps: float, p: TrimParams) -> None:
    """잘릴 구간 안에 작은 움직임이 남았거나 유난히 많이 잘리면 사람이 보게 표시한다."""
    st = np.asarray(state, float)
    f, l = out.first, out.last
    out.lead_drift = float(np.abs(st[:f] - st[f]).max()) if f > 0 else 0.0
    out.tail_drift = float(np.abs(st[l + 1:] - st[l]).max()) if l < len(st) - 1 else 0.0
    out.review = []
    if out.skipped:
        out.review.append(out.skipped)
    if out.lead_drift > p.review_drift:
        out.review.append(f"잘릴 시작 구간에서 팔이 {out.lead_drift:.1f} 눈금 움직임")
    if out.tail_drift > p.review_drift:
        out.review.append(f"잘릴 끝 구간에서 팔이 {out.tail_drift:.1f} 눈금 움직임")
    if out.lead_cut / fps > p.review_cut_s:
        out.review.append(f"시작에서 {out.lead_cut / fps:.1f}초 잘림")
    if out.tail_cut / fps > p.review_cut_s:
        out.review.append(f"끝에서 {out.tail_cut / fps:.1f}초 잘림")


def apply_manual(out: TrimPlan, state: np.ndarray, fps: float, p: TrimParams, first: int, last: int) -> list[str]:
    """사람이 정한 남길 범위 [first, last] 를 적용한다. 자동값은 out.manual 에 남긴다. 돌려주는 것: 경고."""
    n = out.n_before
    first, last = max(0, min(int(first), n - 1)), max(0, min(int(last), n - 1))
    if last < first:
        first, last = last, first
    auto = {"first": out.first, "last": out.last}
    out.keep[:] = False
    out.keep[first:last + 1] = True
    out.lead_cut, out.tail_cut, out.middle_cut = first, n - 1 - last, 0
    out.n_after = last - first + 1
    out.skipped = ""
    warn = []
    cut_moving = sum(max(0, min(b, first) - a) + max(0, b - max(a, last + 1)) for a, b in out.moving)
    if cut_moving:
        warn.append(f"움직이는 프레임 {cut_moving}개({cut_moving / fps:.1f}초)를 자릅니다")
    if out.n_after < p.min_after_s * fps:
        warn.append(f"남는 길이가 {out.n_after / fps:.1f}초로 짧습니다")
    out.manual = {"auto": auto, "set": {"first": first, "last": last}, "warnings": warn}
    _review(out, state, fps, p)
    out.review = [r for r in out.review if "잘림" not in r]      # 사람이 정한 길이는 다시 경고하지 않는다
    return warn


def analyze(episodes: dict[int, tuple[np.ndarray, np.ndarray]], fps: float, p: TrimParams,
            manual: dict | None = None) -> tuple[dict, dict[int, TrimPlan]]:
    """미리보기 — 에피소드마다 얼마나 잘리는지. episodes: {에피소드: (상태[N, D], 명령[N, D])}.

    manual: {에피소드: [남길 첫 프레임, 남길 마지막 프레임(, 그때 에피소드 길이)]} — 사람이 바꾼 범위. 자동값은 계획에 함께 남는다.
    """
    plans: dict[int, TrimPlan] = {}
    for ep, (st, ac) in sorted(episodes.items()):
        pl = plan(st, ac, fps, p)
        rng = (manual or {}).get(int(ep)) or (manual or {}).get(str(int(ep)))
        if rng:
            apply_manual(pl, st, fps, p, int(rng[0]), int(rng[1]))
        plans[int(ep)] = pl
    tot0 = sum(x.n_before for x in plans.values())
    tot1 = sum(x.n_after for x in plans.values())
    summary = {"episodes": len(plans), "frames_before": tot0, "frames_after": tot1,
               "removed_pct": round(100 * (tot0 - tot1) / max(tot0, 1), 1),
               "lead_cut_s_median": round(float(np.median([x.lead_cut for x in plans.values()] or [0])) / fps, 2),
               "tail_cut_s_median": round(float(np.median([x.tail_cut for x in plans.values()] or [0])) / fps, 2),
               "skipped": {ep: x.skipped for ep, x in plans.items() if x.skipped},
               "middle_pauses": sum(len(x.middle_pauses) for x in plans.values()), "fps": fps,
               "review": sorted(ep for ep, x in plans.items() if x.review),
               "manual": sorted(ep for ep, x in plans.items() if x.manual)}
    return summary, plans


def trim_ranges(plans: dict[int, TrimPlan]) -> dict[str, list[int]]:
    """Studio `/trim` 에 넘길 범위 — 잘리는 에피소드만, {에피소드: [남길 첫 프레임, 남길 마지막 프레임]}(양끝 포함).
    넘기지 않은 에피소드는 Studio 가 그대로 둔다. 남는 프레임이 한 덩어리가 아니면 자를 수 없다(영상을 다시 만들지 않는다)."""
    out: dict[str, list[int]] = {}
    for ep, pl in sorted(plans.items()):
        if pl.n_after >= pl.n_before:
            continue
        if not pl.contiguous:
            raise ValueError(f"에피소드 {ep}: 남는 프레임이 한 덩어리가 아닙니다 — 앞뒤만 자를 수 있습니다")
        out[str(ep)] = [pl.first, pl.last]
    return out

