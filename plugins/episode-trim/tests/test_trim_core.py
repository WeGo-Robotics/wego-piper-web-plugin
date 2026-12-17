"""trim_core — 남길 프레임 규칙 시험."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trim_core import TrimParams, plan, still_mask  # noqa: E402

FPS = 15


def ep(lead=3.0, move=6.0, tail=3.0, mid_pause=0.0, grip_only=0.0, noise=0.0, seed=0):
    """시작 정지 → 이동(관절1) → [중간 멈춤] → 이동 → [그리퍼만 움직임] → 끝 정지. 상태와 명령은 같게 둔다."""
    rng = np.random.default_rng(seed)
    parts = [np.zeros(int(lead * FPS))]
    half = int(move / 2 * FPS)
    parts.append(np.linspace(0, 30, half))
    parts.append(np.full(int(mid_pause * FPS), 30.0))
    parts.append(np.linspace(30, 60, half))
    parts.append(np.full(int(grip_only * FPS), 60.0))
    parts.append(np.full(int(tail * FPS), 60.0))
    j1 = np.concatenate(parts)
    n = len(j1)
    s = np.zeros((n, 14)); s[:, 0] = j1 + (rng.normal(0, noise, n) if noise else 0); s[:, 6] = 90
    g0 = int((lead + move + mid_pause) * FPS)
    if grip_only:
        s[g0:g0 + int(grip_only * FPS), 6] = np.linspace(90, 40, int(grip_only * FPS))
        s[g0 + int(grip_only * FPS):, 6] = 40
    return s, s.copy()


K = int(round(0.5 * FPS))


def onset_end(s, a):
    moving = np.flatnonzero(~still_mask(s, a, FPS, TrimParams()))
    return int(moving[0]), int(moving[-1])


def test_lead_and_tail_trimmed_keep_short_still():
    s, a = ep(lead=3.0, tail=3.0)
    p = plan(s, a, FPS)
    on, end = onset_end(s, a)
    kept = np.flatnonzero(p.keep)
    assert kept[0] == on - K                     # 출발 직전 0.5초가 남는다
    assert kept[-1] == end + K                   # 멈춘 직후 0.5초가 남는다
    assert p.contiguous and not p.skipped


def test_middle_pause_reported_not_cut_by_default():
    s, a = ep(mid_pause=2.0)
    p = plan(s, a, FPS)
    assert p.middle_cut == 0 and len(p.middle_pauses) == 1 and p.contiguous


def test_gripper_only_motion_is_not_still():
    s, a = ep(tail=2.0, grip_only=1.5)
    p = plan(s, a, FPS)
    last_kept = np.flatnonzero(p.keep)[-1]
    grip_end = int((3.0 + 6.0 + 1.5) * FPS)
    assert last_kept >= grip_end - 1          # 그리퍼가 닫히는 동안은 자르지 않는다


def test_noise_spike_does_not_break_still_run():
    s, a = ep(lead=3.0)
    clean = plan(s, a, FPS).lead_cut
    s[10, 0] += 1.0; a[10, 0] += 1.0           # 한 프레임 튐
    assert plan(s, a, FPS).lead_cut == clean


def test_all_still_is_skipped():
    s = np.zeros((300, 14)); s[:, 6] = 90
    p = plan(s, s.copy(), FPS)
    assert p.skipped and p.n_after == 300


def test_too_short_after_trim_is_skipped():
    s, a = ep(lead=5.0, move=0.4, tail=5.0)
    p = plan(s, a, FPS, TrimParams(min_after_s=2.0))
    assert p.skipped and p.n_after == p.n_before


def test_action_moving_keeps_frame_even_if_state_still():
    s, a = ep(lead=3.0)
    a[30:45, 0] = np.linspace(0, 5, 15)        # 사람이 리더를 먼저 움직이기 시작(팔로워는 아직)
    p = plan(s, a, FPS)
    assert np.flatnonzero(p.keep)[0] <= 31 - K   # 명령이 움직이기 시작한 때를 출발로 본다


def test_slow_drift_inside_cut_is_flagged_for_review():
    s, a = ep(lead=3.0, tail=4.0)
    n = len(s)
    s[n - 50:, 1] += np.linspace(0, 2.0, 50); a[n - 50:, 1] += np.linspace(0, 2.0, 50)   # 끝에서 천천히 2 눈금 내려앉음
    p = plan(s, a, FPS)
    assert any("끝 구간" in r for r in p.review), p.review


def test_long_cut_flagged_and_normal_not_flagged():
    assert plan(*ep(lead=1.5, tail=1.5), FPS).review == []
    assert any("시작에서" in r for r in plan(*ep(lead=5.0), FPS).review)


def test_manual_range_overrides_and_warns_when_cutting_motion():
    from trim_core import apply_manual
    s, a = ep(lead=3.0, tail=3.0)
    p = plan(s, a, FPS)
    auto_first = p.first
    w = apply_manual(p, s, FPS, TrimParams(), first=0, last=p.n_before - 1)        # 자르지 않기
    assert p.n_after == p.n_before and w == [] and p.manual["auto"]["first"] == auto_first
    w = apply_manual(p, s, FPS, TrimParams(), first=auto_first + 20, last=p.n_before - 1)   # 동작까지 잘라 냄
    assert w and "움직이는" in w[0] and p.contiguous


def test_analyze_and_ranges_only_for_cut_episodes():
    from trim_core import analyze, trim_ranges
    eps = {0: ep(), 1: ep(lead=0.2, tail=0.2), 2: ep(lead=0.0, move=6.0, tail=0.0)}
    summary, plans = analyze(eps, FPS, TrimParams())
    assert summary["episodes"] == 3
    assert summary["frames_after"] == sum(p.n_after for p in plans.values())
    r = trim_ranges(plans)
    assert "0" in r and r["0"] == [plans[0].first, plans[0].last]
    assert all(plans[int(k)].n_after < plans[int(k)].n_before for k in r)          # 안 잘리는 에피소드는 넘기지 않는다
    assert all(0 <= a <= b < plans[int(k)].n_before for k, (a, b) in r.items())


def test_analyze_applies_manual_range():
    from trim_core import analyze, trim_ranges
    s, a = ep()
    _, plans = analyze({0: (s, a)}, FPS, TrimParams(), manual={"0": [5, len(s) - 3]})
    assert trim_ranges(plans)["0"] == [5, len(s) - 3]
