"""analysis.analyze 규칙 시험 — 만든 궤적으로 판정이 맞게 나오는지 본다.

    python -m pytest -q tests
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis import CHECK, GOOD, NOTE, REDO, Limits, admit, analyze, review  # noqa: E402

HZ = 30


def episode(lead=0.3, move=6.0, tail=0.5, grip=True, pauses=0, jitter=0.0, seed=0):
    """시작 정지 → 관절1이 왕복 이동(가운데서 그리퍼 닫고 끝 전에 연다) → 끝 정지."""
    rng = np.random.default_rng(seed)
    segs = [np.zeros(int(lead * HZ))]
    seg_len = move / (pauses + 1)
    for i in range(pauses + 1):
        n = int(seg_len * HZ)
        segs.append(np.sin(np.linspace(0, np.pi, n)) * 40 + i)   # 최대 속도 ≈ 40*π/seg_len 눈금/초
        if i < pauses:
            segs.append(np.full(int(1.5 * HZ), float(i + 1)))     # 1.5초 중간 멈춤
    segs.append(np.full(int(tail * HZ), float(pauses + 1) if pauses else 0.0))
    j1 = np.concatenate(segs)
    n = len(j1)
    t = np.arange(n) / HZ
    q = np.zeros((n, 7))
    q[:, 0] = j1 + (rng.normal(0, jitter, n) if jitter else 0)
    q[:, 1:6] = 0.01 * rng.normal(size=(n, 5))                   # 센서 잡음
    q[:, 6] = 90.0
    if grip:                                                    # 동작 구간 안에서 닫았다 연다
        a = int((lead + move * 0.3) * HZ); b = int((lead + move * 0.7) * HZ)
        q[a:b, 6] = 40.0
    return t, {"left": q}


def codes(res):
    return {f.code for f in res.findings}


def test_clean_episode_is_good():
    t, arms = episode()
    r = analyze(t, arms)
    assert r.verdict == GOOD, r.findings
    assert 0.2 <= r.metrics["lead_idle_s"] <= 0.6


def test_long_lead_idle_is_trim_only():
    # 정지는 잘라 내면 되므로 아무리 길어도 재녹화를 요구하지 않는다 (원칙: 재녹화는 편집으로 못 고치는 것에만)
    t, arms = episode(lead=1.2)
    assert "lead_idle" not in codes(analyze(t, arms))
    for lead in (2.0, 4.0, 8.0):
        t, arms = episode(lead=lead)
        r = analyze(t, arms)
        assert r.verdict == NOTE and "lead_idle" in codes(r), (lead, r.verdict)


def test_long_still_pause_is_not_wandering():
    # 중간에 오래 서 있던 에피소드는 동작 구간이 길어도 실동작 시간은 같다 → 길이로 재녹화를 요구하지 않는다
    refs = [analyze(*episode(seed=i)).metrics for i in range(4)]
    t, arms = episode(move=6.0, pauses=2, seed=7)            # 1.5초 멈춤 2번이 끼어 동작 구간이 길어짐
    r = analyze(t, arms, ref=refs)
    assert not ({"too_long", "long"} & codes(r)), r.metrics


def test_no_motion_is_redo():
    n = 300
    t = np.arange(n) / HZ
    q = np.zeros((n, 7)); q[:, 6] = 90
    r = analyze(t, {"left": q})
    assert r.verdict == REDO and "no_motion" in codes(r)


def test_no_grip_is_redo_only_when_expected():
    t, arms = episode(grip=False)
    assert "no_grip" in codes(analyze(t, arms))
    assert analyze(t, arms, limits=Limits(expect_grip=False)).verdict in (GOOD, NOTE)


def test_mid_pauses_counted_relative_to_usual():
    refs = [analyze(*episode(seed=i)).metrics for i in range(3)]          # 보통 0번
    t, arms = episode(pauses=2, move=9.0)
    assert "pauses" not in codes(analyze(t, arms))                       # 기준 없으면 판정 안 함
    r = analyze(t, arms, ref=refs)
    assert r.metrics["pauses"] == 2 and "pauses" in codes(r)
    many = [dict(m, pauses=3) for m in refs]                               # 보통 3번인 작업이면 2번은 정상
    assert "pauses" not in codes(analyze(t, arms, ref=many))


def test_resting_second_arm_does_not_hide_motion():
    t, arms = episode()
    rest = np.zeros_like(arms["left"]); rest[:, 6] = 90
    r = analyze(t, {"left": arms["left"], "right": rest})
    assert r.verdict == GOOD
    assert r.metrics["moved_arms"] == ["left"]


def test_length_compared_after_min_ref():
    refs = [analyze(*episode(seed=i)).metrics for i in range(3)]
    t, arms = episode(move=6.0 * 2.0)
    r = analyze(t, arms, ref=refs)
    assert "long" in codes(r) or "too_long" in codes(r)
    # 기준이 모자라면 비교하지 않는다
    r2 = analyze(t, arms, ref=refs[:2])
    assert not ({"long", "too_long"} & codes(r2))


def test_jitter_compared_to_ref():
    refs = [analyze(*episode(seed=i)).metrics for i in range(3)]
    t, arms = episode(jitter=1.5, seed=9)
    r = analyze(t, arms, ref=refs)
    assert "jitter" in codes(r), r.metrics


def test_gap_in_samples_flagged():
    t, arms = episode()
    t = t.copy(); t[100:] += 1.0
    assert "gap" in codes(analyze(t, arms))


def test_start_pose_compared_to_ref():
    refs = [analyze(*episode(seed=i)).metrics for i in range(3)]
    t, arms = episode(seed=5)
    assert "start_pose" not in codes(analyze(t, arms, ref=refs))
    arms = {"left": arms["left"].copy()}
    arms["left"][:, 1] += 40.0                                   # 관절2 를 40 눈금 다른 자리에서 시작
    r = analyze(t, arms, ref=refs)
    assert "start_pose" in codes(r) and r.metrics["start_pose_dev"] >= 39


def test_only_good_or_note_enter_the_baseline():
    assert admit(analyze(*episode()))
    assert not admit(analyze(*episode(grip=False)))       # 재녹화 필요는 기준에 안 넣는다


def test_baseline_uses_recent_window():
    old = [dict(analyze(*episode(move=12.0, seed=i)).metrics) for i in range(10)]   # 서툴던 때: 12초
    new = [dict(analyze(*episode(move=6.0, seed=20 + i)).metrics) for i in range(5)]  # 손에 익은 뒤: 6초
    t, arms = episode(move=6.0, seed=99)
    r = analyze(t, arms, ref=old + new, limits=Limits(ref_window=5))
    assert not ({"short", "long"} & codes(r))               # 최근 5개만 보면 6초가 정상


def test_review_finds_early_outlier_missed_during_recording():
    # 처음 3개가 모두 길게(서툴게) 찍혀 그때는 서로 기준이 돼 못 잡은 경우 → 끝난 뒤 전체 기준으로 다시 보면 걸린다
    mets = []
    for i in range(3):
        m = dict(analyze(*episode(move=15.0, seed=i)).metrics); m["admitted"] = True; m["relative_codes"] = []; mets.append(m)
    for i in range(12):
        m = dict(analyze(*episode(move=6.0, seed=10 + i)).metrics); m["admitted"] = True; m["relative_codes"] = []; mets.append(m)
    found = review(mets)
    assert set(found) == {0, 1, 2}
    assert all(f.code in ("long", "too_long") for fs in found.values() for f in fs)
