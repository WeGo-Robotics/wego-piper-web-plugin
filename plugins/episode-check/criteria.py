"""점검 기준 한 장 — 화면의 "기준 보기"와 문서가 이 표 하나를 본다.

각 항목: 무엇을 재는가, 기준값(지금 설정), 판정, 왜 문제인가(초보자용 한 줄), 기준값이 어디서 왔나.
기준값의 근거 종류:
  실측 — 사내 데이터셋 11개(733 에피소드) 분포로 정했다. 그 뒤 30개(1,827 에피소드)로 다시 확인했다(DESIGN.md 「검증」)
  논문 — 항목을 보는 이유의 근거. 숫자는 실측으로 정했다
  고정 — 명백한 실패라 기준값이 필요 없다
"""

from __future__ import annotations

from analysis import Limits


def table(lim: Limits) -> list[dict]:
    return [
        {"code": "no_motion", "item": "팔이 안 움직임",
         "measures": "관절·그리퍼 중 가장 빠른 것의 속도가 기준을 0.2초 이상 넘는 구간이 하나도 없다",
         "threshold": f"속도 {lim.move_speed:g} 눈금/초", "level": "재녹화 필요",
         "why": "아무 동작도 없는 시연은 정책에게 '가만히 있기'만 가르친다",
         "basis": "고정", "source": "사내 사과 분류 데이터 300개 중 일부러 찍은 '목표 없음' 15개(16~23초 원위치)를 모두 찾음"},
        {"code": "lead_idle", "item": "시작 전 정지",
         "measures": "녹화 시작부터 처음 움직일 때까지 걸린 시간",
         "threshold": f"{lim.lead_note_s:g}초 넘으면", "level": "트리밍 대상 (재녹화 안 함)",
         "why": "시작 장면에서 오래 서 있으면 정책이 출발하지 않고 그 자리에 머무는 것을 배운다 — 잘라 내면 되므로 다시 찍지 않는다",
         "basis": "실측 + 논문",
         "source": "정상 데이터셋 90번째 백분위 1.1~1.5초, 사람은 2초 정지를 문제로 보지 않음(사람 판정 대조) / 사내 실험: 정지 압축 뒤 출발 지연 20초 이상→2.5초, Cowling 2026"},
        {"code": "tail_idle", "item": "끝난 뒤 정지",
         "measures": "마지막 움직임부터 녹화 끝까지 시간 (녹화의 마지막 에피소드는 저장 시간이 섞여 보지 않는다)",
         "threshold": f"{lim.tail_check_s:g}초 넘으면", "level": "트리밍 대상 (재녹화 안 함)",
         "why": "끝나고 오래 서 있는 장면은 학습에 쓸모가 없고, 끝 동작을 흐리게 만든다",
         "basis": "실측 + 논문", "source": "정상 데이터셋 90번째 백분위 1.2~2.0초 / DemInf 2025 권고"},
        {"code": "pauses", "item": "중간 멈춤",
         "measures": f"동작 도중 {lim.pause_s:g}초 이상 멈춘 횟수를 앞 에피소드들의 보통 횟수와 비교",
         "threshold": f"보통보다 {lim.pause_extra_n}번 이상 많으면 (앞 에피소드 {lim.min_ref}개부터)",
         "level": "트리밍 대상 (재녹화 안 함)",
         "why": "머뭇거림이 섞이면 정책이 그 자리에서 멈추는 버릇을 배운다",
         "basis": "실측 + 논문", "source": "작업마다 보통 횟수가 다름(사과 3, 바코드 1) / Revisiting Open-Loop Execution 2026"},
        {"code": "no_grip", "item": "그리퍼 안 닫힘",
         "measures": "동작 중 그리퍼가 열린 값에서 기준만큼 닫히는 순간이 있었는가 (어느 팔이든)",
         "threshold": f"{lim.grip_delta:g} 눈금 (0~100)", "level": "재녹화 필요",
         "why": "집는 작업인데 집지 않은 시연은 실패 시연이다",
         "basis": "실측", "source": "큰 물체는 85→70~74로만 닫힘, 닫힌 채 시작해 열고 집는 작업자도 있음(사내 데이터)"},
        {"code": "start_pose", "item": "시작 자세가 평소와 다름",
         "measures": "녹화 첫 순간의 관절값을 앞 에피소드들의 시작 자세(중앙값)와 비교한 가장 큰 차이",
         "threshold": f"{lim.start_pose_check:g} 눈금 넘으면 확인 (앞 에피소드 {lim.min_ref}개부터)", "level": "검토 필요",
         "why": "정책은 시작 자세가 바뀌면 크게 흔들린다 — 시작 자세는 매번 같게 맞추는 것이 기본이다",
         "basis": "실측 + 논문",
         "source": "정상 데이터셋 최대 17 눈금, 공중에서 시작한 에피소드 96~139, 실기에서 손목 22 눈금 처진 자세로 출발해 실패한 사례(사내) / LIBERO-Plus 2025"},
        {"code": "long", "item": "동작 시간 길이",
         "measures": "실제로 움직인 시간(동작 구간에서 멈춘 시간을 뺀 것)을 비슷한 길이의 앞 에피소드와 비교 — 오래 서 있던 것(트리밍으로 고침)과 헤맨 것(못 고침)을 가른다",
         "threshold": f"{lim.length_check_ratio:g}배 이상이거나 1/{lim.length_check_ratio:g}배 이하면 확인, "
                      f"{lim.length_redo_ratio:g}배 이상이면 다시 찍기 (앞 에피소드 {lim.min_ref}개부터)",
         "level": "검토 필요 / 재녹화 필요",
         "why": "유난히 길면 헤맨 시연, 유난히 짧으면 끝까지 안 한 시연일 가능성이 크다",
         "basis": "논문", "source": "Mandlekar 2021, REAL-I 2026 1위 팀"},
        {"code": "jitter", "item": "떨림",
         "measures": "움직이는 동안 관절 가속도 크기 평균을 앞 에피소드들과 비교",
         "threshold": f"{lim.jitter_check_ratio:g}배 이상이면 확인 (앞 에피소드 {lim.min_ref}개부터)",
         "level": "검토 필요",
         "why": "떨리는 시연은 정책 동작도 떨리게 만든다",
         "basis": "논문 (실데이터에서 걸린 적 없음)", "source": "RINSE 2026, Mandlekar 2021 / 733개 중 최대 1.32배"},
        {"code": "gap", "item": "팔 값 끊김",
         "measures": "팔 상태를 못 받은 가장 긴 시간",
         "threshold": f"{lim.gap_check_s:g}초 넘으면 확인", "level": "검토 필요",
         "why": "팔 값이 끊기면 녹화 자체가 망가졌을 수 있고, 위 판정도 믿기 어렵다",
         "basis": "판단", "source": "—"},
    ]


NOTE_BASELINE = ("시작 자세·중간 멈춤·길이·떨림은 앞 에피소드와 비교한다. 기준에는 사용 가능·트리밍 대상이었던 최근 20개만 넣는다 — "
                 "이상한 에피소드가 기준을 끌고 가지 않게, 손에 익어 가는 것을 따라가게. 녹화가 끝나면 이번 녹화 전체를 기준으로 "
                 "다시 보고, 녹화 중에 못 잡은 것(처음이 서툴렀던 경우 등)을 요약에 보여 준다.")

WHY = {row["code"]: row["why"] for row in table(Limits())}
WHY.update({"too_long": WHY["long"], "short": WHY["long"],
            "partial": "점검을 녹화 도중에 켜면 그 에피소드는 앞부분을 못 봐서 판정을 믿을 수 없다",
            "too_short": "팔 기록이 거의 없어 점검할 수 없었다"})
