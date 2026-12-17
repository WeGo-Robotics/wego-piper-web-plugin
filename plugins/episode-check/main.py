#!/usr/bin/env python3
"""episode-check (녹화 점검) — 녹화가 끝날 때마다 그 에피소드를 점검해 바로 알려 준다.

## 하는 일

1. 녹화 상태(`GET /api/recording/status`)를 0.2초마다 본다. 상태 변화 → 에피소드 사건은 `tracker.py`.
2. 녹화 중에는 팔 상태를 공유 메모리에서 **읽기만** 한다. 팔을 움직이지 않고 장치를 열지 않는다.
   - 팔 슬롯을 골랐으면 그 팔만, 안 골랐으면 지금 살아 있는 팔 상태 세그먼트를 전부 읽는다(자동).
     리더 팔이 같이 잡혀도 판정은 "가장 빠른 팔"·"어느 팔이든 집었나" 로 하므로 결과가 같다.
3. 에피소드가 끝나면 `analysis.analyze()` 로 점검해 판정 카드(사용 가능 / 트리밍 대상 / 검토 필요 / 재녹화 필요 + 이유 +
   왜 문제인지)를 상태 KV 에 올린다. 화면(ui/index.html)이 그리고, 바탕화면 알림도 그 화면이 띄운다.
4. 사람이 [다시 찍기] 를 누르면 `POST /api/recording/rerecord` 를 부른다. LeRobot 은 리셋 시간이 끝난
   **뒤에** 에피소드를 저장하므로, 리셋 시간 안에 누르면 그 에피소드는 저장되지 않고 다시 찍는다
   (lerobot_record.py: reset 루프 → rerecord_episode 면 clear_episode_buffer → 아니면 save_episode).
5. 녹화가 끝난 뒤 사람이 [지운 사본 만들기] 를 누르면, 지울 목록에 넣은 에피소드를 뺀 **사본**(`<이름>_clean`)을
   Studio 의 데이터셋 편집으로 만든다. 에피소드 표는 `GET /api/datasets/{id}`(`datasets.read`)로 읽어 이번 녹화와
   길이가 맞는지 먼저 확인하고, 사본은 `POST /api/datasets/{id}/edit` 의 `delete_episodes` + `new_repo_id`
   (`datasets.write`)로 만든다. 녹화·다른 편집과 겹치면 Studio 가 막는다(409).

## 하지 않는 일

- 원본 데이터셋을 바꾸지 않는다. 판정은 권장일 뿐이고, 지울지는 사람이 정한다.
- 데이터셋 폴더를 직접 열지 않는다. 데이터셋은 Studio API 로만 읽고 만든다.

## 기록

점검 결과는 `<runtime>/episodes.jsonl` 에 한 줄씩 남는다. 다시 찍은 에피소드는 `rerecorded: true` 로
표시되고 길이·떨림·멈춤 비교 기준에서 빠진다.
"""

from __future__ import annotations

import json
import threading
import sys
import time
import traceback
from pathlib import Path
from urllib.parse import quote

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis import GOOD, Limits, admit, analyze, review  # noqa: E402
from criteria import NOTE_BASELINE, WHY, table  # noqa: E402
from tracker import Tracker  # noqa: E402
from piper_plugin import Plugin, PluginStop  # noqa: E402

STATUS_EVERY_S = 0.2
HISTORY_N = 12
RELATIVE = {"start_pose", "pauses", "too_long", "long", "short", "jitter"}   # 앞 에피소드와 비교하는 항목
REF_KEEP_S = 6 * 3600      # 비교 기준을 이어 쓰는 시간 — 같은 날 같은 작업을 이어 녹화하는 경우
REF_MAX = 50               # 비교 기준으로 쓰는 최근 에피소드 수

# 세션 요약에서 가장 잦은 문제에 붙이는 한 줄 조언
ADVICE = {"lead_idle": "녹화가 시작되면 바로 움직이세요 — 출발 전 대기가 가장 자주 걸렸습니다",
          "tail_idle": "작업이 끝나면 바로 다음(→)으로 넘기세요",
          "pauses": "같은 방식으로 머뭇거리지 않고 움직이세요",
          "start_pose": "매번 같은 원위치에서 시작하세요",
          "no_grip": "물체를 집고 끝내세요",
          "no_motion": "녹화가 시작되면 조종을 시작하세요",
          "long": "헤맨 시연이 섞였는지 확인하세요", "too_long": "헤맨 시연이 섞였는지 확인하세요",
          "short": "끝까지 마친 시연인지 확인하세요", "jitter": "천천히 일정하게 움직이세요"}


def live_arm_ifaces() -> list[str]:
    """살아 있는 팔 상태 세그먼트의 인터페이스 이름 (`piper.arm.<iface>.state`)."""
    try:
        from piper_shm.arm import list_segments
        return sorted(n[: -len(".state")] for n in list_segments() if n.endswith(".state"))
    except Exception:
        return []


CLEAN_TOL_S = 1.5      # 점검이 잰 길이와 데이터셋 길이의 허용 차 (점검은 녹화 상태를 0.2초마다 본다)
CLEAN_WAIT_S = 1800    # 사본 만들기를 기다리는 최대 시간
CLEAN_POLL_S = 2.0


def ds_path(repo_id: str) -> str:
    return f"/api/datasets/{quote(repo_id, safe='/')}"


def ep_no(ep) -> str:
    """화면용 번호 — 데이터셋은 0부터, 사람은 1부터 센다."""
    return str(ep + 1) if isinstance(ep, int) else str(ep)


class Main(Plugin):
    def setup(self):
        self.limits = Limits.from_config(self.config)
        self.fixed_arms = {k: v for k, v in self.arms.items() if k in ("left", "right") and v}
        self.sample_dt = 1.0 / float(self.config.get("sample_hz", 30))
        self.log_path = Path(self.env.runtime_dir) / "episodes.jsonl"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

        self.tracker = Tracker()
        self.total = None
        self.episode = None
        self.recording = False
        self.ifaces: list[str] = []
        self.buf: dict[str, list] = {}
        self.buf_t: list[float] = []
        self.last_seq: int | None = None
        self.partial = False
        self.ref_path = Path(self.env.runtime_dir) / "ref.json"
        self.ref: list[dict] = self.load_ref()
        self.history: list[dict] = []
        self.session: list[dict] = []      # 이번 녹화의 판정 (요약용)
        self.summary: dict | None = None
        self.card: dict | None = None
        self.next_status = 0.0
        self.worker: threading.Thread | None = None
        self.session_path = Path(self.env.runtime_dir) / "session.json"
        self.load_session()
        self.state(criteria=table(self.limits), criteria_note=NOTE_BASELINE)
        self.publish()
        how = ", ".join(f"{k}={v}" for k, v in self.fixed_arms.items()) or "자동(살아 있는 팔 전부)"
        self.log.info("녹화 점검 시작 — 팔: %s", how)

    # ── 비교 기준 저장 ──
    # 플러그인을 다시 켜도 같은 녹화를 이어 가면 기준이 이어지게 한다. 녹화 상태 응답에 데이터셋 이름이 없어서
    # "같은 데이터셋"은 알 수 없다 — 그래서 시간(REF_KEEP_S 안)으로만 이어 쓰고, 화면에 이어 쓴다고 밝히며
    # [기준 초기화] 버튼을 둔다.

    def load_ref(self) -> list[dict]:
        try:
            d = json.loads(self.ref_path.read_text())
            if time.time() - float(d.get("saved", 0)) < REF_KEEP_S and d.get("ref"):
                self.log.info("이전 비교 기준을 이어 씁니다 (%d개)", len(d["ref"]))
                self.state(ref_restored=len(d["ref"]))
                return list(d["ref"])[-REF_MAX:]
        except (OSError, ValueError):
            pass
        return []

    def save_ref(self):
        try:
            self.ref_path.write_text(json.dumps({"saved": time.time(), "ref": self.ref[-REF_MAX:]}))
        except OSError as e:
            self.log.warning("기준 저장 실패: %s", e)

    # ── 이번 녹화 저장 ──
    # "나중에 지울 목록"·요약이 플러그인을 껐다 켜도 남게 한다. 비교 기준과 같이 REF_KEEP_S 안이면 이어 쓴다.

    def load_session(self):
        try:
            d = json.loads(self.session_path.read_text())
        except (OSError, ValueError):
            return
        if time.time() - float(d.get("saved", 0)) > REF_KEEP_S or not d.get("session"):
            return
        self.session, self.summary = d["session"], d.get("summary")
        self.history, self.card = d.get("history") or [], d.get("card")
        if self.card:
            self.card["can_rerecord"] = False        # 다시 켠 뒤에는 리셋 시간을 알 수 없다
        self.state(summary=self.summary, marked=self.marked_list())
        self.log.info("이번 녹화 기록을 이어 씁니다 (에피소드 %d개, 지울 목록 %d개)", len(self.session), len(self.marked_list()))

    def save_session(self):
        try:
            self.session_path.write_text(json.dumps({"saved": time.time(), "session": self.session, "summary": self.summary,
                                                     "history": self.history, "card": self.card}, ensure_ascii=False, default=float))
        except (OSError, TypeError, ValueError) as e:
            self.log.warning("녹화 기록 저장 실패: %s", e)

    # ── 반복 ──

    def loop(self):
        now = time.monotonic()
        if now >= self.next_status:
            self.next_status = now + STATUS_EVERY_S
            self.poll_status()
        if self.recording:
            self.sample()
        self.sleep(self.sample_dt)

    def poll_status(self):
        r = self.api.get("/api/recording/status")
        if not r.ok:
            self.state(phase="상태를 못 읽음", detail=str(r.detail)[:120])
            return
        d = r.json() or {}
        self.total = d.get("total_episodes")
        for ev in self.tracker.update(d):
            self.handle(ev)
        if self.card and self.card.get("can_rerecord") != self.rerecord_open():
            self.card["can_rerecord"] = self.rerecord_open()
            self.publish()
        self.state(rec_phase=self.tracker.phase, rec_episode=d.get("current_episode"), rec_total=self.total,
                   ref_n=len(self.ref), ref_need=self.limits.min_ref)

    def rerecord_open(self) -> bool:
        c = self.card
        return bool(c and self.tracker.can_rerecord and c.get("episode") == self.tracker.finished
                    and not c.get("last") and not c.get("rerecord_requested"))

    def handle(self, ev: tuple):
        kind = ev[0]
        if kind == "start":
            if self.summary is not None:      # 요약을 낸 뒤 다시 녹화가 시작됐다 = 새 녹화
                self.session, self.summary = [], None
                self.state(summary=None, marked=[], clean=None)
                self.save_session()
            self.start_episode(ev[1], ev[2])
        elif kind == "finish":
            self.finish_episode(ev[1], ev[2])
        elif kind == "abort":
            self.recording = False
            self.buf, self.buf_t = {}, []
            self.log.info("녹화가 중단됐습니다 — 에피소드 %s 는 저장되지 않아 점검하지 않습니다", ep_no(ev[1]))
            self.state(phase="녹화 중단", detail="녹화가 오류로 중단됐습니다 — 이 에피소드는 점검하지 않았습니다")
        elif kind == "rerecord":
            self.mark_rerecorded(ev[1])
        elif kind == "saved" and self.card and self.card.get("episode") == ev[1] and not self.card.get("rerecorded"):
            self.card["saved"] = True
            self.publish()

    # ── 에피소드 ──

    def start_episode(self, ep, partial: bool):
        self.ifaces = list(self.fixed_arms.values()) or live_arm_ifaces()
        self.buf = {i: [] for i in self.ifaces}
        self.buf_t = []
        self.last_seq = None
        self.partial = partial
        self.episode = ep
        self.recording = True
        if not self.ifaces:
            self.state(phase="팔 없음", detail="읽을 팔이 없습니다 — 로봇 페이지에서 팔을 연결하세요")
        else:
            self.state(phase="녹화 중", detail=f"에피소드 {ep_no(ep)} 녹화 중 (팔: {', '.join(self.ifaces)})")

    def sample(self):
        rows, ts = {}, None
        for i, iface in enumerate(self.ifaces):
            st = self.arm(iface).read()
            if st is None or not st.fresh(1.0):
                return
            if i == 0:
                if st.seq == self.last_seq:
                    return      # 첫 팔의 새 값이 없으면 이번 표본은 건너뛴다(같은 값을 두 번 쌓지 않는다)
                self.last_seq = st.seq
                ts = st.can_wall_ns / 1e9
            j = st.joints
            rows[iface] = [j.get(f"joint{n}", 0.0) for n in range(1, 7)] + [st.gripper]
        for iface, row in rows.items():
            self.buf[iface].append(row)
        self.buf_t.append(ts)

    def finish_episode(self, ep, last: bool):
        self.recording = False
        t = self.buf_t
        arms = {k: np.asarray(v) for k, v in self.buf.items() if len(v) == len(t) and len(v)}
        res = analyze(t, arms, self.ref, self.limits)
        d = res.to_dict()
        if self.partial:
            d["findings"].insert(0, {"level": "검토 필요", "code": "partial",
                                     "text": "점검을 녹화 도중에 켜서 이 에피소드는 앞부분이 빠졌습니다 — 판정을 믿지 마세요"})
            d["verdict"] = "검토 필요" if d["verdict"] == GOOD else d["verdict"]
        for f in d["findings"]:
            f["why"] = WHY.get(f["code"], "")
        card = {"episode": ep, "total": self.total, "at": time.strftime("%H:%M:%S"), "ts": time.time(),
                **d, "last": last, "saved": last, "rerecorded": False, "in_ref": False, "marked": False,
                "ref_n": len(self.ref), "ref_need": self.limits.min_ref}
        self.card = card
        card["can_rerecord"] = self.rerecord_open()
        # 비교 기준에는 사용 가능·트리밍 대상만 넣는다(analysis.admit) — tools/check_dataset.py 와 같은 규칙
        res.metrics["admitted"] = (not self.partial) and admit(res)
        res.metrics["relative_codes"] = [f.code for f in res.findings if f.code in RELATIVE]
        if res.metrics["admitted"]:
            self.ref.append(res.metrics)
            del self.ref[:-REF_MAX]
            card["in_ref"] = True
            self.save_ref()
        self.history.insert(0, {k: card[k] for k in ("episode", "verdict", "at", "ts")} | {
            "duration_s": res.metrics.get("duration_s"), "active_s": res.metrics.get("active_s"),
            "reason": next((f["text"] for f in d["findings"] if f["level"] != GOOD), "")})
        del self.history[HISTORY_N:]
        self.write_log(card)
        self.session.append({"episode": ep, "verdict": d["verdict"], "marked": False, "duration_s": res.metrics.get("duration_s"), "lead": res.metrics.get("lead_idle_s"), "metrics": res.metrics,
                             "codes": [f["code"] for f in d["findings"] if f["level"] != GOOD]})
        if last:
            self.make_summary()
        self.state(phase="점검 끝", detail=f"에피소드 {ep_no(ep)}: {d['verdict']}")
        self.publish()
        self.log.info("에피소드 %s → %s %s", ep_no(ep), d["verdict"], " / ".join(f["text"] for f in d["findings"]))

    def mark_rerecorded(self, ep):
        c = self.card
        if not c or c.get("episode") != ep:
            return
        c["rerecorded"] = True
        c["can_rerecord"] = False
        if c.get("in_ref") and self.ref:
            self.ref.pop()          # 방금 넣은 것이 이 에피소드다
            c["in_ref"] = False
        if self.history and self.history[0].get("episode") == ep:
            self.history[0]["verdict"] = "다시 찍음"
        if self.session and self.session[-1]["episode"] == ep:
            self.session[-1]["rerecorded"] = True
        if c.get("in_ref") is False and self.ref_path.exists():
            self.save_ref()
        self.write_log({"episode": ep, "rerecorded": True, "at": time.strftime("%H:%M:%S"), "ts": time.time()})
        self.publish()

    # ── 버튼 ──

    def make_summary(self):
        """녹화가 끝나면 — 이번 녹화의 판정 분포와 가장 잦은 문제, 그에 맞는 조언 한 줄."""
        kept = [x for x in self.session if not x.get("rerecorded")]
        from collections import Counter
        verdicts = Counter(x["verdict"] for x in kept)
        codes = Counter(c for x in kept for c in x["codes"] if c != "partial")
        top = codes.most_common(1)[0] if codes else None
        leads = [x["lead"] for x in kept if x.get("lead") is not None]
        lead_avg = round(sum(leads) / len(leads), 1) if leads else None
        habit = (f"출발 전 평균 {lead_avg}초 기다렸습니다 — 녹화가 시작되면 바로 움직이면 정책 출발이 빨라집니다"
                 if lead_avg is not None and lead_avg > self.limits.lead_note_s else "")
        self.summary = {"n": len(kept), "rerecorded": sum(1 for x in self.session if x.get("rerecorded")),
                        "lead_avg": lead_avg, "habit": habit,
                        "verdicts": dict(verdicts), "top": top[0] if top else None, "top_n": top[1] if top else 0,
                        "advice": ADVICE.get(top[0], "") if top else "문제 없이 끝났습니다", "ts": time.time()}
        # 다시 보기 — 이번 녹화 전체를 기준으로 상대 항목을 다시 판정해, 녹화 중에는 못 잡은 것(처음 몇 개가 서툴렀던 경우 등)
        rv = review([x["metrics"] for x in kept], self.limits)
        self.summary["review"] = [{"episode": kept[i]["episode"], "text": new[0].text, "code": new[0].code}
                                  for i, new in sorted(rv.items())][:10]
        self.summary["datasets"] = self.recent_datasets()
        self.state(summary=self.summary, marked=self.marked_list())
        self.log.info("녹화 요약: %s", self.summary)

    def on_command(self, name: str, args: dict) -> None:
        if name == "reset_ref":
            self.ref = []
            self.save_ref()
            self.state(ref_restored=0, detail="비교 기준을 비웠습니다 — 다음 에피소드부터 새로 쌓습니다")
            self.log.info("비교 기준 초기화")
            return
        if name == "mark":
            self.toggle_mark(args.get("episode"))
            return
        if name == "clean":
            self.start_clean(str(args.get("dataset") or ""))
            return
        if name != "rerecord":
            self.log.info("모르는 명령: %s", name)
            return
        if not self.rerecord_open():
            msg = "지금은 다시 찍을 수 없습니다 — 그 에피소드의 리셋 시간 안에만 됩니다"
            self.log.warning(msg)
            self.state(detail=msg)
            return
        r = self.api.post("/api/recording/rerecord")
        if r.ok:
            self.card["rerecord_requested"] = True
            self.card["can_rerecord"] = False
            self.state(detail=f"에피소드 {ep_no(self.card['episode'])} 다시 찍기 요청")
            self.publish()
            self.log.info("에피소드 %s 다시 찍기 요청", ep_no(self.card["episode"]))
        else:
            self.state(detail=f"다시 찍기 실패: {r.detail}")
            self.log.warning("다시 찍기 실패: %s %s", r.status, r.detail)

    # ── 나중에 지우기 ──
    # 다시 찍기는 리셋 시간 안에만 된다(LeRobot 이 리셋이 끝나면 저장한다). 놓친 에피소드는 표시해 두었다가 녹화가
    # 끝난 뒤 한 번에 뺀 사본을 만든다 — 리셋 동안 서두르지 않게. 원본은 건드리지 않는다.

    def marked_list(self) -> list[dict]:
        return [{"episode": x["episode"], "verdict": x["verdict"]} for x in self.session if x.get("marked") and not x.get("rerecorded")]

    def toggle_mark(self, ep):
        if ep is None and self.card:
            ep = self.card["episode"]
        row = next((x for x in reversed(self.session) if x["episode"] == ep and not x.get("rerecorded")), None)
        if row is None:
            self.state(detail="이번 녹화의 저장된 에피소드만 표시할 수 있습니다")
            return
        row["marked"] = not row.get("marked")
        if self.card and self.card.get("episode") == ep and not self.card.get("rerecorded"):
            self.card["marked"] = row["marked"]
        for h in self.history:
            if h.get("episode") == ep and h.get("verdict") != "다시 찍음":
                h["marked"] = row["marked"]
                break
        self.write_log({"episode": ep, "marked": row["marked"], "at": time.strftime("%H:%M:%S"), "ts": time.time()})
        self.log.info("에피소드 %s 나중에 지우기 %s", ep_no(ep), "표시" if row["marked"] else "해제")
        self.state(marked=self.marked_list(),
                   detail=f"에피소드 {ep_no(ep)}: " + ("지울 목록에 넣었습니다" if row["marked"] else "지울 목록에서 뺐습니다"))
        self.publish()

    def recent_datasets(self, n: int = 8) -> list[str]:
        """최근에 바뀐 데이터셋 — 녹화 상태에 데이터셋 이름이 없어 화면에서 고르게 한다(맨 앞이 방금 녹화한 것일 가능성이 크다).
        `GET /api/datasets` 는 바뀐 시각이 최근인 것부터 준다."""
        try:
            r = self.api.get("/api/datasets", timeout_s=30)
        except Exception as e:  # noqa: BLE001 — 목록이 없어도 점검은 계속한다
            self.log.warning("데이터셋 목록 실패: %s", e)
            return []
        rows = r.json() if r.ok else None
        if isinstance(rows, dict):
            rows = rows.get("datasets")
        if not isinstance(rows, list):
            self.log.warning("데이터셋 목록 실패: %s %s", r.status, r.detail)
            return []
        return [str(d["id"]) for d in rows if isinstance(d, dict) and d.get("id")][:n]

    def dataset(self, repo_id: str) -> dict | None:
        """데이터셋 정보. 없으면 None, 읽지 못하면 RuntimeError."""
        r = self.api.get(ds_path(repo_id), timeout_s=30)
        if r.status == 404:
            return None
        if not r.ok or not isinstance(r.json(), dict):
            raise RuntimeError(f"{repo_id} 를 읽지 못했습니다 ({r.status} {r.detail})")
        return r.json()

    def free_name(self, base: str) -> str:
        name, i = base, 2
        while self.dataset(name) is not None:
            name, i = f"{base}_{i}", i + 1
        return name

    def start_clean(self, dataset: str):
        if self.worker and self.worker.is_alive():
            return
        if self.summary is None:
            self.state(clean={"ok": False, "text": "녹화가 끝난 뒤에 만들 수 있습니다"})
            return
        if not dataset:
            self.state(clean={"ok": False, "text": "데이터셋을 고르세요"})
            return
        self.worker = threading.Thread(target=self.run_clean, args=(dataset,), name="clean", daemon=True)
        self.worker.start()

    def run_clean(self, dataset: str):
        """이번 녹화에서 저장된 에피소드 = 그 데이터셋의 마지막 N개(다시 찍은 것은 저장되지 않는다).
        순서대로 짝짓고 길이가 맞는지 확인한 뒤에만 사본을 만든다 — 맞지 않으면 아무것도 하지 않는다.
        만드는 것은 Studio 의 편집 유닛이다. 플러그인은 부르고 기다린 뒤 결과를 확인만 한다."""
        try:
            kept = [x for x in self.session if not x.get("rerecorded")]
            marked = [i for i, x in enumerate(kept) if x.get("marked")]
            if not marked:
                self.state(clean={"ok": False, "text": "지울 목록이 비어 있습니다"})
                return
            info = self.dataset(dataset)
            if info is None:
                self.state(clean={"ok": False, "text": f"{dataset} 를 찾지 못했습니다"})
                return
            fps = float(info.get("fps") or 0)
            eps = sorted((e for e in info.get("episodes") or [] if isinstance(e, dict) and "episode_index" in e),
                         key=lambda e: int(e["episode_index"]))
            if fps <= 0 or len(eps) < len(kept):
                self.state(clean={"ok": False, "text": f"{dataset} 의 에피소드({len(eps)}개)가 이번 녹화({len(kept)}개)보다 적습니다 — 다른 데이터셋입니다"})
                return
            tail = eps[len(eps) - len(kept):]
            bad = []
            for x, r in zip(kept, tail):
                if x.get("duration_s") is None:
                    continue
                d = float(r.get("length") or 0) / fps
                if abs(d - x["duration_s"]) > CLEAN_TOL_S:
                    bad.append(f"에피소드 {ep_no(x['episode'])}: 점검 {x['duration_s']:.1f}초 / 데이터셋 {d:.1f}초")
            if bad:
                self.state(clean={"ok": False, "text": f"{dataset} 의 마지막 {len(kept)}개가 이번 녹화와 길이가 다릅니다 — 만들지 않았습니다. " + "; ".join(bad[:3])})
                return
            idx = [int(tail[i]["episode_index"]) for i in marked]
            new_id = self.free_name(f"{dataset}_clean")
            r = self.api.post(f"{ds_path(dataset)}/edit", json={
                "operation": "delete_episodes", "params": {"episode_indices": idx}, "new_repo_id": new_id}, timeout_s=30)
            if not r.ok:
                why = r.detail or str(r.status)      # 409 는 녹화·추론·다른 편집과 겹쳤거나 이름이 이미 있을 때 — Studio 가 이유를 준다
                self.state(clean={"ok": False, "text": f"만들지 못했습니다: {why}"})
                self.log.warning("지운 사본 요청 거절: %s %s", r.status, r.detail)
                return
            self.state(clean={"ok": None, "text": f"{new_id} 만드는 중 (에피소드 {len(idx)}개 뺌)"})
            self.log.info("지운 사본 요청: %s → %s, 뺄 것 %s", dataset, new_id, idx)
            done = self.wait_edit()
            if done is None:
                return
            state, log = done
            if state == "error":
                self.state(clean={"ok": False, "text": f"{new_id} 를 만들지 못했습니다 — " + (" / ".join(log[-2:]) or "편집 로그 없음")})
                self.log.warning("지운 사본 실패: %s", log)
                return
            out = self.dataset(new_id)
            n_new = int(out.get("total_episodes") or 0) if out else None
            ok = n_new == len(eps) - len(idx)
            if out is None:
                text = f"{new_id} 가 만들어지지 않았습니다 — " + (" / ".join(log[-2:]) or "편집 로그 없음")
            elif ok:
                text = (f"{new_id} 를 만들었습니다 — {len(eps)}개 → {n_new}개 (뺀 것: 데이터셋 번호 {', '.join(str(i) for i in idx)}). "
                        f"원본은 그대로입니다")
            else:
                text = f"{new_id} 의 에피소드 수가 맞지 않습니다({n_new}개, 기대 {len(eps) - len(idx)}개) — 쓰지 마세요"
            self.state(clean={"ok": ok, "text": text, "target": new_id})
            self.log.info("지운 사본: %s %s → %s (%s)", dataset, len(eps), n_new, "맞음" if ok else "틀림")
        except PluginStop:
            return                                   # 플러그인을 끄는 중 — 편집은 Studio 에서 계속 돈다
        except Exception as e:  # noqa: BLE001 — 화면에 이유를 보여 준다
            self.state(clean={"ok": False, "text": f"실패: {str(e)[:300]}"})
            self.log.error("지운 사본 실패: %s", traceback.format_exc())

    def wait_edit(self) -> tuple[str, list[str]] | None:
        """편집 유닛이 끝날 때까지 기다린다 → (상태, 마지막 로그 줄). 상태 "error" 는 실패.
        오래 걸리면 None(편집은 Studio 에서 계속 돈다). 플러그인을 끄면 self.sleep 이 PluginStop 을 던진다."""
        deadline = time.monotonic() + CLEAN_WAIT_S
        while time.monotonic() < deadline:
            r = self.api.get("/api/datasets/edit-status", timeout_s=10)
            st = r.json() if r.ok else None
            if isinstance(st, dict) and not st.get("running"):
                return str(st.get("state") or ""), [str(x) for x in st.get("log") or []]
            self.sleep(CLEAN_POLL_S)
        self.state(clean={"ok": False, "text": "사본 만들기가 오래 걸립니다 — Studio 데이터셋 화면에서 확인하세요"})
        return None

    # ── 출력 ──

    def publish(self):
        self.save_session()
        self.state(card=self.card, history=self.history, counts=self.counts(), page_card=self.page_card(),
                   arms=", ".join(self.ifaces or self.fixed_arms.values()) or "자동")

    def page_card(self) -> dict | None:
        """판정 카드(kv.page_card). 점검 화면의 카드와 [작은 창]이 이것을 그린다.
        Studio 수집 화면에 플러그인 카드 칸이 있으면 그 칸도 같은 데이터를 그린다. 그 칸이 없는 Studio 는 이 키를 무시한다."""
        c = self.card
        if not c:
            return None
        lvl = {"사용 가능": "good", "트리밍 대상": "note", "검토 필요": "check", "재녹화 필요": "redo"}.get(c["verdict"], "info")
        # 번호 대신 "방금 찍은 에피소드" — 수집 화면의 "에피소드 N / M" 은 0부터 센 번호라 1부터 센 번호를 나란히 두면 헷갈린다
        head = c["verdict"]
        if c.get("rerecorded") or c.get("rerecord_requested"):
            lvl, head = "info", "다시 찍기로 함"
        m = c.get("metrics") or {}
        note = ""
        if m.get("duration_s") is not None and m.get("active_s") is not None:
            note = (f"길이 {m['duration_s']:.1f}초 = 시작 전 {m.get('lead_idle_s', 0):.1f}초 + 동작 {m['active_s']:.1f}초"
                    f" + 끝난 뒤 {m.get('tail_idle_s', 0):.1f}초")
        lines = [f["text"] for f in c.get("findings", []) if f["level"] != GOOD][:3]
        if c.get("can_rerecord"):
            # 다시 찍기 버튼은 Studio 의 [← 재녹화] 하나만 둔다(같은 일을 하는 버튼이 둘이면 헷갈린다) — 카드는 안내만
            actions = []
            if lvl in ("check", "redo"):
                lines.append("다시 찍으려면 아래 에피소드 제어의 [← 재녹화]를 누르세요 (리셋 동안만)")
            note = (note + " · " if note else "") + "리셋이 끝나면 [나중에 지울 목록에 넣기]로 바뀝니다"
        elif c.get("rerecorded") or c.get("rerecord_requested"):
            actions = []
        else:
            actions = [{"command": "mark", "label": "지울 목록에서 빼기" if c.get("marked") else "나중에 지울 목록에 넣기", "enabled": True}]
            if c.get("marked"):
                lvl, head = "info", "나중에 지울 목록에 있음"
        return {"page": "recording", "key": f"{c['episode']}@{c.get('ts')}", "level": lvl, "title": "녹화 점검",
                "headline": head, "subtitle": f"방금 찍은 에피소드 · 전체 {ep_no(c['episode'])}번째", "lines": lines, "note": note,
                "actions": actions}

    def counts(self) -> dict:
        c = {"사용 가능": 0, "트리밍 대상": 0, "검토 필요": 0, "재녹화 필요": 0, "다시 찍음": 0}
        for h in self.history:
            c[h["verdict"]] = c.get(h["verdict"], 0) + 1
        return c

    def write_log(self, row: dict):
        try:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError as e:
            self.log.warning("기록 실패: %s", e)

    def teardown(self):
        if self.recording and self.buf_t:
            self.log.info("녹화 중에 점검을 껐습니다 — 이번 에피소드는 점검하지 않습니다")


if __name__ == "__main__":
    raise SystemExit(Main.main())
