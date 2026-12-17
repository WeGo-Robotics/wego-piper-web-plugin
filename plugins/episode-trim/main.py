#!/usr/bin/env python3
"""episode-trim (정리본 만들기) — 고른 데이터셋의 시작·끝 정지를 잘라 낸 새 사본을 Studio 에 만들게 한다.

1. 시작하면 미리보기만 한다 — 에피소드마다 몇 초 잘리는지와 "확인 권장" 표시. 아무것도 쓰지 않는다.
   프레임별 상태·명령은 `GET /api/datasets/{id}/episodes/{ep}/bundle` 의 `state_action.csv`, 영상 위치는
   `GET /api/datasets/{id}` 에서 읽는다(`datasets.read`). 데이터셋 폴더를 직접 열지 않는다.
2. 화면에서 에피소드를 열어 남길 범위를 직접 바꿀 수 있다(명령 set_manual / clear_manual). 바꾼 값은
   <runtime>/manual-<원본>.json 에 남아 다시 켜도 이어진다.
3. [정리본 만들기](명령 build)를 누르면 에피소드별 남길 범위를 `POST /api/datasets/{id}/trim`(`datasets.write`)에
   넘긴다. 행 삭제·번호·영상 시각·통계·사본 폴더·검증은 Studio 의 변환기가 한다. 원본은 바뀌지 않고, 같은 이름이
   있거나 녹화·다른 편집이 도는 중이면 Studio 가 거절한다(409). 끝나면 새 사본의 프레임 수와 범위를 확인한다.
규칙·근거는 DESIGN.md.
"""

from __future__ import annotations

import http.client
import json
import re
import sys
import threading
import time
import traceback
from pathlib import Path
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parent))
from piper_plugin import Plugin, PluginStop  # noqa: E402
from dataset_api import image_cams, state_action, video_refs  # noqa: E402
from trim_core import TrimParams, analyze, trim_ranges  # noqa: E402

REPO_ID = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
NET_ERRORS = (OSError, http.client.HTTPException)   # 게이트웨이 연결 끊김·시간 초과·응답이 중간에 끊김
BUILD_WAIT_S = 1800
POLL_S = 2.0


def ds_path(repo_id: str) -> str:
    return f"/api/datasets/{quote(repo_id, safe='/')}"


class Main(Plugin):
    def setup(self):
        self.params = TrimParams(keep_s=float(self.config.get("keep_s", 0.5)),
                                 still_speed=float(self.config.get("still_speed", 4.5)),
                                 min_move_s=float(self.config.get("min_move_s", 0.2)))
        self.suffix = str(self.config.get("suffix") or "_trim").strip() or "_trim"
        self.worker: threading.Thread | None = None
        self.plans: dict = {}
        self.result: dict | None = None
        self.select(str(self.config.get("source") or "").strip())

    # ── Studio API ──

    def dataset(self, repo_id: str) -> dict | None:
        """데이터셋 상세. 없으면 None, 읽지 못하면 RuntimeError."""
        r = self.api.get(ds_path(repo_id), timeout_s=30)
        if r.status == 404:
            return None
        if not r.ok or not isinstance(r.json(), dict):
            raise RuntimeError(f"{repo_id} 를 읽지 못했습니다 ({r.status} {r.detail})")
        return r.json()

    def read_episodes(self, detail: dict) -> dict:
        """에피소드마다 (상태, 명령). 묶음 API 는 카메라 사진도 넣으므로 카메라 하나·사진 몇 장만 고르게 해 가볍게 둔다."""
        cams = image_cams(detail)
        q = (f"cams={quote(cams[0])}&" if cams else "") + "at=every:100000"
        eps = sorted(int(e["episode_index"]) for e in detail.get("episodes") or [] if "episode_index" in e)
        out = {}
        for i, ep in enumerate(eps):
            if self.stopping:
                break
            r = self.api.get(f"{ds_path(self.src_id)}/episodes/{ep}/bundle?{q}", timeout_s=60)
            if not r.ok:
                raise RuntimeError(f"에피소드 {ep} 를 읽지 못했습니다 ({r.status} {r.detail})")
            out[ep] = state_action(r.body)
            if i % 10 == 9:
                self.state(detail=f"{self.src_id} 읽는 중 — 에피소드 {i + 1}/{len(eps)}")
        return out

    # ── 고르기 ──

    def select(self, src_id: str, name: str = ""):
        """정리할 데이터셋을 고른다(시작할 때와 화면의 [불러오기]). 만든 뒤에도 다른 데이터셋으로 계속할 수 있다."""
        self.src_id = src_id
        self.detail: dict | None = None
        self.episodes: dict = {}
        self.plans = {}
        self.manual_path = Path(self.env.runtime_dir) / f"manual-{src_id.replace('/', '__')}.json"
        self.manual = self.load_manual() if src_id else {}
        self.videos = {}
        self.dst_id = ""
        self.result = None
        self.state(source=self.src_id, target="", params=self.params.__dict__, preview=None, result=None)
        if not self.check_source():
            return
        try:
            self.dst_id = name or self.free_name(src_id)
            self.state(target=self.dst_id, phase="미리보기 중", detail=f"{self.src_id} 를 읽는 중")
            self.videos = video_refs(self.src_id, self.detail)
            self.episodes = self.read_episodes(self.detail)
        except Exception as e:  # noqa: BLE001 — 화면에 이유를 보여 준다
            self.state(phase="미리보기 실패", detail=str(e)[:300])
            self.log.error("읽기 실패: %s", traceback.format_exc())
            return
        if self.stopping:
            return                                   # 읽다가 끄는 중 — 일부만 읽은 것으로 미리보기·직접 조정 정리를 하지 않는다
        self.preview()

    def free_name(self, src_id: str) -> str:
        """새 사본 이름 — 원본<끝말>, 있으면 _2, _3 … 빈 이름 (덮어쓰지 않는다)."""
        base = f"{src_id}{self.suffix}"
        name, i = base, 2
        while self.dataset(name) is not None:
            name, i = f"{base}_{i}", i + 1
        return name

    # ── 사람이 바꾼 범위 ──

    def load_manual(self) -> dict:
        try:
            return {int(k): v for k, v in json.loads(self.manual_path.read_text()).items()}
        except (OSError, ValueError):
            return {}

    def save_manual(self):
        self.manual_path.parent.mkdir(parents=True, exist_ok=True)
        self.manual_path.write_text(json.dumps({str(k): v for k, v in self.manual.items()}))

    # ── 미리보기 ──

    def check_source(self) -> bool:
        if not self.src_id:
            self.state(phase="데이터셋을 고르세요", detail="화면 맨 위 목록(또는 설정 탭)에서 정리할 데이터셋을 고르세요")
            return False
        try:
            self.detail = self.dataset(self.src_id)
        except (RuntimeError, *NET_ERRORS) as e:
            self.state(phase="읽기 실패", detail=str(e)[:300])
            return False
        if self.detail is None:
            self.state(phase="못 찾음", detail=f"{self.src_id} 를 찾지 못했습니다 — 로컬에 녹화한 데이터셋만 정리할 수 있습니다")
            return False
        if self.detail.get("trim"):
            self.state(phase="이미 자른 사본", detail=f"{self.src_id} 는 이미 자른 사본입니다 — 원본을 고르세요")
            return False
        return True

    def drop_stale_manual(self):
        """직접 정한 범위는 [첫, 끝, 그때 에피소드 길이] 로 남긴다. 길이가 바뀌었거나 없는 에피소드면
        (데이터셋에서 에피소드를 지워 번호가 당겨진 경우 등) 엉뚱한 에피소드에 붙지 않게 버린다."""
        listed = {int(e["episode_index"]) for e in (self.detail or {}).get("episodes") or [] if "episode_index" in e}
        stale = [ep for ep, v in self.manual.items()
                 if ep not in listed or (ep in self.episodes and len(v) > 2 and int(v[2]) != len(self.episodes[ep][0]))]
        if stale:
            for ep in stale:
                self.manual.pop(ep, None)
            self.save_manual()
            self.log.warning("에피소드 길이가 바뀌어 직접 정한 범위를 버림: %s", stale)

    def fps(self) -> float:
        return float((self.detail or {}).get("fps") or 0)

    def preview(self):
        if not self.episodes or self.fps() <= 0:
            self.state(phase="미리보기 실패", detail=f"{self.src_id} 에 읽을 에피소드가 없습니다")
            return
        self.drop_stale_manual()
        summary, plans = analyze(self.episodes, self.fps(), self.params, self.manual)
        self.plans = plans
        eps = []
        for ep, pl in sorted(plans.items()):
            d = pl.to_dict(self.fps())
            d.update(episode=ep, moving=pl.moving, cams=self.videos.get(ep, []))
            eps.append(d)
        nrev, nman = len(summary["review"]), len(summary["manual"])
        self.state(phase="미리보기 끝", preview={"summary": summary, "episodes": eps}, result=self.result, target=self.dst_id,
                   detail=f"프레임 {summary['frames_before']} → {summary['frames_after']} (−{summary['removed_pct']}%). "
                          f"확인 권장 {nrev}개" + (f", 직접 조정 {nman}개" if nman else "") +
                          f". 확인했으면 [정리본 만들기] — 새 이름: {self.dst_id}")
        self.log.info("미리보기: 프레임 %s→%s, 확인 권장 %s, 직접 조정 %s",
                      summary["frames_before"], summary["frames_after"], summary["review"], summary["manual"])

    def loop(self):
        self.sleep(1.0)

    # ── 버튼 ──

    def on_command(self, name: str, args: dict) -> None:
        if self.worker and self.worker.is_alive():
            return                                   # 만드는 중에는 아무것도 바꾸지 않는다
        if name == "select":
            src_id = str(args.get("source") or "").strip()
            new = str(args.get("name") or "").strip()
            try:
                bad = bool(new) and not self.valid_name(new)
            except (RuntimeError, *NET_ERRORS) as e:
                self.state(detail=f"이름을 확인하지 못했습니다: {e}"[:300])
                return
            if bad:
                self.state(detail=f"새 사본 이름이 맞지 않습니다: {new} — 영문·숫자·_·- 와 '소유자/이름' 꼴, 없는 이름이어야 합니다")
                return
            self.select(src_id, new)
            return
        if not self.plans:
            self.state(detail="미리보기가 없습니다 — 데이터셋을 먼저 불러오세요")
            return
        try:
            # 만든 뒤 다시 고치거나, 그사이 같은 이름이 생겼으면(앞의 만들기가 Studio 에서 끝난 경우 등) 새 이름으로 —
            # 있는 사본은 그대로 둔다
            taken = name == "build" and self.dataset(self.dst_id) is not None
            if (self.result and name in ("set_manual", "clear_manual", "build")) or taken:
                self.dst_id = self.free_name(self.src_id)
        except (RuntimeError, *NET_ERRORS) as e:
            self.state(detail=f"Studio 에서 데이터셋을 읽지 못했습니다: {e}"[:300])
            return
        if self.result and name in ("set_manual", "clear_manual", "build"):
            self.result = None                       # 화면에는 새 미리보기·만들기 상태와 한 번에 보낸다(따로 보내면 옛 범위가 잠깐 보인다)
        if name == "set_manual":
            ep, first, last = int(args["episode"]), int(args["first"]), int(args["last"])
            pl = self.plans.get(ep)
            self.manual[ep] = [first, last] + ([pl.n_before] if pl else [])
            self.save_manual()
            self.log.info("에피소드 %s 범위를 직접 정함: %s~%s", ep, first, last)
            self.preview()
        elif name == "clear_manual":
            if args.get("episode") is None:
                self.manual = {}
            else:
                self.manual.pop(int(args["episode"]), None)
            self.save_manual()
            self.preview()
        elif name == "build":
            self.state(result=None, target=self.dst_id)
            self.worker = threading.Thread(target=self.run_build, name="trim-build", daemon=True)
            self.worker.start()

    def valid_name(self, name: str) -> bool:
        return bool(REPO_ID.fullmatch(name)) and ".." not in name and self.dataset(name) is None

    def note(self) -> str:
        """사본 표식에 남길 규칙·임계값 — Studio 데이터셋 상세 화면에 보인다."""
        p = self.params
        text = (f"episode-trim: 시작 전·끝난 뒤 정지만 자름 — 정지 = 상태·명령 모두 {p.still_speed}눈금/초 미만, "
                f"움직임 {p.min_move_s}초 이상, 출발 직전·멈춘 직후 {p.keep_s}초 남김")
        if self.manual:
            text += f". 사람이 범위를 바꾼 에피소드(데이터셋 번호, 0부터): {', '.join(str(e) for e in sorted(self.manual))}"
        return text[:2000]

    def run_build(self):
        """범위만 정해 Studio 에 넘기고, 끝나면 새 사본을 확인한다. 만드는 일은 Studio 의 편집 유닛이 한다."""
        try:
            ranges = trim_ranges(self.plans)
            if not ranges:
                self.state(detail="자를 에피소드가 없습니다 — 모든 에피소드가 그대로입니다")
                return
            expect = sum(pl.n_after for pl in self.plans.values())
            t0 = time.time()
            try:
                r = self.api.post(f"{ds_path(self.src_id)}/trim", timeout_s=60,
                                  json={"ranges": ranges, "note": self.note(), "new_repo_id": self.dst_id})
            except NET_ERRORS as e:
                # 응답을 못 받았다 — 요청이 Studio 에 닿았을 수도 있으니 편집이 끝나길 기다린 뒤 사본이 있는지로 판단한다
                self.log.warning("자르기 요청 응답 없음: %s", e)
                r = None
            if r is not None and not r.ok:
                why = r.detail or str(r.status)      # 409 는 녹화·추론·다른 편집과 겹쳤거나 이름이 이미 있을 때 — Studio 가 이유를 준다
                self.state(phase="만들지 못함", detail=f"만들지 못했습니다: {why}")
                self.log.warning("자르기 요청 거절: %s %s", r.status, r.detail)
                return
            self.state(phase="만드는 중", detail=f"{self.dst_id} 만드는 중 (에피소드 {len(ranges)}개 자름) — Studio 가 만들고 검증합니다")
            self.log.info("자르기 요청: %s → %s, 에피소드 %d개", self.src_id, self.dst_id, len(ranges))
            done = self.wait_edit()
            if done is None:
                return
            state, log = done
            if state != "error" and r is None and self.dataset(self.dst_id) is None:
                self.state(phase="만들지 못함", detail="Studio 의 응답을 받지 못했고 새 사본도 없습니다 — 연결을 확인하고 다시 누르세요")
                return
            if state == "error":
                self.state(phase="실패", detail=f"{self.dst_id} 를 만들지 못했습니다 — " + (" / ".join(log[-2:]) or "편집 로그 없음"))
                self.log.warning("자르기 실패: %s", log)
                return
            out = self.dataset(self.dst_id)
            if out is None:
                self.state(phase="실패", detail=f"{self.dst_id} 가 만들어지지 않았습니다 — " + (" / ".join(log[-2:]) or "편집 로그 없음"))
                return
            got = int(out.get("total_frames") or 0)
            cut = ((out.get("trim") or {}).get("episodes")) or {}
            wrong = [ep for ep, (a, b) in ranges.items()
                     if not isinstance(cut.get(ep), dict) or [cut[ep].get("first"), cut[ep].get("last")] != [a, b]]
            ok = got == expect and not wrong
            text = (f"프레임 {got}개, 범위 {len(ranges)}개 모두 요청과 같음" if ok else
                    f"요청과 다름 — 프레임 {got}개(기대 {expect}개)" + (f", 범위가 다른 에피소드 {[int(e) + 1 for e in wrong[:5]]}" if wrong else ""))
            seconds = round(time.time() - t0, 1)
            self.result = {"target": self.dst_id, "seconds": seconds, "verify": {"ok": ok, "text": text},
                           "manual": sorted(self.manual)}
            try:
                self.dst_id = self.free_name(self.src_id)   # 방금 만든 이름은 이제 쓰였으니 화면에는 다음에 쓸 이름을 보인다
            except (RuntimeError, *NET_ERRORS):
                pass                                         # 다시 누를 때 한 번 더 확인한다
            self.state(phase="끝" if ok else "확인 필요", result=self.result, target=self.dst_id,
                       detail=f"{self.result['target']} 를 만들었습니다 ({seconds}초). 확인: {text}. 학습 화면의 데이터셋 목록에 보입니다")
            self.log.info("만들기 끝: %s, %s, 직접 조정 %s", self.result["target"], text, sorted(self.manual))
        except PluginStop:
            return                                   # 플러그인을 끄는 중 — 자르기는 Studio 에서 계속 돈다
        except Exception as e:  # noqa: BLE001 — 화면에 이유를 보여 준다
            self.state(phase="실패", detail=str(e)[:300])
            self.log.error("만들기 실패: %s", traceback.format_exc())

    def wait_edit(self) -> tuple[str, list[str]] | None:
        """편집 유닛이 끝날 때까지 기다린다 → (상태, 마지막 로그 줄). 상태 "error" 는 실패.
        오래 걸리면 None(자르기는 Studio 에서 계속 돈다). 플러그인을 끄면 self.sleep 이 PluginStop 을 던진다."""
        deadline = time.monotonic() + BUILD_WAIT_S
        while time.monotonic() < deadline:
            try:
                r = self.api.get("/api/datasets/edit-status", timeout_s=10)
                st = r.json() if r.ok else None
            except NET_ERRORS:                       # 게이트웨이를 다시 켜는 중 등 — 자르기는 Studio 에서 계속 돈다
                st = None
            if isinstance(st, dict) and not st.get("running"):
                return str(st.get("state") or ""), [str(x) for x in st.get("log") or []]
            self.sleep(POLL_S)
        self.state(phase="확인 필요", detail="만들기가 오래 걸립니다 — Studio 데이터셋 화면에서 확인하세요")
        return None


if __name__ == "__main__":
    raise SystemExit(Main.main())
