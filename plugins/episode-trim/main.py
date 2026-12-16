#!/usr/bin/env python3
"""episode-trim (정리본 만들기) — 고른 데이터셋의 시작·끝 정지를 잘라 낸 새 사본을 만든다.

1. 시작하면 미리보기만 한다 — 에피소드마다 몇 초 잘리는지와 "확인 권장" 표시. 아무것도 쓰지 않는다.
2. 화면에서 에피소드를 열어 남길 범위를 직접 바꿀 수 있다(명령 set_manual / clear_manual). 바꾼 값은
   <runtime>/manual-<원본>.json 에 남아 다시 켜도 이어진다.
3. [정리본 만들기](명령 build)를 누르면 새 사본을 만들고, 다시 열어 원본과 같은지 검증한다.
원본은 읽기만 한다. 같은 이름의 사본이 있으면 거절한다. 녹화가 돌고 있으면 만들지 않는다. 규칙·근거는 DESIGN.md.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import traceback
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from piper_plugin import Plugin  # noqa: E402
from trim_core import TrimParams  # noqa: E402
from trim_lerobot import analyze_dataset, build, verify  # noqa: E402

LEROBOT_ROOT = Path(os.environ.get("HF_HOME", "/data/hf")) / "lerobot"


def video_refs(src: Path, src_id: str) -> dict[int, list[dict]]:
    """에피소드별 카메라 영상 위치 — 화면은 Studio 의 데이터셋 영상 경로로 직접 받는다."""
    info = json.loads((src / "meta" / "info.json").read_text())
    cams = [k for k, v in info["features"].items() if v.get("dtype") == "video"]
    e = pd.concat([pd.read_parquet(f) for f in sorted((src / "meta" / "episodes").rglob("*.parquet"))])
    out = {}
    for _, r in e.iterrows():
        out[int(r["episode_index"])] = [{
            "name": c.split(".")[-1],
            "url": f"/api/datasets/{src_id}/videos/{c}/{int(r[f'videos/{c}/chunk_index'])}/{int(r[f'videos/{c}/file_index'])}",
            "t0": float(r[f"videos/{c}/from_timestamp"])} for c in cams]
    return out


class Main(Plugin):
    def setup(self):
        self.params = TrimParams(keep_s=float(self.config.get("keep_s", 0.5)),
                                 still_speed=float(self.config.get("still_speed", 4.5)),
                                 min_move_s=float(self.config.get("min_move_s", 0.2)))
        self.suffix = str(self.config.get("suffix") or "_trim").strip() or "_trim"
        self.worker: threading.Thread | None = None
        self.select(str(self.config.get("source") or "").strip())

    def select(self, src_id: str, name: str = ""):
        """정리할 데이터셋을 고른다(시작할 때와 화면의 [불러오기]). 만든 뒤에도 다른 데이터셋으로 계속할 수 있다."""
        self.src_id = src_id
        self.src = LEROBOT_ROOT / src_id if src_id else None
        self.dst_id = (name or self.free_name(src_id)) if src_id else ""
        self.dst = LEROBOT_ROOT / self.dst_id if self.dst_id else None
        self.manual_path = Path(self.env.runtime_dir) / f"manual-{src_id.replace('/', '__')}.json"
        self.manual = self.load_manual() if src_id else {}
        self.videos = {}
        self.state(source=self.src_id, target=self.dst_id, params=self.params.__dict__, preview=None, result=None)
        if self.check_source():
            self.videos = video_refs(self.src, self.src_id)
            self.preview()

    def free_name(self, src_id: str) -> str:
        """새 사본 이름 — 원본<끝말>, 있으면 _2, _3 … 빈 이름 (덮어쓰지 않는다)."""
        base = f"{src_id}{self.suffix}"
        if not (LEROBOT_ROOT / base).exists():
            return base
        i = 2
        while (LEROBOT_ROOT / f"{base}_{i}").exists():
            i += 1
        return f"{base}_{i}"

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
            self.state(phase="데이터셋을 고르세요", detail="설정 탭에서 정리할 데이터셋을 고른 뒤 다시 시작하세요")
            return False
        if not (self.src / "meta" / "info.json").exists():
            self.state(phase="못 찾음", detail=f"{self.src_id} 를 찾지 못했습니다 — 로컬에 녹화한 데이터셋만 정리할 수 있습니다")
            return False
        return True

    def preview(self):
        self.state(phase="미리보기 중", detail=f"{self.src_id} 를 읽는 중")
        try:
            summary, plans = analyze_dataset(self.src, self.params, self.manual)
        except Exception as e:  # noqa: BLE001 — 화면에 이유를 보여 준다
            self.state(phase="미리보기 실패", detail=str(e)[:300])
            self.log.error("미리보기 실패: %s", traceback.format_exc())
            return
        fps = summary["fps"]
        eps = []
        for ep, pl in sorted(plans.items()):
            d = pl.to_dict(fps)
            d.update(episode=ep, moving=pl.moving, cams=self.videos.get(ep, []))
            eps.append(d)
        nrev, nman = len(summary["review"]), len(summary["manual"])
        self.state(phase="미리보기 끝", preview={"summary": summary, "episodes": eps},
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
            if new and not self.valid_name(new):
                self.state(detail=f"새 사본 이름이 맞지 않습니다: {new} — 영문·숫자·_·- 와 '소유자/이름' 꼴, 없는 이름이어야 합니다")
                return
            self.select(src_id, new)
            return
        if self.state_value("result") and name in ("set_manual", "clear_manual", "build"):
            # 만든 뒤 다시 고치면 새 이름으로 다시 만든다 — 만든 사본은 그대로 둔다
            self.dst_id = self.free_name(self.src_id)
            self.dst = LEROBOT_ROOT / self.dst_id
            self.state(result=None, target=self.dst_id)
        if name == "set_manual":
            ep, first, last = int(args["episode"]), int(args["first"]), int(args["last"])
            self.manual[ep] = [first, last]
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
            self.start_build()

    @staticmethod
    def valid_name(name: str) -> bool:
        import re
        return bool(re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", name)) and ".." not in name \
            and not (LEROBOT_ROOT / name).exists()

    def state_value(self, key: str):
        return getattr(self, "_state", {}).get(key)

    def start_build(self):
        if not self.check_source():
            return
        act = self.robot.activity() or {}
        if "recording" in (act.get("running") or []):
            self.state(detail="녹화가 돌고 있어 만들지 않습니다 — 녹화를 마친 뒤 다시 누르세요")
            return
        if self.dst.exists():
            self.state(detail=f"{self.dst_id} 가 이미 있습니다 — 설정에서 다른 끝말을 고르세요(덮어쓰지 않습니다)")
            return
        # 만들기·검증은 뒤에서 — 앞(반복 함수)이 상태를 계속 올려야 화면에서 진행이 사라지지 않는다(검증 약 25초 실측)
        self.worker = threading.Thread(target=self.run_build, name="trim-build", daemon=True)
        self.worker.start()

    def run_build(self):
        self.state(phase="만드는 중", detail=f"{self.dst_id} 만드는 중")
        try:
            rep = build(self.src, self.dst, self.params, manual=self.manual)
            self.state(phase="검증 중", detail="새 사본을 다시 열어 원본과 같은지 보는 중")
            ver = verify(self.src, self.dst)
        except Exception as e:  # noqa: BLE001
            self.state(phase="실패", detail=str(e)[:300])
            self.log.error("만들기 실패: %s", traceback.format_exc())
            return
        ok = "같음" if ver["ok"] else f"다름 {ver['mismatches'][:5]}"
        self.state(phase="끝", result={"target": self.dst_id, "seconds": rep["seconds"], "verify": ver,
                                       "manual": sorted(self.manual)},
                   detail=f"{self.dst_id} 를 만들었습니다 ({rep['seconds']}초). 검증: 표본 {ver['checked_frames']}프레임 원본과 {ok}. "
                          f"학습 화면의 데이터셋 목록에 보입니다")
        self.log.info("만들기 끝: %s, 검증 %s, 직접 조정 %s", self.dst_id, ver, sorted(self.manual))


if __name__ == "__main__":
    raise SystemExit(Main.main())
