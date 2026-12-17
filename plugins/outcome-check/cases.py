"""시험 묶음 — 전후 사진 쌍과 사람이 누른 정답. 표준 라이브러리만 쓴다.

    <root>/pairs.json      [{id, label, kind, task, before, after, …}]
    <root>/img/<번호>_before.jpg · <번호>_after.jpg

모양은 wego-piper-web 의 `tools/decision_eval.py` 가 읽는 것과 같다 — `run --out <root>` 가 그대로 돈다.
화면(스레드 여럿)이 같이 만지므로 락을 쓰고, 파일은 임시 파일에 쓴 뒤 이름을 바꾼다.
"""

from __future__ import annotations

import io
import json
import os
import threading
import time
import zipfile
from pathlib import Path

#: 종류 → (화면 이름, 정답이 "옮겨짐" 인가). 순서가 화면 순서다
KINDS: dict[str, tuple[str, bool]] = {
    "success": ("옮겨짐", True),
    "dropped": ("상자 밖에 떨어짐", False),
    "edge": ("가장자리에 걸침", False),
    "held": ("쥔 채 멈춤", False),
    "one_of_two": ("둘 중 하나만", False),
    "other_box": ("다른 상자에 들어감", False),
}


def parse_goals(text: str) -> dict[str, int]:
    """`success=10, dropped=20` → 표. 모르는 이름·숫자는 ValueError — 조용히 0 이 되면 목표가 사라진다."""
    out = {}
    for part in filter(None, (p.strip() for p in text.replace("\n", ",").split(","))):
        kind, _, n = (x.strip() for x in part.partition("="))
        if kind not in KINDS or not n.isdigit():
            raise ValueError(f"목표를 읽지 못했다: '{part}' (예: dropped=20, 이름은 {'·'.join(KINDS)})")
        out[kind] = int(n)
    return out


class Cases:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self._lock = threading.Lock()
        (self.root / "img").mkdir(parents=True, exist_ok=True)
        self._rows: list[dict] = []
        f = self.root / "pairs.json"
        if f.is_file():
            # 못 읽으면 그대로 터진다 — 빈 목록으로 시작하면 다음 저장이 사람이 찍은 묶음을 덮어쓴다
            self._rows = json.loads(f.read_text(encoding="utf-8"))

    def _write(self, rel: str, data: bytes) -> None:
        tmp = self.root / f"{rel}.tmp"
        tmp.write_bytes(data)
        os.replace(tmp, self.root / rel)

    def _save(self, rows: list[dict]) -> None:
        self._write("pairs.json", json.dumps(rows, ensure_ascii=False, indent=1).encode())
        self._rows = rows

    def add(self, *, task: str, kind: str, camera: str, before: bytes, after: bytes) -> dict:
        if kind not in KINDS:
            raise ValueError(f"모르는 종류: {kind}")
        label = KINDS[kind][1]
        with self._lock:
            n = max((r["episode"] for r in self._rows), default=0) + 1
            for tag, jpeg in (("before", before), ("after", after)):
                self._write(f"img/{n:04d}_{tag}.jpg", jpeg)
            row = {"dataset": f"captured/{camera}", "episode": n, "camera": camera, "task": task,
                   "before": f"img/{n:04d}_before.jpg", "after": f"img/{n:04d}_after.jpg",
                   # 시각을 넣는다 — 마지막 쌍을 지우고 다시 찍으면 번호가 같아, 채점 도구가 앞 사진의 답을 새 사진에 붙인다
                   "id": f"captured_{n:04d}_{time.time_ns() // 1_000_000}_{'ok' if label else 'no'}", "label": label, "kind": kind, "frame": 0,
                   "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
            self._save([*self._rows, row])
            return row

    def delete(self, episode: int) -> bool:
        with self._lock:
            row = next((r for r in self._rows if r["episode"] == episode), None)
            if row is None:
                return False
            self._save([r for r in self._rows if r is not row])          # 목록 먼저 — 사진만 사라진 줄이 남지 않게
            for k in ("before", "after"):
                (self.root / row[k]).unlink(missing_ok=True)
            return True

    def rows(self) -> list[dict]:
        with self._lock:
            return list(self._rows)

    def counts(self) -> dict[str, int]:
        out = dict.fromkeys(KINDS, 0)
        for r in self.rows():
            out[r["kind"]] += 1
        return out

    def image(self, episode: int, which: str) -> bytes | None:
        row = next((r for r in self.rows() if r["episode"] == episode), None)
        return (self.root / row[which]).read_bytes() if row and which in ("before", "after") else None

    def export(self) -> bytes:
        """`pairs.json` + 사진 zip. 풀어서 `decision_eval.py run --out <폴더>` 로 채점한다."""
        buf = io.BytesIO()
        with self._lock, zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
            z.writestr("pairs.json", json.dumps(self._rows, ensure_ascii=False, indent=1))
            for r in self._rows:
                for k in ("before", "after"):
                    z.write(self.root / r[k], r[k])
        return buf.getvalue()
