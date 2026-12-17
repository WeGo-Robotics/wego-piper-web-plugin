"""main — Studio 와 주고받는 부분 시험. 게이트웨이 대신 가짜 api 를 쓴다 (SDK 가 없으면 건너뜀)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("piper_plugin")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main as M  # noqa: E402
from trim_core import TrimParams  # noqa: E402


class Resp:
    def __init__(self, status=200, body=None, detail=""):
        self.status, self._body, self.detail = status, body, detail

    @property
    def ok(self):
        return 200 <= self.status < 300

    def json(self, default=None):
        return self._body if self._body is not None else default


class FakeApi:
    """경로별로 차례대로 돌려줄 응답(또는 던질 예외)을 받는다."""

    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def _next(self, method, path):
        self.calls.append((method, path))
        for key, seq in self.routes.items():
            if (method + " " + path).startswith(key):
                item = seq.pop(0) if len(seq) > 1 else seq[0]
                if isinstance(item, BaseException):
                    raise item
                return item
        raise AssertionError(f"예상 못 한 요청 {method} {path}")

    def get(self, path, **kw):
        return self._next("GET", path)

    def post(self, path, json=None, **kw):
        return self._next("POST", path)


def make(api, tmp_path):
    m = object.__new__(M.Main)
    m.api, m.kv = api, {}
    m.state = lambda **kw: m.kv.update(kw)
    m.log = SimpleNamespace(info=lambda *a: None, warning=lambda *a: None, error=lambda *a: None)
    m.sleep = lambda s: None
    m.params, m.suffix, m.worker, m.result = TrimParams(), "_trim", None, None
    m.src_id, m.dst_id, m.detail = "me/apple", "me/apple_trim", {"fps": 10}
    m.manual, m.manual_path = {}, tmp_path / "manual.json"
    return m


def test_wait_edit_keeps_polling_through_connection_errors(tmp_path):
    api = FakeApi({"GET /api/datasets/edit-status": [OSError("reset"), Resp(200, {"running": True}),
                                                     TimeoutError("slow"), Resp(200, {"running": False, "state": "done", "log": ["ok"]})]})
    m = make(api, tmp_path)
    assert m.wait_edit() == ("done", ["ok"])
    assert len(api.calls) == 4


def test_build_without_an_answer_and_without_a_copy_says_so(tmp_path, monkeypatch):
    api = FakeApi({"POST /api/datasets/me/apple/trim": [OSError("no answer")],
                   "GET /api/datasets/edit-status": [Resp(200, {"running": False, "state": "done", "log": []})],
                   "GET /api/datasets/me/apple_trim": [Resp(404)]})
    m = make(api, tmp_path)
    m.plans = {0: SimpleNamespace(n_after=5, first=2, last=6, n_before=10, keep=np.ones(10, bool))}
    monkeypatch.setattr(M, "trim_ranges", lambda plans: {"0": [2, 6]})
    m.run_build()
    assert m.kv["phase"] == "만들지 못함"


def test_build_without_an_answer_but_with_the_copy_is_checked_as_usual(tmp_path, monkeypatch):
    copy = {"total_frames": 5, "trim": {"episodes": {"0": {"first": 2, "last": 6}}}}
    api = FakeApi({"POST /api/datasets/me/apple/trim": [OSError("no answer")],
                   "GET /api/datasets/edit-status": [Resp(200, {"running": False, "state": "done", "log": []})],
                   "GET /api/datasets/me/apple_trim_2": [Resp(404)],
                   "GET /api/datasets/me/apple_trim": [Resp(200, copy)]})
    m = make(api, tmp_path)
    m.plans = {0: SimpleNamespace(n_after=5)}
    monkeypatch.setattr(M, "trim_ranges", lambda plans: {"0": [2, 6]})
    m.run_build()
    assert m.kv["phase"] == "끝" and m.result["verify"]["ok"]
    # 만든 이름은 결과에 남고, 화면의 '새 사본 이름'은 다음에 쓸 이름으로 바뀐다
    assert m.result["target"] == "me/apple_trim" and m.kv["target"] == "me/apple_trim_2"
    assert m.kv["detail"].startswith("me/apple_trim 를 만들었습니다")


def test_build_again_after_the_name_was_taken_picks_a_new_name(tmp_path, monkeypatch):
    api = FakeApi({"GET /api/datasets/me/apple_trim_2": [Resp(404)],
                   "GET /api/datasets/me/apple_trim": [Resp(200, {"id": "me/apple_trim"})]})
    m = make(api, tmp_path)
    m.plans = {0: object()}
    started = []
    monkeypatch.setattr(M.threading, "Thread", lambda **kw: SimpleNamespace(start=lambda: started.append(kw["name"]), is_alive=lambda: False))
    m.on_command("build", {})
    assert m.dst_id == "me/apple_trim_2" and started == ["trim-build"]


def test_manual_ranges_of_episodes_whose_length_changed_are_dropped(tmp_path):
    m = make(FakeApi({}), tmp_path)
    m.detail = {"fps": 10, "episodes": [{"episode_index": i} for i in (0, 1, 4)]}
    m.episodes = {0: (np.zeros((10, 1)), np.zeros((10, 1))), 1: (np.zeros((8, 1)), np.zeros((8, 1)))}
    m.manual = {0: [1, 8, 10], 1: [0, 7, 9], 2: [0, 3, 4], 3: [1, 2], 4: [0, 5, 9]}
    m.drop_stale_manual()
    assert m.manual == {0: [1, 8, 10], 4: [0, 5, 9]}   # 1: 길이 다름, 2·3: 데이터셋에 없음, 4: 아직 안 읽음 → 둔다
    assert m.manual_path.exists()


def test_stopping_while_reading_keeps_saved_manual_ranges(tmp_path):
    """미리보기를 읽다가 끄면 일부만 읽은 것으로 직접 조정 값을 정리하지 않는다 — 저장해 둔 값이 지워지면 안 된다."""
    detail = {"fps": 10, "features": {}, "episodes": [{"episode_index": i} for i in range(4)]}
    api = FakeApi({"GET /api/datasets/me/apple_trim": [Resp(404)], "GET /api/datasets/me/apple": [Resp(200, detail)]})
    m = make(api, tmp_path)
    m._stopping = False
    m.env = SimpleNamespace(runtime_dir=str(tmp_path))
    saved = tmp_path / "manual-me__apple.json"
    saved.write_text('{"0": [3, 20, 30], "3": [2, 25, 30]}')

    def read_then_stop(detail):
        m._stopping = True                   # 에피소드 0 을 읽은 뒤 [정지]
        return {0: (np.zeros((30, 1)), np.zeros((30, 1)))}

    m.read_episodes = read_then_stop
    m.select("me/apple")
    assert saved.read_text() == '{"0": [3, 20, 30], "3": [2, 25, 30]}'
    assert m.kv.get("phase") != "미리보기 끝"
