"""main — 원본 찾기와 경고. 게이트웨이 대신 가짜 api 를 쓴다 (SDK 가 없으면 건너뜀)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("piper_plugin")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main as M  # noqa: E402

CAM = "observation.images.top"


def ds(length, t0, trim=None):
    return {"fps": 10, "features": {CAM: {"dtype": "video"}}, "trim": trim, "rev": 1,
            "episodes": [{"episode_index": 0, "length": length, f"videos/{CAM}/chunk_index": 0, f"videos/{CAM}/file_index": 0,
                          f"videos/{CAM}/from_timestamp": t0, f"videos/{CAM}/to_timestamp": t0 + length / 10}]}


class Resp:
    def __init__(self, status, body=None):
        self.status, self._body, self.detail = status, body, ""

    @property
    def ok(self):
        return 200 <= self.status < 300

    def json(self, default=None):
        return self._body if self._body is not None else default


def make(config, sets):
    m = object.__new__(M.Main)
    m.config, m.kv = config, {}
    m.api = SimpleNamespace(get=lambda path, **kw: Resp(200, sets[path.split("/api/datasets/", 1)[1]])
                            if path.split("/api/datasets/", 1)[1] in sets else Resp(404))
    m.state = lambda **kw: m.kv.update(kw)
    m.log = SimpleNamespace(info=lambda *a: None, warning=lambda *a: None)
    return m


def test_source_comes_from_the_trim_record():
    sets = {"me/x_trim": ds(70, 2.0, trim={"source": "me/x", "episodes": {}}), "me/x": ds(100, 0.0)}
    m = make({"trimmed": "me/x_trim"}, sets)
    m.setup()
    assert m.kv["phase"] == "준비됨" and m.kv["source"] == "me/x" and m.kv["warn"] == ""


def test_a_chosen_source_that_differs_from_the_trim_record_is_warned():
    sets = {"me/x_trim": ds(70, 2.0, trim={"source": "me/x", "episodes": {}}), "me/y": ds(100, 0.0)}
    m = make({"trimmed": "me/x_trim", "source": "me/y"}, sets)
    m.setup()
    assert m.kv["phase"] == "준비됨" and "me/x" in m.kv["warn"] and "주의" in m.kv["detail"]


def test_a_gateway_hiccup_is_shown_not_a_crash():
    """게이트웨이와 연결이 끊겨도 setup 이 죽지 않고 이유를 보여 준다."""
    m = make({"trimmed": "me/x_trim"}, {})
    def boom(path, **kw):
        raise ConnectionResetError("reset")
    m.api = SimpleNamespace(get=boom)
    m.setup()
    assert m.kv["phase"] == "읽기 실패" and m.kv["items"] is None
