"""`outcome-check` — 누른 뒤의 프레임만 찍고, 저장한 묶음이 측정 스크립트가 읽는 모양이며, 사람이 찍은 것을 잃지 않는다.

    python -m pytest -q tests
"""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import threading
import time
import zipfile
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")
pytest.importorskip("piper_plugin")
from fastapi.testclient import TestClient  # noqa: E402

PLUGIN = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("outcome_check_main", PLUGIN / "main.py")
main = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = main
spec.loader.exec_module(main)

TASK = "put the red apple in the left box"


class Feeder:
    """카메라 흉내 — 프레임마다 밝기가 다르다."""

    def __init__(self, studio, shape=(480, 640, 3)):
        self.studio, self.shape, self.value, self._on = studio, shape, 0, True
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        while self._on:
            self.studio.feed(np.full(self.shape, self.value, np.uint8), time.time_ns())
            time.sleep(0.01)

    def stop(self):
        self._on = False
        self.t.join()


@pytest.fixture
def studio(tmp_path):
    return main.Studio(main.Cases(tmp_path / "cases"), [TASK], {"dropped": 2}, "top")


@pytest.fixture
def feed(studio):
    f = Feeder(studio)
    yield f
    f.stop()


def test_manifest_has_no_way_out():
    yaml = pytest.importorskip("yaml")
    m = yaml.safe_load((PLUGIN / "plugin.yaml").read_text(encoding="utf-8"))
    assert m["name"] == PLUGIN.name and m["ui"] == "server"
    assert not m["permissions"]
    for c in m["config"]:
        if c["key"] == "goals":
            main.parse_goals(c["default"])


def test_a_pair_is_saved_in_the_shape_the_scorer_reads(studio, feed):
    c = TestClient(main.build_app(studio))
    feed.value = 10
    time.sleep(0.05)
    assert c.post("/api/shoot", json={"which": "before"}).status_code == 200
    feed.value = 200
    time.sleep(0.05)
    assert c.post("/api/shoot", json={"which": "after"}).status_code == 200
    st = c.post("/api/save", json={"task": TASK, "kind": "dropped"}).json()
    assert st["draft"] == {} and st["rows"][0]["kind"] == "상자 밖에 떨어짐"
    assert studio.left() == 1

    z = zipfile.ZipFile(io.BytesIO(c.get("/api/export.zip").content))
    row = json.loads(z.read("pairs.json"))[0]
    assert row["label"] is False and row["kind"] == "dropped" and row["task"] == TASK and row["id"].endswith("_no")
    import cv2

    mean = [cv2.imdecode(np.frombuffer(z.read(row[k]), np.uint8), 1).mean() for k in ("before", "after")]
    assert mean[0] == pytest.approx(10, abs=2) and mean[1] == pytest.approx(200, abs=2)      # 앞뒤가 안 바뀐다


def test_a_frozen_camera_is_refused(studio):
    """발행자가 죽은 세그먼트는 옛 프레임을 계속 준다 — 누른 뒤의 것이 아니면 찍지 않는다."""
    studio.feed(np.zeros((480, 640, 3), np.uint8), time.time_ns())
    with pytest.raises(TimeoutError):
        studio.shoot("before", timeout_s=0.1)
    time.sleep(main.STALE_S)
    assert studio.preview() is None


def test_after_needs_before_and_a_new_before_drops_the_old_after(studio, feed):
    with pytest.raises(ValueError):
        studio.shoot("after")
    studio.shoot("before")
    studio.shoot("after")
    studio.shoot("before")
    assert studio.draft("after") is None
    with pytest.raises(ValueError):
        studio.save(TASK, "dropped", False)


def test_double_click_saves_once_and_keep_before_allows_another_after(studio, feed):
    studio.shoot("before")
    studio.shoot("after")
    studio.save(TASK, "edge", True)
    with pytest.raises(ValueError):
        studio.save(TASK, "edge", True)
    studio.shoot("after")
    studio.save(TASK, "held", False)
    assert [r["episode"] for r in studio.cases.rows()] == [1, 2]


def test_cases_survive_restart_and_delete_does_not_reuse_a_kept_number(tmp_path):
    a = main.Cases(tmp_path)
    for kind in ("success", "dropped", "edge"):
        a.add(task=TASK, kind=kind, camera="top", before=b"b", after=kind.encode())
    assert a.delete(1) and not a.delete(1)
    b = main.Cases(tmp_path)
    assert [r["episode"] for r in b.rows()] == [2, 3]
    assert b.add(task=TASK, kind="held", camera="top", before=b"b", after=b"held")["episode"] == 4
    assert b.image(2, "after") == b"dropped" and b.image(1, "after") is None


def test_broken_list_is_not_overwritten(tmp_path):
    (tmp_path / "pairs.json").write_text("{깨짐", encoding="utf-8")
    with pytest.raises(ValueError):
        main.Cases(tmp_path)
    assert (tmp_path / "pairs.json").read_text(encoding="utf-8") == "{깨짐"


def test_photo_size_fits_what_the_model_accepts():
    assert main.fit(np.zeros((1080, 1920, 3), np.uint8)).shape == (882, 1568, 3)
    assert main.fit(np.zeros((480, 640, 3), np.uint8)).shape == (480, 640, 3)
    with pytest.raises(ValueError):
        main.fit(np.zeros((240, 320, 3), np.uint8))


def test_goals_refuse_typos():
    assert main.parse_goals("dropped=20, edge=15") == {"dropped": 20, "edge": 15}
    with pytest.raises(ValueError):
        main.parse_goals("droped=20")
