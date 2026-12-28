"""`find-words` — 말을 읽고, 모델의 답을 정리하고, 약속한 모양으로 올린다. 모델은 가짜다.

    python -m pytest -q tests
"""

from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")
pytest.importorskip("piper_plugin")

PLUGIN = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("find_words_main", PLUGIN / "main.py")
main = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = main
spec.loader.exec_module(main)

from piper_plugin.plugin import PluginStop  # noqa: E402


def plugin(monkeypatch, **config):
    p = object.__new__(main.FindWords)
    p.name, p.cameras = "find-words", {"cam1": "top", "cam2": None}
    p.config = {"words": "red box=빨간 통\nblue cube=파란 큐브", "every_s": 2, "conf": 0.3, "device": "cpu", "preview": True, **config}
    p._stopping, p._stop_reason, p.log = False, "", logging.getLogger("t")
    p.said, p.sent, p.metas, p.shown = {}, [], [], []
    for k, f in {"state": lambda **kv: p.said.update(kv), "publish_meta": p.metas.append, "publish_preview": lambda n, i: p.shown.append((n, i.shape)),
                 "publish_detections": lambda n, s, payload=None: p.sent.append((n, payload)), "sleep": lambda s: None,
                 "camera": lambda s: type("Cam", (), {"read_new": lambda self, timeout_s=0: (np.zeros((480, 640, 3), np.uint8), 7, 1_700_000_000_000_000_000)})()}.items():
        monkeypatch.setattr(p, k, f, raising=False)
    monkeypatch.setattr(p, "model", lambda: lambda bgr, words, conf: [("red box", 0.54, [343.0, 174.0, 600.0, 257.0]), ("blue cube", 0.64, [474.0, 188.0, 522.0, 222.0])], raising=False)
    return p


def test_words_are_pairs():
    assert main.pairs("Red  box=빨간 통\n apple. ;\nblue cube = 파란 큐브\n") == {"red box": "빨간 통", "apple": "apple", "blue cube": "파란 큐브"}
    assert main.korean({"사과": "사과", "cup": "컵"}) == ["사과"]


def test_mixed_words_and_overlapping_boxes_are_dropped():
    words = {"red box": "빨간 통", "blue cube": "파란 큐브"}
    got = main.clean(["red box", "red box", "red box blue cube", "blue cube", "red box"], [0.4, 0.5, 0.9, 0.6, 0.35],
                     [[10, 10, 110, 60], [12, 10, 112, 62], [0, 0, 50, 50], [30, 20, 50, 40], [600, 400, 700, 500]], words, (480, 640))
    assert [(w, s) for w, s, _ in got] == [("blue cube", 0.6), ("red box", 0.5), ("red box", 0.35)] and got[-1][2] == [600, 400, 640, 480]


def test_what_it_finds_goes_out_with_the_names_people_read(monkeypatch):
    p = plugin(monkeypatch)
    p.setup()
    p.loop()
    p.loop()                                                # 간격이 안 됐다 — 자기소개만 다시
    assert len(p.sent) == 1 and len(p.metas) == 2 and p.metas[0]["cams"] == {"words_top": "top"}
    name, d = p.sent[0]
    assert name == "words_top" and d["size"] == [640, 480] and d["publisher"] == "find-words" and d["ts"] == 1_700_000_000
    assert [(o["label"], o["bbox"]) for o in d["objects"]] == [("빨간 통", [343.0, 174.0, 600.0, 257.0]), ("파란 큐브", [474.0, 188.0, 522.0, 222.0])]
    assert p.shown == [("det_words_top", (480, 640, 3))] and p.said["found"] == "빨간 통 · 파란 큐브"


@pytest.mark.parametrize("config, why", [({"words": " \n"}, "찾을 말이 없습니다"), ({"words": "사과"}, "영어로")])
def test_it_says_why_it_cannot_start(monkeypatch, config, why):
    p = plugin(monkeypatch, **config)
    with pytest.raises(PluginStop):
        p.setup()
    assert why in p._stop_reason
