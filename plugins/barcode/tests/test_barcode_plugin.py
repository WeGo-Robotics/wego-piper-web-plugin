"""번들 `barcode` 플러그인 — 읽은 코드가 검출 계약 모양으로 나간다.

페이로드 쪽은 디코더 없이 돈다. 실제 디코딩 왕복은 zxing-cpp 가 깔린 곳에서만 돈다(플러그인 venv 의 의존).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from piper_plugin import Env, PluginStop

PLUGIN = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("barcode_main", PLUGIN / "main.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bundled_manifest_is_valid_and_needs_its_venv():
    from piper_plugin.manifest import load_manifest

    m = load_manifest(PLUGIN)
    assert m.name == "barcode"
    assert m.python == "venv" and (PLUGIN / "requirements.txt").is_file()
    assert m.outputs.detections == ["barcode"] and m.outputs.previews == ["det_barcode"]


def test_codes_payload_is_the_detection_contract():
    mod = _load()
    codes = [
        {"text": "PIPER-0042", "format": "Code 128", "corners": [[10, 20], [110, 22], [108, 60], [9, 58]]},
        {"text": "https://x.y", "format": "QR Code", "corners": [[200, 10], [260, 10], [260, 70], [200, 70]]},
    ]
    p = mod.codes_payload("barcode", 7, 1_000_000_000, (480, 640), codes, det_seq=3, publisher="barcode")
    by = {o["label"]: o for o in p["objects"]}
    assert by["PIPER-0042"]["bbox"] == [9.0, 20.0, 110.0, 60.0] and by["PIPER-0042"]["format"] == "Code 128"
    assert by["https://x.y"]["format"] == "QR Code" and all(o["conf"] == 1.0 for o in p["objects"])
    assert p["size"] == [640, 480] and p["frame_seq"] == 7 and p["det_seq"] == 3 and p["model"] == "zxing-cpp"
    assert "PIPER-0042" in p["text"]


def test_codebook_remembers_codes_and_names_across_restarts(tmp_path):
    """읽으면 장부에 올라오고, 사람은 이름만 적는다 — 껐다 켜도 남는다."""
    mod = _load()
    path = tmp_path / "rt" / "codes.json"
    book = mod.CodeBook(path)
    assert book.observe("8809654340232", "EAN-13", now=100.0) is True       # 처음 본 코드
    assert book.observe("8809654340232", "EAN-13", now=105.0) is False
    assert book.names() == {} and book.rows()[0]["count"] == 2              # 이름 전에는 label 을 안 바꾼다
    assert book.rename("8809654340232", "  과자A ") and book.name_of("8809654340232") == "과자A"
    assert book.rename("없는코드", "x") is False
    again = mod.CodeBook(path)                                               # 다시 켜기
    assert again.names() == {"8809654340232": "과자A"}
    book.observe("2222222222222", "EAN-13", now=200.0)
    assert [r["code"] for r in book.rows()] == ["2222222222222", "8809654340232"], "최근에 읽은 것이 위"
    assert book.delete("2222222222222") and not book.delete("2222222222222")


def test_codebook_prunes_unnamed_junk_first_and_survives_a_broken_file(tmp_path):
    mod = _load()
    book = mod.CodeBook(tmp_path / "c.json")
    book.observe("keep", "EAN-13", now=1.0)
    book.rename("keep", "이름 있는 것")
    for i in range(mod.CodeBook.MAX + 5):
        book.observe(f"junk{i}", "EAN-13", now=10.0 + i)
    assert len(book.rows()) == mod.CodeBook.MAX + 1 and book.name_of("keep") == "이름 있는 것", "이름 있는 줄은 안 버린다"
    (tmp_path / "bad.json").write_text("{깨짐")
    assert mod.CodeBook(tmp_path / "bad.json").rows() == []


def test_a_new_code_can_be_named_even_when_the_book_is_full_of_names(tmp_path):
    mod = _load()
    book = mod.CodeBook(tmp_path / "c.json")
    for i in range(mod.CodeBook.MAX):
        book.observe(f"n{i}", "EAN-13", now=float(i))
        book.rename(f"n{i}", "이름")
    book.observe("new", "EAN-13", now=-1.0)                                  # 시계가 뒤로 가도
    assert book.rename("new", "새 물품") and book.name_of("n0") == "이름"


@pytest.mark.parametrize("text", ["{깨짐", "[1]", '{"1": null, "2": {"name": "둘", "last_seen": 1}}'])
def test_an_unreadable_book_is_set_aside_not_overwritten(tmp_path, text):
    """⚠ 빈 장부로 시작해 다음 저장이 원본을 덮으면 사람이 적은 이름이 모두 사라진다."""
    mod = _load()
    path = tmp_path / "c.json"
    path.write_text(text, encoding="utf-8")
    book = mod.CodeBook(path)
    book.observe("z", "EAN-13", now=2.0)
    kept = list(tmp_path.glob("c.json.bad-*"))
    assert len(kept) == 1 and kept[0].read_text(encoding="utf-8") == text and kept[0].name in book.problem
    assert mod.CodeBook(path).name_of("2") == ("둘" if "둘" in text else ""), "읽은 줄은 살린다"


def test_a_row_with_missing_keys_does_not_stop_the_plugin(tmp_path):
    mod = _load()
    (tmp_path / "c.json").write_text('{"1": {"name": "하나"}}', encoding="utf-8")
    book = mod.CodeBook(tmp_path / "c.json")
    assert book.rows()[0]["name"] == "하나" and not book.problem


def test_two_codes_with_the_same_name_keep_their_own_code():
    """이름을 열쇠로 되찾으면 같은 이름을 붙인 두 코드가 한 코드로 뭉갠다."""
    mod = _load()
    codes = [{"text": "111", "format": "EAN-13", "corners": [[0, 0], [10, 0], [10, 10], [0, 10]]},
             {"text": "222", "format": "QR Code", "corners": [[50, 0], [90, 0], [90, 40], [50, 40]]}]
    p = mod.codes_payload("barcode", 1, 0, (480, 640), codes, names={"111": "과자", "222": "과자"})
    assert [(o["label"], o["code"], o["format"], o["bbox"][0]) for o in p["objects"]] == [
        ("과자", "222", "QR Code", 50.0), ("과자", "111", "EAN-13", 0.0)]
    assert p["text"].count("과자") == 2


def test_the_page_never_opens_a_blocking_dialog():
    """⚠ 새 창의 `confirm` 은 메인 창의 heartbeat 타이머까지 세운다 — 2초를 넘기면 돌던 추론이 SIGKILL 된다."""
    import re

    assert not re.search(r"\b(confirm|alert|prompt)\s*\(", _load().PAGE)


def test_the_page_lists_and_renames_codes(tmp_path):
    from fastapi.testclient import TestClient

    mod = _load()
    book = mod.CodeBook(tmp_path / "c.json")
    book.observe("https://x.y/a", "QR Code", now=1.0)                        # 코드에 `/` 가 있어도 된다
    client = TestClient(mod.build_app(book))
    assert "바코드 물품 등록" in client.get("/").text
    assert client.get("/api/codes").json()["rows"][0]["code"] == "https://x.y/a"
    assert client.post("/api/codes/rename", json={"code": "https://x.y/a", "name": "상자"}).status_code == 200
    assert book.names() == {"https://x.y/a": "상자"}
    assert client.post("/api/codes/rename", json={"code": "nope", "name": "x"}).status_code == 404
    assert client.post("/api/codes/delete", json={"code": "https://x.y/a"}).json() == {"ok": True}


def test_reset_counts_zeroes_counts_but_keeps_names(tmp_path):
    from fastapi.testclient import TestClient

    mod = _load()
    path = tmp_path / "c.json"
    book = mod.CodeBook(path)
    for _ in range(3):
        book.observe("ITEM-01", "QR Code", now=1.0)
    book.observe("ITEM-02", "QR Code", now=2.0)
    book.rename("ITEM-01", "사과")
    res = TestClient(mod.build_app(book)).post("/api/codes/reset_counts", json={}).json()
    assert res == {"ok": True, "changed": 2}
    rows = {r["code"]: r for r in book.rows()}
    assert rows["ITEM-01"]["count"] == 0 and rows["ITEM-01"]["name"] == "사과" and rows["ITEM-02"]["count"] == 0
    assert mod.CodeBook(path).rows()[0]["count"] == 0                       # 저장돼 다시 켜도 0
    assert book.reset_counts() == 0


def test_the_page_script_is_valid_javascript(tmp_path):
    """⚠ 파이썬 문자열 안의 `\\n` 이 진짜 줄바꿈이 되어 스크립트 전체가 문법 오류였다 — 화면이 목록 없이 빈 채로 떴다.
    서버 쪽 시험(TestClient)은 스크립트를 실행하지 않으므로 여기서 문법을 따로 본다."""
    import re
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("node 가 없다")
    js = re.search(r"<script>(.*)</script>", _load().PAGE.replace("__PREFIX__", '"/p"'), re.S).group(1)
    f = tmp_path / "page.js"
    f.write_text(js)
    r = subprocess.run([node, "--check", str(f)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_a_registered_code_is_published_under_its_name():
    """이름 표에 있으면 label 이 이름이고 읽은 글자는 code 에 남는다. 없으면 이전과 같다."""
    mod = _load()
    codes = [
        {"text": "8809654340232", "format": "EAN-13", "corners": [[10, 20], [110, 22], [108, 60], [9, 58]]},
        {"text": "1111111111116", "format": "EAN-13", "corners": [[200, 10], [260, 10], [260, 70], [200, 70]]},
    ]
    p = mod.codes_payload("barcode", 1, 0, (480, 640), codes, names={"8809654340232": "과자A"})
    by = {o["code"]: o for o in p["objects"]}
    assert by["8809654340232"]["label"] == "과자A" and by["8809654340232"]["format"] == "EAN-13"
    assert by["1111111111116"]["label"] == "1111111111116", "표에 없는 번호는 번호 그대로"
    assert "과자A" in p["text"]
    plain = mod.codes_payload("barcode", 1, 0, (480, 640), codes)
    assert {o["label"] for o in plain["objects"]} == {"8809654340232", "1111111111116"}


def test_empty_frame_still_publishes_an_empty_detection():
    """코드가 사라졌다는 것도 소식이다 — 소비자가 낡은 '보임' 을 붙잡지 않는다."""
    p = _load().codes_payload("barcode", 1, 0, (480, 640), [])
    assert p["objects"] == [] and "검출 없음" in p["text"]


def test_setup_stops_in_plain_words_without_the_decoder(tmp_path):
    mod = _load()
    mod.zxingcpp = None
    p = mod.Barcode(Env(name="barcode", dir=tmp_path, runtime_dir=tmp_path / "rt", cameras={"watch": "top"},
                        config={"formats": "", "fps": 5, "repeat_s": 3, "preview": False}))
    with pytest.raises(PluginStop):
        p.setup()
    assert "의존 설치" in p._stop_reason


def test_read_codes_round_trip_and_format_filter():
    zxingcpp = pytest.importorskip("zxingcpp")
    import numpy as np

    mod = _load()
    frame = np.full((300, 700), 255, np.uint8)
    for fmt, text, x in ((zxingcpp.BarcodeFormat.Code128, "PIPER-0042", 20), (zxingcpp.BarcodeFormat.QRCode, "LOT-7", 520)):
        img = np.array(zxingcpp.create_barcode(text, fmt).to_image(scale=3, add_quiet_zones=True))
        frame[40:40 + img.shape[0], x:x + img.shape[1]] = img
    assert {c["text"] for c in mod.read_codes(frame)} == {"PIPER-0042", "LOT-7"}
    only_qr = mod.read_codes(frame, zxingcpp.barcode_formats_from_str("QRCode"))
    assert [c["text"] for c in only_qr] == ["LOT-7"] and len(only_qr[0]["corners"]) == 4


def test_append_read_adds_one_json_line_per_read_and_survives_a_bad_path(tmp_path):
    import json

    mod = _load()
    f = tmp_path / "rt" / "reads.jsonl"
    assert mod.append_read(f, "ITEM-01", "QR Code", "빨간색 큐브", 12, now=1_797_398_348.47)
    assert mod.append_read(f, "ITEM-02", "QR Code", "", 30, now=1_797_398_355.0)
    rows = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()]
    assert [r["code"] for r in rows] == ["ITEM-01", "ITEM-02"]
    assert rows[0]["t"] == 1_797_398_348.47 and rows[0]["iso"].endswith("Z") and rows[0]["name"] == "빨간색 큐브"
    assert mod.append_read(None, "X", "QR Code", "", 1) is False
    blocker = tmp_path / "file"
    blocker.write_text("x")
    assert mod.append_read(blocker / "sub" / "reads.jsonl", "X", "QR Code", "", 1) is False


def test_history_option_is_in_the_manifest_and_off_by_default():
    import yaml

    cfg = {c["key"]: c for c in yaml.safe_load((PLUGIN / "plugin.yaml").read_text(encoding="utf-8"))["config"]}
    assert cfg["history"]["kind"] == "bool" and cfg["history"]["default"] is False


def test_save_frame_names_the_file_after_its_time_and_never_raises(tmp_path):
    import numpy as np

    mod = _load()
    img = np.zeros((48, 64, 3), dtype=np.uint8)
    d = tmp_path / "rec"
    assert mod.save_frame(d, img, now=1_797_398_348.47)
    assert [p.name for p in d.iterdir()] == ["1797398348470.jpg"]
    assert (d / "1797398348470.jpg").stat().st_size > 0
    assert mod.save_frame(None, img) is False
    blocker = tmp_path / "file"
    blocker.write_text("x")
    assert mod.save_frame(blocker / "sub", img) is False


def test_record_option_is_in_the_manifest_and_off_by_default():
    import yaml

    cfg = {c["key"]: c for c in yaml.safe_load((PLUGIN / "plugin.yaml").read_text(encoding="utf-8"))["config"]}
    assert cfg["record"]["kind"] == "bool" and cfg["record"]["default"] is False


def test_region_keeps_only_codes_whose_center_is_inside(tmp_path):
    mod = _load()
    shape = (100, 200)                                                       # 높이 100, 폭 200
    left = [[10, 10], [30, 10], [30, 30], [10, 30]]                           # 가운데 (20, 20) → 비율 (0.1, 0.2)
    right = [[150, 60], [170, 60], [170, 80], [150, 80]]                      # 가운데 (160, 70) → 비율 (0.8, 0.7)
    assert mod.in_box(left, shape, None) and mod.in_box(right, shape, None)   # 영역이 없으면 전부 읽는다
    box = [0.6, 0.5, 1.0, 1.0]
    assert not mod.in_box(left, shape, box) and mod.in_box(right, shape, box)

    path = tmp_path / "region.json"
    r = mod.Region(path)
    assert r.get() is None
    assert r.set([1.2, 0.9, 0.5, -0.1]) == [0.5, 0.0, 1.0, 0.9]               # 0~1 로 자르고 순서를 맞춘다
    assert mod.Region(path).get() == [0.5, 0.0, 1.0, 0.9]                     # 다시 켜도 남는다
    with pytest.raises(ValueError):
        r.set([0.5, 0.5, 0.51, 0.9])                                          # 점만 한 네모는 안 받는다
    with pytest.raises(ValueError):
        r.set([float("nan"), 0, 1, 1])
    r.clear()
    assert mod.Region(path).get() is None


def test_a_broken_region_file_falls_back_to_the_whole_frame(tmp_path):
    mod = _load()
    path = tmp_path / "region.json"
    path.write_text("{not json")
    r = mod.Region(path)
    assert r.get() is None and r.problem


def test_the_page_draws_and_clears_the_region_and_serves_the_frame(tmp_path):
    import numpy as np
    from fastapi.testclient import TestClient

    mod = _load()
    region, latest, seen = mod.Region(tmp_path / "region.json"), mod.LatestFrame(), []
    client = TestClient(mod.build_app(mod.CodeBook(None), region, latest, on_region=seen.append))
    assert "인식 영역" in client.get("/").text
    assert client.get("/api/frame.jpg").status_code == 404                    # 아직 프레임이 없다
    latest.put(np.zeros((1080, 1920, 3), dtype=np.uint8))
    r = client.get("/api/frame.jpg")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg" and r.content[:2] == b"\xff\xd8"
    assert client.post("/api/region", json={"x0": 0.6, "y0": 0.5, "x1": 0.2, "y1": 0.9}).json() == {"box": [0.2, 0.5, 0.6, 0.9]}
    assert client.get("/api/region").json() == {"box": [0.2, 0.5, 0.6, 0.9]}
    assert client.post("/api/region", json={"x0": 0.5, "y0": 0.5, "x1": 0.5, "y1": 0.5}).status_code == 400
    assert client.post("/api/region/clear", json={}).json() == {"box": None}
    assert seen == [[0.2, 0.5, 0.6, 0.9], None]


def test_draw_marks_ignored_codes_and_the_region_without_touching_the_frame():
    import numpy as np

    mod = _load()
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    code = {"text": "A", "format": "QRCode", "corners": [[150, 60], [170, 60], [170, 80], [150, 80]]}
    out = mod.draw(frame, [], [code], [0.0, 0.0, 0.5, 0.5])
    assert frame.sum() == 0 and out.sum() > 0
    assert tuple(out[60, 160]) == (140, 140, 140)                             # 무시한 코드는 회색 테두리
