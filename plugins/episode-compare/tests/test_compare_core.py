import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_core import NotReady, build_items, guess_source  # noqa: E402

CAM = "observation.images.top"


def ep(i, length, t0, t1, chunk=0, file=0):
    return {"episode_index": i, "length": length,
            f"videos/{CAM}/chunk_index": chunk, f"videos/{CAM}/file_index": file,
            f"videos/{CAM}/from_timestamp": t0, f"videos/{CAM}/to_timestamp": t1}


def ds(episodes, trim=None, fps=10):
    return {"fps": fps, "features": {CAM: {"dtype": "video"}, "action": {"dtype": "float32"}},
            "episodes": episodes, "trim": trim}


SRC = ds([ep(0, 100, 0.0, 10.0), ep(1, 50, 10.0, 15.0)])


def test_cuts_come_from_the_trim_record_when_there_is_one():
    dst = ds([ep(0, 70, 2.0, 9.0), ep(1, 50, 10.0, 15.0)],
             trim={"source": "a/b", "episodes": {"0": {"lead_cut": 20, "tail_cut": 10}}})
    items = build_items("a/b", "a/b_trim", SRC, dst)
    assert [(x["episode"], x["lead_cut_s"], x["tail_cut_s"], x["skipped"]) for x in items] == [
        (0, 2.0, 1.0, ""), (1, 0.0, 0.0, "자른 곳 없음")]
    c = items[0]["cams"][0]
    assert c["name"] == "top" and c["src"] == f"/api/datasets/a/b/videos/{CAM}/0/0"
    assert (c["a0"], c["a1"], c["b0"], c["b1"]) == (0.0, 10.0, 2.0, 9.0)


def test_cuts_are_counted_from_the_episode_tables_without_a_trim_record():
    dst = ds([ep(0, 70, 2.0, 9.0)])
    (item,) = build_items("a/b", "a/b_trim", SRC, dst)
    assert (item["lead_cut_s"], item["tail_cut_s"], item["before_s"], item["after_s"]) == (2.0, 1.0, 10.0, 7.0)


def test_source_comes_from_the_trim_record_then_the_name():
    assert guess_source("a/b_trim", {"trim": {"source": "x/y"}}) == "x/y"
    assert guess_source("a/b_trim", {"trim": None}) == "a/b"
    assert guess_source("a/b_clean", {}) == ""


def test_no_shared_camera_is_a_clear_message():
    with pytest.raises(NotReady, match="같은 카메라"):
        build_items("a/b", "c/d", SRC, {"fps": 10, "features": {}, "episodes": []})


def test_rows_with_missing_video_columns_are_skipped_not_crashing():
    dst = ds([{"episode_index": 0, "length": 70}, ep(1, 50, 10.0, 15.0)])
    assert [x["episode"] for x in build_items("a/b", "a/b_trim", SRC, dst)] == [1]
