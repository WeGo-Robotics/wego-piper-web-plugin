"""dataset_api — Studio 응답을 계산용으로 바꾸는 부분 시험 (네트워크 없음)."""

import io
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset_api import image_cams, state_action, video_refs  # noqa: E402


def bundle(csv_text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("README.md", "x")
        z.writestr("state_action.csv", csv_text)
    return buf.getvalue()


def test_state_action_reads_columns_in_frame_order():
    text = ("frame_index,timestamp,phase,state.j1,state.j2,action.j1,action.j2\n"
            "1,0.0667,,1.5,2,3,4\n"
            "0,0.0,,0.5,1,2,3\n")
    st, ac = state_action(bundle(text))
    assert st.tolist() == [[0.5, 1.0], [1.5, 2.0]]
    assert ac.tolist() == [[2.0, 3.0], [3.0, 4.0]]


def test_state_action_refuses_missing_csv_or_columns():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("README.md", "x")
    with pytest.raises(ValueError):
        state_action(buf.getvalue())
    with pytest.raises(ValueError):
        state_action(bundle("frame_index,timestamp,phase\n0,0,\n"))


def test_video_refs_and_image_cams():
    detail = {
        "features": {"observation.images.top": {"dtype": "video"}, "observation.state": {"dtype": "float32"},
                     "observation.images.wrist": {"dtype": "video"}},
        "episodes": [{"episode_index": 3, "videos/observation.images.top/chunk_index": 0,
                      "videos/observation.images.top/file_index": 1, "videos/observation.images.top/from_timestamp": 12.5,
                      "videos/observation.images.wrist/chunk_index": 0, "videos/observation.images.wrist/file_index": 2,
                      "videos/observation.images.wrist/from_timestamp": 4.0}],
    }
    refs = video_refs("me/apple", detail)
    assert refs[3][0] == {"name": "top", "url": "/api/datasets/me/apple/videos/observation.images.top/0/1", "t0": 12.5}
    assert refs[3][1]["t0"] == 4.0
    assert image_cams(detail) == ["top", "wrist"]
