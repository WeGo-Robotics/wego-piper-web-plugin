"""main — 녹화가 어떻게 끝나도 요약이 나오고, 짝이 확실할 때만 지운 사본을 요청하는지 시험한다(게이트웨이·팔은 흉내)."""

import logging
import sys
import time
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import piper_plugin  # noqa: F401
except ImportError:
    sys.modules["piper_plugin"] = types.SimpleNamespace(Plugin=object, PluginStop=type("PluginStop", (Exception,), {}))
import main  # noqa: E402

HZ, N = 30, 300                     # 에피소드 하나 = 10초


class Resp:
    def __init__(self, body, status=200):
        self.body, self.status, self.ok, self.detail = body, status, status < 400, ""

    def json(self):
        return self.body


class Api:
    """데이터셋 u/ds 에는 이번 녹화 전에 찍은 에피소드 2개가 앞에 있다. others = 그 밖의 데이터셋 {이름: 에피소드 수}."""

    def __init__(self):
        self.status, self.scenario, self.saved, self.edits, self.lengths = {}, False, 0, [], {}
        self.had, self.rev, self.others = 2, 1, {}
        self.boom = set()             # 이 주소는 연결이 끊긴 것처럼 예외를 낸다

    def get(self, path, timeout_s=None):
        if path in self.boom:
            self.boom.discard(path)
            raise OSError("연결 끊김")
        if path == "/api/recording/status":
            return Resp(self.status)
        if path == "/api/recording/scenario":
            return Resp({"active": self.scenario})
        if path == "/api/datasets":
            return Resp([{"id": k, "total_episodes": v} for k, v in {**self.others, "u/ds": self.had + self.saved}.items()])
        if path == "/api/datasets/edit-status":
            return Resp({"state": "idle", "running": False, "log": []})
        n = self.had + self.saved
        if path == "/api/datasets/u/ds":
            return Resp({"fps": HZ, "rev": self.rev, "episodes": [{"episode_index": i, "length": self.lengths.get(i, N)} for i in range(n)]})
        if path == "/api/datasets/u/ds_clean" and self.edits:
            return Resp({"total_episodes": n - len(self.edits[0]["params"]["episode_indices"])})
        name = path.removeprefix("/api/datasets/")
        if name in self.others:
            return Resp({"fps": HZ, "rev": 1, "episodes": [{"episode_index": i, "length": N} for i in range(self.others[name])]})
        return Resp(None, 404)

    def post(self, path, json=None, timeout_s=None):
        if path.endswith("/edit"):
            self.edits.append(json)
        return Resp({})


@pytest.fixture
def plugin(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "live_arm_ifaces", lambda: ["can0"])
    return make(tmp_path, Api())


def make(tmp_path, api):
    m = main.Main.__new__(main.Main)
    m.config, m.arms, m.kv, m.api = {}, {}, {}, api
    m.env, m.log = types.SimpleNamespace(runtime_dir=str(tmp_path)), logging.getLogger("test")
    m.state, m.sleep = lambda **kv: m.kv.update(kv), lambda s: None
    m.setup()
    return m


def see(m, *seq, saved=None):
    """saved = 이 상태들이 끝났을 때 데이터셋에 늘어나 있는 에피소드 수(녹화가 끝나기 전에 저장은 끝나 있다)."""
    for i, (state, phase, ep) in enumerate(seq):
        if saved is not None and i == len(seq) - 1:
            m.api.saved, m.api.rev = saved, time.time_ns()       # 저장은 녹화가 끝나기 전에 끝난다
        m.api.status = {"state": state, "phase": phase, "current_episode": ep, "total_episodes": 5}
        m.poll_status()
        if m.recording:
            fill(m)


def fill(m, n=N):
    """팔 표본 n 개 — 처음 10초 안에 움직임이 끝나고, 그보다 길면 가만히 있다."""
    m.buf_t = [i / HZ for i in range(n)]
    m.buf = {"can0": [[min(max(i - 10, 0), 250) * 0.2] * 6 + [80 if i < 150 else 20] for i in range(n)]}


def clean(m):
    m.start_clean("u/ds")
    if m.worker:
        m.worker.join(5)
    return m.kv["clean"]


# 화면의 기본값: 첫 에피소드 전에 준비를 기다리며, 그동안 resetting 으로 보인다
WAIT_FIRST = [("idle", "idle", 0), ("running", "idle", 0), ("running", "resetting", 0)]
BEGIN = [("idle", "idle", 0), ("running", "idle", 0), ("running", "recording", 0), ("running", "resetting", 0), ("running", "recording", 1)]


@pytest.mark.parametrize("end", [
    [("idle", "recording", 1)],                                   # 마지막 에피소드까지 찍음 / 녹화 중 정지
    [("running", "resetting", 1), ("idle", "resetting", 1)],      # 리셋 시간에 정지
    [("running", "resetting", 1), ("running", "done", 1), ("idle", "done", 1)],
])
def test_clean_after_every_normal_end(plugin, end):
    see(plugin, *BEGIN, *end, saved=2)
    assert plugin.summary["n"] == 2 and not plugin.summary["no_clean"]
    plugin.toggle_mark(1)
    assert clean(plugin)["ok"] is True
    assert plugin.api.edits == [{"operation": "delete_episodes", "params": {"episode_indices": [3]}, "new_repo_id": "u/ds_clean"}]


def test_next_recording_does_not_mix_with_the_last(plugin):
    see(plugin, *BEGIN, ("running", "resetting", 1), ("idle", "resetting", 1))
    see(plugin, ("starting", "idle", 0), ("running", "recording", 0), ("idle", "recording", 0))
    assert [x["episode"] for x in plugin.session] == [0] and plugin.summary["n"] == 1


def test_finished_recording_is_dropped_when_started_mid_recording(plugin, tmp_path):
    see(plugin, *BEGIN, ("idle", "recording", 1))
    again = make(tmp_path, plugin.api)
    assert again.summary["n"] == 2                                # 다시 켜도 지난 요약은 남는다
    see(again, ("running", "recording", 2), ("idle", "recording", 2))
    assert [x["episode"] for x in again.session] == [2]


def refused(m):
    m.toggle_mark(0)
    assert clean(m)["ok"] is False and m.api.edits == []


@pytest.mark.parametrize("end", [[("error", "recording", 1)], [("running", "resetting", 1), ("error", "resetting", 1)]])
def test_no_clean_after_error(plugin, end):
    see(plugin, *BEGIN, *end)
    assert "오류" in plugin.summary["no_clean"]
    refused(plugin)


def test_no_clean_for_scenario_recording(plugin):
    plugin.api.scenario = True
    see(plugin, *BEGIN, ("idle", "recording", 1))
    assert "시나리오" in plugin.summary["no_clean"]
    refused(plugin)


def test_no_clean_when_stopped_right_after_rerecord(plugin):
    see(plugin, *BEGIN, ("running", "resetting", 1))
    plugin.on_command("rerecord", {})
    see(plugin, ("idle", "resetting", 1))
    assert plugin.summary["no_clean"] and plugin.summary["rerecorded"] == 1
    refused(plugin)


def test_no_clean_when_episodes_were_missed(plugin, tmp_path):
    see(plugin, *BEGIN)                                           # 에피소드 1 을 찍는 중에 플러그인을 껐다
    again = make(tmp_path, plugin.api)                            # 2 를 찍는 중에 다시 켰다
    see(again, ("running", "resetting", 2), ("running", "recording", 3), ("idle", "recording", 3))
    assert [x["episode"] for x in again.session] == [0, 3] and again.summary["no_clean"]
    refused(again)


def test_no_clean_when_recording_ended_while_plugin_was_off(plugin, tmp_path):
    see(plugin, *BEGIN)
    again = make(tmp_path, plugin.api)
    see(again, ("idle", "recording", 4))
    assert again.summary["no_clean"]
    refused(again)


def test_wait_first_recording_starts_a_new_session(plugin):
    see(plugin, *BEGIN, ("idle", "recording", 1), saved=2)
    see(plugin, *WAIT_FIRST, ("running", "recording", 0), ("idle", "recording", 0), saved=3)
    assert [x["episode"] for x in plugin.session] == [0] and not plugin.summary["no_clean"]


def test_cancel_before_the_first_episode_keeps_the_last_summary(plugin):
    see(plugin, *BEGIN, ("idle", "recording", 1), saved=2)
    see(plugin, *WAIT_FIRST, ("idle", "resetting", 0))
    plugin.toggle_mark(0)
    assert plugin.summary["n"] == 2 and clean(plugin)["ok"] is True


def test_no_clean_when_an_episode_was_not_saved(plugin):
    # Studio 의 [← 재녹화] 직후 정지했거나, 유닛으로 도는 녹화가 죽었다(state 는 idle) — 상태만으로는 정상 종료와 같다
    see(plugin, *BEGIN, ("running", "resetting", 1), ("idle", "resetting", 1), saved=1)
    assert "늘어난 데이터셋이 없습니다" in plugin.summary["no_clean"]
    refused(plugin)


def test_no_clean_when_the_dataset_changed_after_the_recording(plugin, tmp_path):
    see(plugin, *BEGIN, ("idle", "recording", 1), saved=2)
    again = make(tmp_path, plugin.api)                            # 점검을 끈 사이에 2개를 더 찍고 다시 켰다
    see(again, ("idle", "recording", 1), saved=4)
    again.toggle_mark(0)
    assert "바뀌었습니다" in clean(again)["text"] and again.api.edits == []


def test_clean_copy_never_becomes_a_candidate(plugin):
    see(plugin, *BEGIN, ("idle", "recording", 1), saved=2)
    plugin.toggle_mark(0)
    assert clean(plugin)["ok"] is True
    plugin.api.others = {"u/ds_clean": 2}
    see(plugin, ("idle", "recording", 1))
    assert plugin.totals["u/ds_clean"] == 2                       # 사본을 만든 뒤 수를 다시 읽었다
    assert list(plugin.summary["datasets"]) == ["u/ds"]
    plugin.start_clean("u/ds_clean")
    assert plugin.kv["clean"]["ok"] is False and len(plugin.api.edits) == 1


def test_no_clean_when_started_mid_recording(plugin, tmp_path):
    see(plugin, ("running", "recording", 0), ("idle", "recording", 0), saved=1)
    assert "시작하기 전" in plugin.summary["no_clean"]
    refused(plugin)


def test_no_clean_when_another_recording_replaced_the_unfinished_one(plugin, tmp_path):
    # 리셋 중에 점검과 녹화가 같이 죽고(0 은 저장 안 됨), 새 녹화의 리셋 중에 점검을 다시 켰다 — 번호도 수도 맞아 보인다
    see(plugin, *BEGIN[:4])
    again = make(tmp_path, plugin.api)
    see(again, ("running", "resetting", 0), ("running", "recording", 1), ("idle", "recording", 1), saved=2)
    assert [x["episode"] for x in again.session] == [0, 1] and again.summary["no_clean"]
    refused(again)


def test_no_clean_without_arm_values(plugin, monkeypatch):
    monkeypatch.setattr(main, "live_arm_ifaces", lambda: [])
    plugin.api.saved = 0
    for state, phase, ep in [*BEGIN, ("idle", "recording", 1)]:
        plugin.api.status = {"state": state, "phase": phase, "current_episode": ep}
        plugin.poll_status()
    assert "팔 값" in plugin.summary["no_clean"]
    refused(plugin)


def test_last_episode_includes_saving_time(plugin):
    # 마지막 에피소드는 프로세스가 내려갈 때까지 recording 으로 보인다 — 10초를 찍고 마무리에 7초가 더 걸렸다
    see(plugin, *BEGIN)
    fill(plugin, N + 7 * HZ)
    see(plugin, ("idle", "recording", 1), saved=2)
    assert "tail_idle" not in plugin.session[-1]["codes"] and "저장 시간 포함" in plugin.kv["page_card"]["note"]
    plugin.toggle_mark(1)
    assert clean(plugin)["ok"] is True


@pytest.mark.parametrize("length, ok", [(N, True), (int(N * 0.8), True), (int(N * 0.5), False), (N * 2, False)])
def test_length_check(plugin, length, ok):
    see(plugin, *BEGIN, ("idle", "recording", 1), saved=2)
    plugin.api.lengths = {2: length}
    plugin.toggle_mark(0)
    assert clean(plugin)["ok"] is ok and bool(plugin.api.edits) is ok


def test_waits_for_the_hub_upload(plugin):
    see(plugin, *BEGIN, ("running", "uploading", 1), saved=2)
    plugin.toggle_mark(0)
    assert plugin.summary["datasets"] is None and "업로드" in clean(plugin)["text"]
    see(plugin, ("idle", "uploading", 1))
    assert clean(plugin)["ok"] is True


def test_network_errors_do_not_lose_the_summary_or_the_copy(plugin, monkeypatch):
    see(plugin, *BEGIN)
    plugin.api.boom = {"/api/datasets", "/api/datasets/edit-status"}
    see(plugin, ("idle", "recording", 1), saved=2)
    assert plugin.summary["n"] == 2 and plugin.summary["datasets"] is None
    plugin.next_totals = 0.0                                        # 10초가 지났다
    see(plugin, ("idle", "recording", 1))
    plugin.toggle_mark(0)
    assert clean(plugin)["ok"] is True


def test_scenario_check_failure_refuses(plugin):
    see(plugin, *BEGIN)
    plugin.api.boom = {"/api/recording/scenario"}
    see(plugin, ("idle", "recording", 1), saved=2)
    assert plugin.summary["n"] == 2 and "확인하지 못했습니다" in plugin.summary["no_clean"]


def test_mark_any_episode_of_this_recording(plugin):
    see(plugin, *BEGIN, ("running", "resetting", 1), ("running", "recording", 2), ("idle", "recording", 2), saved=3)
    plugin.on_command("mark", {"episode": 0})
    assert [x["episode"] for x in plugin.kv["marked"]] == [0]
    assert [h["episode"] for h in plugin.kv["history"] if h.get("marked")] == [0]
    assert plugin.kv["counts"]["사용 가능"] == 3
    see(plugin, *BEGIN[1:3])                                      # 새 녹화가 시작되면 지난 기록·카드를 바로 비운다
    assert plugin.kv["history"] == [] and plugin.kv["page_card"] is None


@pytest.mark.parametrize("datasets", [None, ["u/ds"]])
def test_no_clean_after_a_restart_before_the_list_was_read(plugin, tmp_path, datasets):
    # 허브 업로드 중에 점검을 껐다 켰거나(None), 예전 판이 남긴 기록(이름 목록)이다
    see(plugin, *BEGIN, ("running", "uploading", 1), saved=2)
    plugin.summary["datasets"] = datasets
    plugin.save_session()
    again = make(tmp_path, plugin.api)
    see(again, ("idle", "uploading", 1))
    assert again.summary["datasets"] == {} and "시작하기 전" in again.summary["no_clean"]
    refused(again)


def test_copies_made_between_recordings_are_not_candidates(plugin):
    # 2개를 찍고 같은 수의 사본을 만든 뒤 새 데이터셋에 2개를 찍었다 — 사본의 rev 는 녹화를 시작하기 전이다
    plugin.api.had = 0
    see(plugin, BEGIN[0])
    plugin.api.others = {"u/ds_trim": 2}
    see(plugin, *BEGIN[1:], ("idle", "recording", 1), saved=2)
    assert list(plugin.summary["datasets"]) == ["u/ds"]


@pytest.mark.parametrize("had", [0, 1])
def test_no_clean_when_edited_between_recordings(plugin, had):
    # 2개를 찍고, Studio 에서 하나를 지우거나(원본을 고치고 2개짜리 _old 백업이 남는다) 모두 지운 뒤, 같은 이름으로 2개를 찍었다
    plugin.api.had = 0
    see(plugin, *BEGIN, ("idle", "recording", 1), saved=2)
    plugin.api.had, plugin.api.saved, plugin.api.others = had, 0, {"u/ds_old": 2}
    see(plugin, *BEGIN[1:], ("idle", "recording", 1), saved=2)
    assert plugin.summary["datasets"] == {} and "편집" in plugin.summary["no_clean"]
    refused(plugin)


def test_restart_after_an_edit_makes_it_possible_again(plugin, tmp_path):
    see(plugin, *BEGIN, ("idle", "recording", 1), saved=2)
    plugin.api.had, plugin.api.saved, plugin.api.others = 1, 0, {"u/ds_old": 2}
    again = make(tmp_path, plugin.api)
    see(again, *BEGIN, ("idle", "recording", 1), saved=2)
    again.toggle_mark(0)
    assert clean(again)["ok"] is True and again.api.edits[0]["params"] == {"episode_indices": [1]}


def test_no_clean_when_the_dataset_was_replaced_with_the_same_count(plugin, tmp_path):
    see(plugin, *BEGIN, ("idle", "recording", 1), saved=2)
    again = make(tmp_path, plugin.api)                            # 점검을 끈 사이에 지우고 같은 이름으로 같은 수만큼 찍었다
    plugin.api.rev += 1
    see(again, ("idle", "recording", 1))
    again.toggle_mark(0)
    assert "바뀌었습니다" in clean(again)["text"] and again.api.edits == []


def test_no_clean_when_the_list_failed_before_the_recording(plugin):
    plugin.api.boom = {"/api/datasets"}
    see(plugin, *BEGIN, ("idle", "recording", 1), saved=2)
    assert "시작하기 전" in plugin.summary["no_clean"]
    refused(plugin)


def test_no_dataset_request_while_a_recording_runs(plugin):
    asked, old = [], plugin.api.get
    plugin.api.get = lambda p, timeout_s=None: (asked.append(plugin.api.status["state"]) if p.startswith("/api/datasets") else None, old(p))[1]
    see(plugin, *WAIT_FIRST, *BEGIN[2:], ("running", "uploading", 1), ("stopping", "uploading", 1), ("idle", "uploading", 1), saved=2)
    assert asked == ["idle"] * 3 and list(plugin.summary["datasets"]) == ["u/ds"]      # 켤 때 목록, 끝난 뒤 목록·상세


def test_clean_is_not_started_while_the_next_recording_prepares(plugin):
    see(plugin, *BEGIN, ("idle", "recording", 1), saved=2)
    plugin.toggle_mark(0)
    see(plugin, ("starting", "idle", 0))
    assert "녹화 중" in clean(plugin)["text"] and plugin.api.edits == []
