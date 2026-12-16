"""Tests for polo.judge. The Ollama call is replaced, so no network is needed."""

import base64
import io
import json
from datetime import datetime, timedelta

import httpx
import pytest
from PIL import Image

from polo import core, db, judge

T0 = datetime(2026, 12, 7, 22, 3, 27).astimezone()


def make_event(folder, n=40, size=(64, 48)):
    """An event folder with real (tiny) JPEG frames, 0.5 s apart."""
    folder.mkdir(parents=True)
    frames = []
    for i in range(n):
        Image.new("RGB", size, (i * 5 % 256, 90, 90)).save(folder / f"f_{i:04d}.jpg", "JPEG")
        frames.append({"file": f"f_{i:04d}.jpg", "score": 0.02,
                       "time": (T0 + timedelta(seconds=i * 0.5)).isoformat(timespec="milliseconds")})
    (folder / "event.json").write_text(json.dumps({
        "start": frames[0]["time"], "end": frames[-1]["time"], "closed_by": "quiet",
        "peak_score": 0.02, "frames": frames}))
    return folder


def reply(content, thinking=None, **extra):
    message = {"role": "assistant", "content": content if isinstance(content, str) else json.dumps(content)}
    if thinking is not None:
        message["thinking"] = thinking
    return {"model": "m", "message": message, "done": True, "done_reason": "stop", **extra}


class FakeOllama:
    """Stands in for judge.call_ollama. `answers` are used in turn (the last
    one repeats); an Exception among them is raised instead of returned."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.bodies = []

    def __call__(self, ollama_url, body, timeout_s):
        self.bodies.append(body)
        answer = self.answers[min(len(self.bodies), len(self.answers)) - 1]
        if isinstance(answer, Exception):
            raise answer
        return answer(body) if callable(answer) else answer


@pytest.fixture
def ollama(monkeypatch):
    def install(*answers):
        fake = FakeOllama(*answers)
        monkeypatch.setattr(judge, "call_ollama", fake)
        return fake
    return install


@pytest.fixture
def event(tmp_path):
    return make_event(tmp_path / "events" / "2026-12-07" / "220327")


def frame_answer(label, confidence=0.9, note="a note"):
    return reply({"note": note, "label": label, "confidence": confidence})


# -- the strategies ----------------------------------------------------------

def test_prompts_are_the_documented_four_and_default_is_one_of_them():
    assert set(judge.PROMPTS) == {"frame-short-v1", "frame-detailed-v1",
                                  "seq-short-v1", "seq-detailed-v1"}
    assert judge.DEFAULT_PROMPT in judge.PROMPTS
    for pid, strategy in judge.PROMPTS.items():
        assert strategy.id == pid
        text = strategy.prompt(8, 20.0)
        for label in core.LABELS:
            assert label in text  # the model is told every label it may be forced into
        assert '"label"' in text and '"confidence"' in text


def test_sequence_prompt_names_every_frame_key():
    text = judge.PROMPTS["seq-short-v1"].prompt(3, 12.0)
    assert '"frames": {"1": {"sees": ' in text and '... "3": {"sees": ' in text
    assert "3 photos" in text and "12 seconds long" in text and "about 4.0 seconds apart" in text


def test_unknown_prompt_id_is_a_callers_mistake(event):
    with pytest.raises(ValueError):
        judge.judge_event(event, model="m", prompt_id="nope")


def test_pick_frames_spreads_evenly():
    frames = [{"file": f"f_{i:04d}.jpg", "t": i * 0.5} for i in range(40)]
    middles = [f"f_{i:04d}.jpg" for i in (2, 7, 12, 17, 22, 27, 32, 37)]
    assert [f["file"] for f in judge.pick_frames(frames)] == middles
    assert [f["file"] for f in judge.pick_frames(frames, [None] * 40)] == middles
    assert [f["file"] for f in judge.pick_frames(frames, [0.171, 0.174] * 20)] == middles  # level
    assert [f["file"] for f in judge.pick_frames(frames, [0.2] * 3)] == middles  # not one per frame
    assert judge.pick_frames(frames[:5]) == frames[:5]
    assert len(judge.pick_frames(frames, n=3)) == 3


def test_pick_frames_takes_the_busiest_frame_of_each_part():
    frames = [{"file": f"f_{i:04d}.jpg", "t": i * 0.5} for i in range(40)]
    scores = [0.0] * 40
    scores[0] = 0.44      # a short visit at the very start, before the first middle frame
    scores[13] = scores[14] = 0.30   # a tie goes to the one nearer the middle (12)
    scores[39] = 0.05
    picked = [int(f["file"][2:6]) for f in judge.pick_frames(frames, scores)]
    assert picked == [0, 7, 13, 17, 22, 27, 32, 39]
    assert picked == sorted(picked)


# -- one call per frame ------------------------------------------------------

def test_per_frame_good_replies(event, ollama):
    labels = ["no_cat", "sniffing", "drinking", "drinking", "drinking", "sniffing", "other", "no_cat"]
    fake = ollama(*[frame_answer(l, 0.8 if l == "drinking" else 0.5, f"sees {l}") for l in labels])
    v = judge.judge_event(event, model="qwen3.5:4b", prompt_id="frame-short-v1")

    assert v.error is None
    assert (v.model, v.prompt_id, v.thinking) == ("qwen3.5:4b", "frame-short-v1", False)
    assert v.label == "drinking"
    assert v.confidence == pytest.approx(0.8)
    assert v.note.startswith("3 of 8 frames drinking. sees drinking")
    assert v.frames_used == [f"f_{i:04d}.jpg" for i in (2, 7, 12, 17, 22, 27, 32, 37)]
    assert [f["label"] for f in v.frame_labels] == labels
    assert v.frame_labels[2] == {"file": "f_0012.jpg", "t": 6.0, "label": "drinking",
                                 "confidence": 0.8, "note": "sees drinking"}
    # Frames at 6.0, 8.5 and 11.0 s are drinking; their neighbours are at 3.5 and 13.5 s.
    assert (v.drink_start_s, v.drink_end_s) == (4.75, 12.25)
    assert v.latency_ms >= 0
    assert len(fake.bodies) == 8


def test_request_shape(event, ollama):
    fake = ollama(frame_answer("no_cat"))
    judge.judge_event(event, model="qwen3.5:2b", prompt_id="frame-detailed-v1", thinking=True)
    body = fake.bodies[0]
    assert body["model"] == "qwen3.5:2b"
    assert body["stream"] is False
    assert body["think"] is True  # always sent: leaving it out means "on" for these models
    assert body["format"]["properties"]["label"]["enum"] == list(core.LABELS)
    assert body["options"]["temperature"] == 0
    assert body["options"]["num_ctx"] == judge.NUM_CTX
    assert body["options"]["num_predict"] == 2048  # thinking, one frame
    (message,) = body["messages"]
    assert message["role"] == "user"
    assert message["content"] == judge.PROMPTS["frame-detailed-v1"].prompt()
    (image,) = message["images"]
    assert Image.open(io.BytesIO(base64.b64decode(image))).size == (64, 48)

    fake = ollama(frame_answer("no_cat"))
    judge.judge_event(event, model="m", prompt_id="frame-short-v1", thinking=False)
    assert fake.bodies[0]["think"] is False


def test_large_frames_are_shrunk_before_sending(tmp_path, ollama):
    event = make_event(tmp_path / "e", n=2, size=(1280, 960))
    fake = ollama(frame_answer("no_cat"))
    judge.judge_event(event, model="m", prompt_id="frame-short-v1")
    image = fake.bodies[0]["messages"][0]["images"][0]
    assert Image.open(io.BytesIO(base64.b64decode(image))).size == (640, 480)


def test_no_drinking_means_no_span_and_precedence_of_labels(event, ollama):
    ollama(frame_answer("no_cat"), frame_answer("other"), frame_answer("sniffing"),
           frame_answer("no_cat"))
    v = judge.judge_event(event, model="m", prompt_id="frame-short-v1")
    assert v.label == "sniffing"
    assert v.drink_start_s is None and v.drink_end_s is None
    assert judge.aggregate(["no_cat", "other"]) == "other"
    assert judge.aggregate(["no_cat", "no_cat"]) == "no_cat"
    assert judge.aggregate(["other", "drinking", "sniffing"]) == "drinking"


def test_drink_span_reaches_the_edges_of_the_event():
    frames = [{"t": 1.0, "label": "drinking"}, {"t": 3.0, "label": "drinking"},
              {"t": 5.0, "label": "drinking"}]
    assert judge.drink_span(frames, 6.0) == (0.0, 6.0)
    frames[0]["label"] = frames[2]["label"] = "sniffing"
    assert judge.drink_span(frames, 6.0) == (2.0, 4.0)
    assert judge.drink_span([{"t": 1.0, "label": "other"}], 6.0) == (None, None)


def test_one_bad_frame_reply_does_not_spoil_the_event(event, ollama):
    ollama(frame_answer("sniffing"), reply("I think the cat is drinking."),
           frame_answer("drinking"), frame_answer("no_cat"))
    v = judge.judge_event(event, model="m", prompt_id="frame-short-v1")
    assert v.error is None and v.label == "drinking"
    assert len(v.frame_labels) == 7 and len(v.frames_used) == 8
    assert "I think the cat is drinking." in v.raw


def test_invalid_json_everywhere_is_an_error(event, ollama):
    ollama(reply("Sure! The cat is drinking."))
    v = judge.judge_event(event, model="m", prompt_id="frame-short-v1")
    assert v.label is None and v.confidence is None
    assert judge.error_kind(v.error) == "invalid_json"
    assert "8 of 8 frames" in v.error
    assert "Sure! The cat is drinking." in v.raw


def test_unknown_label_is_an_error(event, ollama):
    ollama(frame_answer("eating"))
    v = judge.judge_event(event, model="m", prompt_id="frame-short-v1")
    assert v.label is None
    assert judge.error_kind(v.error) == "bad_label"
    assert "eating" in v.error


def test_label_spelling_and_confidence_are_normalised(event, ollama):
    ollama(reply({"note": 5, "label": " No Cat ", "confidence": 95}),
           reply({"note": "x", "label": "no-cat", "confidence": "high"}))
    v = judge.judge_event(event, model="m", prompt_id="frame-short-v1")
    assert v.label == "no_cat"
    assert v.frame_labels[0]["confidence"] == 0.95 and v.frame_labels[0]["note"] == ""
    assert v.frame_labels[1]["confidence"] is None
    assert v.confidence == pytest.approx(0.95)


def test_json_in_a_code_fence_is_accepted(event, ollama):
    ollama(reply('```json\n{"note": "empty", "label": "no_cat", "confidence": 1}\n```'))
    v = judge.judge_event(event, model="m", prompt_id="frame-short-v1")
    assert v.error is None and v.label == "no_cat"


# -- trouble with the server -------------------------------------------------

def test_timeout_is_a_verdict_not_an_exception(event, ollama):
    fake = ollama(frame_answer("sniffing"), judge.JudgeError("timeout", "no reply in 120 s"))
    v = judge.judge_event(event, model="m", prompt_id="frame-short-v1")
    assert v.label is None and v.frame_labels[0]["label"] == "sniffing"
    assert judge.error_kind(v.error) == "timeout"
    assert len(fake.bodies) == 2  # the other frames were not tried


def test_latency_is_the_time_spent_in_all_calls(event, ollama, monkeypatch):
    clock = iter(range(0, 1000, 5))  # every call "takes" 5 s
    monkeypatch.setattr(judge.time, "monotonic", lambda: next(clock))
    seen = []
    monkeypatch.setattr(judge, "call_ollama", lambda url, body, timeout_s: (
        seen.append(timeout_s), frame_answer("sniffing"))[1])
    v = judge.judge_event(event, model="m", prompt_id="frame-short-v1", timeout_s=30.0)
    assert v.error is None and v.latency_ms == 40_000
    assert seen == [30.0] * 8  # the time allowed is per call


@pytest.mark.parametrize("exc, kind", [
    (httpx.ConnectError("refused"), "network"),
    (httpx.ConnectTimeout("slow"), "network"),
    (httpx.ReadTimeout("slow"), "timeout"),
    (httpx.RemoteProtocolError("closed"), "network"),
])
def test_transport_failures_are_classified(event, monkeypatch, exc, kind):
    class Client:
        def post(self, *a, **k):
            raise exc
    monkeypatch.setattr(judge, "_http", lambda: Client())
    v = judge.judge_event(event, model="m", prompt_id="seq-short-v1", timeout_s=7)
    assert v.label is None and judge.error_kind(v.error) == kind


def test_http_error_status_and_bad_body(event, monkeypatch):
    class Client:
        def __init__(self, response):
            self.response = response

        def post(self, *a, **k):
            return self.response
    monkeypatch.setattr(judge, "_http", lambda: Client(
        httpx.Response(404, json={"error": "model 'nope' not found"})))
    v = judge.judge_event(event, model="nope", prompt_id="seq-short-v1")
    assert v.error.startswith("http: 404") and "not found" in v.error

    monkeypatch.setattr(judge, "_http", lambda: Client(httpx.Response(200, text="<html>")))
    v = judge.judge_event(event, model="m", prompt_id="seq-short-v1")
    assert judge.error_kind(v.error) == "http"


def test_answer_cut_off_by_the_token_cap(event, ollama):
    ollama(reply("", thinking="Let me look again. " * 50, done_reason="length", eval_count=4096))
    v = judge.judge_event(event, model="m", prompt_id="seq-detailed-v1", thinking=True)
    assert judge.error_kind(v.error) == "truncated" and "4096 tokens" in v.error
    assert "Let me look again." in v.raw  # the reasoning is kept for a look at what went wrong

    ollama(reply('{"frames": {"1": {"sees": "an empty bowl", "label": "no_', done_reason="length"))
    v = judge.judge_event(event, model="m", prompt_id="seq-detailed-v1")
    assert judge.error_kind(v.error) == "truncated" and v.raw.startswith('{"frames"')


# -- the event folder --------------------------------------------------------

def test_missing_folder_and_missing_frames(tmp_path, event, ollama):
    fake = ollama(frame_answer("no_cat"))
    v = judge.judge_event(tmp_path / "nowhere", model="m")
    assert judge.error_kind(v.error) == "no_frames" and fake.bodies == []

    for f in event.glob("f_*.jpg"):
        f.unlink()
    v = judge.judge_event(event, model="m")
    assert judge.error_kind(v.error) == "no_frames" and fake.bodies == []


def test_unreadable_frames_are_left_out(event, ollama):
    (event / "f_0002.jpg").unlink()
    (event / "f_0007.jpg").write_bytes(b"not a jpeg")
    fake = ollama(frame_answer("no_cat"))
    v = judge.judge_event(event, model="m", prompt_id="frame-short-v1")
    assert v.error is None
    assert v.frames_used == [f"f_{i:04d}.jpg" for i in (12, 17, 22, 27, 32, 37)]
    assert len(fake.bodies) == 6


def test_broken_event_json_still_judged(event, ollama):
    (event / "event.json").write_text("{ broken")
    ollama(frame_answer("drinking"))
    v = judge.judge_event(event, model="m", prompt_id="frame-short-v1")
    assert v.label == "drinking" and len(v.frames_used) == 8
    assert (v.drink_start_s, v.drink_end_s) == (0.0, 19.5)


# -- all frames in one call --------------------------------------------------

def seq_answer(labels, label, confidence=0.9, note="what happens"):
    return reply({"frames": {str(i + 1): {"sees": f"sees {l}", "label": l}
                             for i, l in enumerate(labels)},
                  "label": label, "confidence": confidence, "note": note})


def test_sequence_good_reply(event, ollama):
    labels = ["no_cat", "sniffing", "drinking", "drinking", "sniffing", "no_cat", "no_cat", "no_cat"]
    fake = ollama(seq_answer(labels, "drinking", 0.85, "The cat comes, drinks and leaves."))
    v = judge.judge_event(event, model="m", prompt_id="seq-detailed-v1")

    assert v.error is None and v.label == "drinking" and v.confidence == 0.85
    assert v.note == "The cat comes, drinks and leaves."
    assert [f["label"] for f in v.frame_labels] == labels
    assert v.frame_labels[0] == {"file": "f_0002.jpg", "t": 1.0, "label": "no_cat",
                                 "note": "sees no_cat"}
    assert (v.drink_start_s, v.drink_end_s) == (4.75, 9.75)

    (body,) = fake.bodies  # one call for the whole event
    (message,) = body["messages"]
    assert len(message["images"]) == 8
    assert message["content"] == judge.PROMPTS["seq-detailed-v1"].prompt(8, 19.5)
    schema = body["format"]
    # The order of the fields is the order the model writes them in: what each
    # photo shows comes before any label, and the clip's story comes last.
    assert list(schema["properties"]) == ["frames", "label", "confidence", "note"]
    assert schema["properties"]["frames"]["required"] == [str(i) for i in range(1, 9)]
    assert list(schema["properties"]["frames"]["properties"]["1"]["properties"]) == ["sees", "label"]


def test_sequence_label_without_frame_labels_has_no_span(event, ollama):
    ollama(reply({"note": "n", "frames": {"1": {"sees": "x", "label": "purring"}},
                  "label": "drinking", "confidence": 0.7}))
    v = judge.judge_event(event, model="m", prompt_id="seq-short-v1")
    assert v.error is None and v.label == "drinking"
    assert v.frame_labels == [] and v.drink_start_s is None


def test_sequence_accepts_plain_labels_per_frame(event, ollama):
    ollama(reply({"frames": {"1": "sniffing", "2": "drinking"}, "label": "drinking",
                  "confidence": 0.7, "note": "n"}))
    v = judge.judge_event(event, model="m", prompt_id="seq-short-v1")
    assert [f["label"] for f in v.frame_labels] == ["sniffing", "drinking"]
    assert (v.drink_start_s, v.drink_end_s) == (2.25, 19.5)


def test_sequence_invalid_json_and_unknown_label(event, ollama):
    ollama(reply('{"frames": {"1": {"sees": "an empty bowl", "label": "no_'))
    v = judge.judge_event(event, model="m", prompt_id="seq-short-v1")
    assert judge.error_kind(v.error) == "invalid_json" and v.label is None

    ollama(seq_answer(["no_cat"] * 8, "asleep"))
    v = judge.judge_event(event, model="m", prompt_id="seq-short-v1")
    assert judge.error_kind(v.error) == "bad_label" and v.label is None

    ollama(reply("[1, 2, 3]"))
    v = judge.judge_event(event, model="m", prompt_id="seq-short-v1")
    assert judge.error_kind(v.error) == "invalid_json"


def test_raw_keeps_the_answer_and_is_cut_to_4000(event, ollama):
    answer = seq_answer(["no_cat"] * 8, "no_cat")
    answer["message"]["thinking"] = "hmm " * 5000
    ollama(answer)
    v = judge.judge_event(event, model="m", prompt_id="seq-short-v1", thinking=True)
    assert len(v.raw) == 4000
    assert v.raw.startswith(answer["message"]["content"])
    assert "--- thinking ---" in v.raw


# -- storing -----------------------------------------------------------------

def add_event(conn):
    return conn.execute(
        "INSERT INTO events(path, started_at, ended_at, start_ts, end_ts, n_frames, frames, "
        "ingested_at) VALUES('events/d/t', '', '', 0, 20, 40, '[]', 0)").lastrowid


def test_save_verdict_round_trip(event, ollama):
    conn = db.connect(":memory:")
    event_id = add_event(conn)
    ollama(frame_answer("drinking", 0.8))
    v = judge.judge_event(event, model="qwen3.5:4b", prompt_id="frame-short-v1", thinking=True)
    v.raw = "x" * 5000
    row_id = judge.save_verdict(conn, event_id, v)

    row = conn.execute("SELECT * FROM judgments WHERE id = ?", (row_id,)).fetchone()
    assert row["run"] == core.PRODUCTION_RUN and row["event_id"] == event_id
    assert (row["model"], row["prompt_id"], row["thinking"]) == ("qwen3.5:4b", "frame-short-v1", 1)
    assert row["label"] == "drinking" and row["confidence"] == pytest.approx(0.8)
    assert (row["drink_start_s"], row["drink_end_s"]) == (0.0, 19.5)
    assert json.loads(row["frame_labels"]) == v.frame_labels
    assert json.loads(row["frames_used"]) == v.frames_used
    assert len(row["raw"]) == 4000 and row["error"] is None
    assert conn.execute("SELECT label FROM event_verdict WHERE event_id = ?",
                        (event_id,)).fetchone()["label"] == "drinking"


def test_save_error_verdict_and_other_run(event, ollama):
    conn = db.connect(":memory:")
    event_id = add_event(conn)
    ollama(judge.JudgeError("network", "ConnectError: refused"))
    v = judge.judge_event(event, model="m")
    row_id = judge.save_verdict(conn, event_id, v, run="eval-1")
    row = conn.execute("SELECT * FROM judgments WHERE id = ?", (row_id,)).fetchone()
    assert row["run"] == "eval-1" and row["label"] is None
    assert row["error"] == "network: ConnectError: refused"
    assert conn.execute("SELECT COUNT(*) FROM event_verdict").fetchone()[0] == 0


def test_ping_and_warm_up_report_trouble_as_text(monkeypatch):
    class Down:
        def get(self, *a, **k):
            raise httpx.ConnectError("refused")

        def post(self, *a, **k):
            raise httpx.ConnectError("refused")
    monkeypatch.setattr(judge, "_http", lambda: Down())
    assert judge.ping("http://x").startswith("network")
    assert judge.warm_up("m", "http://x").startswith("network")

    class Up:
        def get(self, *a, **k):
            return httpx.Response(200, json={"version": "0.40.21"})

        def post(self, *a, **k):
            return httpx.Response(200, json={"done": True, "done_reason": "load"})
    monkeypatch.setattr(judge, "_http", lambda: Up())
    assert judge.ping("http://x") is None
    assert judge.warm_up("m", "http://x") is None
