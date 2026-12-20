"""Tests for the live state: polo.live (what the worker publishes while an
event is still being recorded) and polo.web.live_routes (the stream that
pushes it, and data changes, to open pages). No network: the model is a fake
handed to the worker as `frame_fn`."""

import io
import json
import os
import re
import threading
import time
from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from polo import auth, db, ingest, judge, live, retention, worker
from polo.web import deps, live_routes
from polo.web.app import create_app


def jpeg(shade=120) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (16, 12), (shade, shade, shade)).save(buf, "JPEG")
    return buf.getvalue()


JPEG = jpeg()


class Clock:
    """Real time plus an offset the test moves forward."""

    def __init__(self):
        self.offset = 0.0

    def __call__(self):
        return time.time() + self.offset

    def forward(self, seconds):
        self.offset += seconds


class Camera:
    """Writes an event folder the way pi/capture.py does: `<time>.open` while
    recording, renamed when it closes."""

    def __init__(self, data_dir, clock=time.time):
        self.data_dir, self.clock = Path(data_dir), clock
        self.folder = None
        self.n = 0

    def open(self, frames=1):
        t = datetime.fromtimestamp(self.clock())
        self.folder = self.data_dir / "events" / t.strftime("%Y-%m-%d") / (t.strftime("%H%M%S") + ".open")
        self.folder.mkdir(parents=True)
        self.n = 0
        for _ in range(frames):
            self.frame()
        return self.folder

    def frame(self, data=JPEG, age=0.0):
        path = self.folder / f"f_{self.n:04d}.jpg"
        path.write_bytes(data)
        stamp = self.clock() - age
        os.utime(path, (stamp, stamp))
        os.utime(self.folder, (stamp, stamp))     # writing into a folder touches it
        self.n += 1
        return path

    def close(self):
        frames = [{"file": f"f_{i:04d}.jpg", "score": 0.02,
                   "time": datetime.fromtimestamp(self.clock()).astimezone().isoformat(timespec="milliseconds")}
                  for i in range(self.n)]
        (self.folder / "event.json").write_text(json.dumps({
            "start": frames[0]["time"], "end": frames[-1]["time"], "closed_by": "quiet",
            "peak_score": 0.02, "frames": frames}))
        final = self.folder.with_suffix("")
        self.folder.rename(final)
        self.folder = None
        return final


class Model:
    """Stands in for judge.label_frame. `plan` holds the answers for the next
    calls: a label, or a JudgeError to raise; after that, `default`."""

    def __init__(self, *plan, default="no_cat"):
        self.plan, self.default = list(plan), default
        self.calls = []   # (frame name, model, prompt id)

    def __call__(self, frame_path, *, model, prompt_id, ollama_url, timeout_s):
        self.calls.append((Path(frame_path).name, model, prompt_id))
        answer = self.plan.pop(0) if self.plan else self.default
        if isinstance(answer, Exception):
            raise answer
        return {"label": answer, "confidence": 0.9, "note": "a note"}


@pytest.fixture
def env(tmp_path):
    ingest._seen.clear()
    retention._sizes.clear()
    conn = db.connect(":memory:")

    class Env:
        pass
    e = Env()
    e.dir, e.conn, e.clock, e.model = tmp_path, conn, Clock(), Model()
    e.worker = worker.Worker(conn, tmp_path, "http://pc", judge_fn=lambda *a, **k: 1 / 0,
                             ping_fn=lambda url: None, check_fn=lambda model, url: None,
                             clock=e.clock, frame_fn=e.model)
    e.camera = Camera(tmp_path, e.clock)

    def tick():
        e.worker.next_wait_s = worker.LOOP_S
        live.tick(e.worker, e.clock())
        row = conn.execute("SELECT value FROM status WHERE key = 'live'").fetchone()
        return json.loads(row[0]) if row else None
    e.tick = tick
    yield e
    conn.close()


# --- the worker side ---------------------------------------------------------------

def test_nothing_at_the_bowl_writes_nothing_and_calls_nothing(env):
    before = env.conn.total_changes
    for _ in range(3):
        assert env.tick() is None          # no row at all means idle
        env.clock.forward(3)
    assert env.conn.total_changes == before and env.model.calls == []
    # Idle passes come a little sooner than the worker's own pace, to notice an event quickly.
    assert env.worker.next_wait_s == live.IDLE_WAIT_S < worker.LOOP_S


def test_an_open_event_is_published_with_one_model_call(env):
    env.model.plan = ["drinking"]
    folder = env.camera.open(frames=3)
    state = env.tick()
    assert state["state"] == "active" and state["label"] == "drinking"
    assert state["event"] == folder.relative_to(env.dir).as_posix() and state["event"].endswith(".open")
    assert abs(state["started_ts"] - env.clock()) < 2 and abs(state["since_ts"] - env.clock()) < 2
    assert state["device_id"] == 1 and state["camera"] == "Pi camera"
    # One call, for the newest frame, with production's model and a per-frame prompt.
    assert env.model.calls == [("f_0002.jpg", env.worker.settings().model, "frame-short-v1")]
    assert env.worker.next_wait_s <= live.OPEN_WAIT_S


def test_an_unchanged_state_is_not_written_again_and_calls_are_spaced(env):
    env.model.default = "drinking"
    env.camera.open()
    env.tick()
    written = env.conn.total_changes
    assert len(env.model.calls) == 1

    env.camera.frame()
    env.tick()                              # a new frame, but too soon after the last call
    assert len(env.model.calls) == 1
    env.clock.forward(live.CALL_GAP_S + 0.1)
    env.tick()
    assert len(env.model.calls) == 2
    env.clock.forward(live.CALL_GAP_S + 0.1)
    env.tick()                              # time is up, but the model has seen this frame
    assert len(env.model.calls) == 2

    # Once the label has held for three checks, the calls are further apart.
    env.clock.forward(live.CALL_GAP_S + 0.1)
    env.camera.frame()
    env.tick()
    assert len(env.model.calls) == 3
    env.clock.forward(live.CALL_GAP_S + 0.1)
    env.camera.frame()
    env.tick()
    assert len(env.model.calls) == 3
    env.clock.forward(live.STEADY_GAP_S - live.CALL_GAP_S)
    env.tick()
    assert len(env.model.calls) == 4
    assert env.conn.total_changes == written   # four checks, one write


def test_one_odd_frame_does_not_change_what_is_shown(env):
    env.model.plan = ["drinking", "drinking", "sniffing", "drinking", "sniffing", "sniffing"]
    env.camera.open()
    shown, times = [], []
    for _ in range(6):
        state = env.tick()
        shown.append(state["label"])
        times.append(env.clock())
        env.clock.forward(live.STEADY_GAP_S + 0.1)
        env.camera.frame()
    assert shown == ["drinking"] * 5 + ["sniffing"]
    # It counts from the first of the two frames that showed the new label.
    assert abs(state["since_ts"] - times[4]) < 1
    assert len(env.model.calls) == 6
    # A change that is waiting for its second sighting is checked again sooner.
    env.model.plan = ["other"]
    env.tick()
    assert env.worker.next_wait_s <= live.CONFIRM_GAP_S


def test_the_first_label_gives_way_to_the_second_look_but_only_once(env):
    # The cat arrives (one frame of "sniffing"), then drinks, with one odd frame later.
    env.model.plan = ["sniffing", "drinking", "sniffing", "drinking"]
    env.camera.open()
    shown = []
    for _ in range(4):
        state = env.tick()
        shown.append(state["label"])
        # The first label is checked again soon; after that the usual gap applies.
        assert env.worker.next_wait_s <= (live.CONFIRM_GAP_S if len(shown) in (1, 3)
                                          else live.OPEN_WAIT_S)
        env.clock.forward(live.CALL_GAP_S + 0.1)
        env.camera.frame()
    assert shown == ["sniffing", "drinking", "drinking", "drinking"]


def test_closing_the_folder_goes_back_to_idle_and_hurries_the_next_pass(env):
    env.model.default = "sniffing"
    env.camera.open()
    assert env.tick()["state"] == "active"
    env.camera.close()
    assert env.tick() == {"state": "idle"}
    assert env.worker.next_wait_s <= live.CLOSED_WAIT_S    # the closed event should be judged soon
    written = env.conn.total_changes
    assert env.tick() == {"state": "idle"} and env.conn.total_changes == written
    # The next event starts from nothing: its first label is shown at once.
    env.clock.forward(60)
    env.model.plan = ["drinking"]
    env.camera.open()
    assert env.tick()["label"] == "drinking"


def test_an_empty_scene_is_not_news_and_costs_no_write(env):
    # A light switches on: the camera records, the model sees nothing there.
    before = env.conn.total_changes
    env.camera.open()
    for _ in range(3):
        assert env.tick() is None
        env.clock.forward(live.CALL_GAP_S + 0.1)
        env.camera.frame()
    env.camera.close()
    assert env.tick() is None
    assert len(env.model.calls) == 3 and env.conn.total_changes == before

    # A cat walks into an event that began with an empty frame, and leaves again.
    env.clock.forward(60)
    env.model.plan = ["no_cat", "drinking", "drinking", "no_cat", "no_cat"]
    env.camera.open()
    shown = []
    for _ in range(5):
        state = env.tick()
        shown.append((state or {}).get("label", "idle"))
        env.clock.forward(live.STEADY_GAP_S + 0.1)
        env.camera.frame()
    assert shown == ["idle", "drinking", "drinking", "drinking", "idle"]


def test_a_visit_cut_into_two_events_keeps_counting(env):
    env.model.default = "drinking"
    env.camera.open()
    began = env.tick()["since_ts"]
    env.clock.forward(100)
    env.camera.frame()
    env.tick()
    env.camera.close()                      # the camera's two-minute cap
    env.clock.forward(2)
    env.camera.open()
    assert env.tick()["since_ts"] == began  # straight on, without an idle pass in between
    env.camera.close()
    assert env.tick() == {"state": "idle"}
    env.clock.forward(5)
    env.camera.open()
    assert env.tick()["since_ts"] == began  # back after a short pause
    env.camera.close()
    env.tick()

    env.clock.forward(live.CONTINUE_S + 5)  # a new visit
    env.camera.open()
    assert env.tick()["since_ts"] == pytest.approx(env.clock(), abs=1)
    env.camera.close()
    env.clock.forward(3)
    env.model.default = "sniffing"          # soon after, but showing something else
    env.camera.open()
    assert env.tick()["since_ts"] == pytest.approx(env.clock(), abs=1)


def test_no_model_call_while_the_server_is_in_an_outage(env):
    env.worker.outages = 2
    env.camera.open()
    state = env.tick()
    assert state["state"] == "active" and state["label"] is None and state["since_ts"] is None
    assert env.model.calls == []
    env.worker.outages = 0
    env.model.plan = ["drinking"]
    assert env.tick()["label"] == "drinking"


def test_server_trouble_spaces_the_calls_out_and_an_old_label_is_dropped(env):
    down = judge.JudgeError("network", "connect timed out")
    env.model.plan = ["drinking", down, down]
    env.camera.open()
    assert env.tick()["label"] == "drinking"
    for _ in range(4):                      # 8 seconds of passes: one failed call, not four
        env.clock.forward(2)
        env.camera.frame()
        assert env.tick()["label"] == "drinking"
    assert len(env.model.calls) == 2
    env.clock.forward(live.RETRY_S[0])
    env.camera.frame()
    env.tick()
    assert len(env.model.calls) == 3
    # Nobody has confirmed "drinking" for a while: stop saying it.
    env.clock.forward(live.LABEL_TTL_S)
    env.camera.frame()
    state = env.tick()
    assert state["state"] == "active" and state["label"] is None


def test_a_frame_that_is_still_being_copied_is_skipped(env):
    env.model.default = "sniffing"
    env.camera.open(frames=2)
    env.camera.frame(JPEG[: len(JPEG) // 2])           # f_0002 is half written
    assert env.tick()["label"] == "sniffing"
    assert [c[0] for c in env.model.calls] == ["f_0001.jpg"]

    env.camera.close()
    env.clock.forward(60)
    env.tick()
    env.camera.open(frames=0)
    env.camera.frame(b"")                               # created, nothing in it yet
    state = env.tick()
    assert state["state"] == "active" and state["label"] is None
    assert len(env.model.calls) == 1
    env.camera.frame(b"\xff\xd8 not really a jpeg")
    assert env.tick()["label"] is None and len(env.model.calls) == 1


def test_an_unusable_answer_or_a_vanished_frame_does_not_stop_anything(env):
    env.model.plan = [judge.JudgeError("no_frames", "unreadable image"),
                      judge.JudgeError("invalid_json", "{"), "drinking"]
    env.camera.open()
    assert env.tick()["label"] is None
    env.clock.forward(live.CALL_GAP_S + 0.1)
    assert env.tick()["label"] is None                  # the same frame got a second try
    env.clock.forward(live.CALL_GAP_S + 0.1)
    assert env.tick()["label"] is None                  # ...but not a third after a bad answer
    assert [c[0] for c in env.model.calls] == ["f_0000.jpg", "f_0000.jpg"]
    env.camera.frame()
    assert env.tick()["label"] == "drinking"


def test_a_folder_left_open_by_a_crash_is_not_live(env):
    env.camera.open(frames=0)
    env.camera.frame(age=live.STALE_S + 30)
    assert env.tick() is None and env.model.calls == []
    env.camera.frame()                                  # it is being written after all
    env.model.plan = ["other"]
    assert env.tick()["state"] == "active"


def test_the_prompt_is_productions_when_it_asks_frame_by_frame(env):
    db.set_setting(env.conn, "judge_model", "some-model:1b")
    db.set_setting(env.conn, "judge_prompt", "frame-detailed-v1")
    env.camera.open()
    env.tick()
    db.set_setting(env.conn, "judge_prompt", "seq-short-v1")   # cannot label a single frame
    env.clock.forward(live.CALL_GAP_S + 0.1)
    env.camera.frame()
    env.tick()
    assert env.model.calls == [("f_0000.jpg", "some-model:1b", "frame-detailed-v1"),
                               ("f_0001.jpg", "some-model:1b", live.FALLBACK_PROMPT)]


def test_a_restart_clears_an_active_row_left_behind(env):
    db.set_status(env.conn, live.STATUS_KEY, json.dumps(
        {"state": "active", "label": "drinking", "event": "events/2026-12-01/101500.open"}))
    fresh = worker.Worker(env.conn, env.dir, "http://pc", clock=env.clock, frame_fn=env.model,
                          ping_fn=lambda url: None)
    live.tick(fresh, env.clock())
    assert live.parse(db.get_status(env.conn)["live"]["value"]) == {"state": "idle"}


def test_the_worker_runs_it_every_pass_and_idle_passes_stay_free(env):
    env.model.default = "drinking"
    env.worker.step()
    before = env.conn.total_changes
    env.clock.forward(10)
    env.worker.step()
    assert env.conn.total_changes == before
    env.camera.open()
    env.worker.step()
    assert live.parse(db.get_status(env.conn)["live"]["value"])["label"] == "drinking"
    assert env.worker.hook_errors == {}


def test_open_folder_helpers(tmp_path):
    camera = Camera(tmp_path)
    assert live.current(tmp_path, time.time()) is None
    folder = camera.open(frames=2)
    assert live.open_events(tmp_path, time.time()) == [folder]
    found_dir, frame = live.current(tmp_path, time.time())
    assert found_dir == folder and frame[0].name == "f_0001.jpg" and frame[1] == JPEG
    assert live.started_ts(folder) == pytest.approx(time.time(), abs=2)
    state = {"state": "active", "event": folder.relative_to(tmp_path).as_posix()}
    assert live.event_dir_of(state, tmp_path) == folder
    # The path is data from the database: nothing but events/<day>/<time>.open passes.
    for bad in ("events/../../etc.open", "/etc/x.open", "events/2026-12-01/101500",
                "heartbeat/2026-12-01/x.open", "events/2026-12-01/a/b.open", 7, None):
        assert live.event_dir_of({"state": "active", "event": bad}, tmp_path) is None
    assert live.event_dir_of({"state": "idle", "event": state["event"]}, tmp_path) is None
    for text in (None, "", "not json", "[1]", '{"state":"weird"}'):
        assert live.parse(text) == {"state": "idle"}
    assert not live.complete_jpeg(b"") and not live.complete_jpeg(JPEG[:-2])


# --- the website side --------------------------------------------------------------

ADMIN = ("jade", "correct horse battery")


class Site:
    def __init__(self, tmp_path):
        self.data = tmp_path / "data"
        self.data.mkdir()
        self.db_path = self.data / "polo.db"
        self.app = create_app(db_path=self.db_path, data_dir=self.data,
                              ollama_url="http://127.0.0.1:9")
        self.conn = db.connect(self.db_path)
        self.camera = Camera(self.data)
        self.user_id = auth.create_user(self.conn, *ADMIN, is_admin=True)
        self.client = TestClient(self.app, follow_redirects=False)
        page = self.client.get("/login").text
        token = re.search(r'name="csrf_token" value="([^"]+)"', page).group(1)
        assert self.client.post("/login", data={"username": ADMIN[0], "password": ADMIN[1],
                                                "csrf_token": token}).status_code == 303

    def publish(self, label="drinking", folder=None):
        """What the worker would have written for the open folder."""
        folder = folder or self.camera.folder
        db.set_status(self.conn, live.STATUS_KEY, json.dumps({
            "state": "active", "label": label, "event": folder.relative_to(self.data).as_posix(),
            "started_ts": time.time() - 5, "since_ts": time.time() - 3, "device_id": 1,
            "camera": "Pi camera"}))

    def add_verdict(self, conn=None, run="production"):
        conn = conn or self.conn
        with conn:
            event_id = conn.execute(
                "INSERT INTO events(path, started_at, ended_at, start_ts, end_ts, n_frames, "
                "frames, ingested_at) VALUES(?,?,?,?,?,?,?,?)",
                (f"events/2026-12-01/{time.time_ns()}", "", "", 1.0, 2.0, 1, "[]", 1.0)).lastrowid
            conn.execute(
                "INSERT INTO judgments(event_id, run, model, prompt_id, thinking, label, "
                "created_ts) VALUES(?,?,?,?,?,?,?)", (event_id, run, "m", "p", 0, "other", 1.0))
        return event_id

    def stream(self, **kwargs) -> list[dict]:
        r = self.client.get("/live/stream", **kwargs)
        assert r.status_code == 200, r.text
        return parse_sse(r.text)


def parse_sse(text: str) -> list[dict]:
    """The stream as a list of messages: {"event", "data" (decoded), "id"},
    {"retry"} or {"comment"}."""
    out = []
    for block in text.split("\n\n"):
        message = {}
        for line in block.split("\n"):
            if line.startswith(":"):
                message["comment"] = line[1:].strip()
            elif ": " in line:
                key, value = line.split(": ", 1)
                message[key] = json.loads(value) if key == "data" else value
        if message:
            out.append(message)
    return out


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "SCRYPT_N", 2 ** 8)
    monkeypatch.setattr(auth, "_dummy", None)
    # Streams that end by themselves quickly, so no test can hang on one.
    monkeypatch.setattr(live_routes, "POLL_S", 0.03)
    monkeypatch.setattr(live_routes, "STOP_CHECK_S", 0.03)
    monkeypatch.setattr(live_routes, "MAX_STREAM_S", 0.5)
    monkeypatch.setitem(live_routes._stop, "stopping", False)
    s = Site(tmp_path)
    yield s
    s.conn.close()
    s.app.state.pool.close()


def later(delay, fn, *args):
    thread = threading.Timer(delay, fn, args)
    thread.start()
    return thread


def test_stream_needs_a_sign_in(site):
    anonymous = TestClient(site.app, follow_redirects=False)
    assert anonymous.get("/live/stream").status_code == 401
    assert anonymous.get("/live/frame").status_code == 401
    assert any(d.dependency is deps.require_user for d in live_routes.router.dependencies)


def test_stream_sends_the_state_on_connect_then_pushes_changes(site, monkeypatch):
    # The changes have to land while the stream is open, and the timers start
    # before it does: the gaps are wide so a slow machine still gets the order right.
    monkeypatch.setattr(live_routes, "MAX_STREAM_S", 1.5)
    site.camera.open()
    site.publish("drinking")
    other = db.connect(site.db_path)            # the worker is another process
    timers = [later(0.5, site.add_verdict, other), later(1.0, site.camera.close)]
    r = site.client.get("/live/stream")
    for t in timers:
        t.join()
    other.close()
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert "no-store" in r.headers["cache-control"]
    messages = parse_sse(r.text)

    assert messages[0] == {"retry": str(live_routes.RETRY_MS)}
    first = messages[1]
    assert first["event"] == "live" and first["id"]
    assert first["data"]["state"] == "active" and first["data"]["label"] == "drinking"
    assert first["data"]["who"] == "Polo" and first["data"]["camera"] == "Pi camera"
    assert first["data"]["frame"] == "/live/frame" and abs(first["data"]["now"] - time.time()) < 5
    assert "event" not in first["data"]         # the folder's path stays on the server

    changed = [m for m in messages if m.get("event") == "changed"]
    assert changed and set().union(*(m["data"]["what"] for m in changed)) == {"events", "verdicts"}
    assert changed[0]["id"] != first["id"]      # the mark moves with the data
    # The folder closed. The status row still says active (no worker is running
    # here), but the site does not show a state whose folder is gone.
    lives = [m["data"]["state"] for m in messages if m.get("event") == "live"]
    assert lives == ["active", "idle"]
    assert messages.index(changed[0]) < max(i for i, m in enumerate(messages)
                                            if m.get("event") == "live")


def test_with_several_cats_the_banner_does_not_name_one(site):
    site.camera.open()
    site.publish("drinking")
    assert site.stream()[1]["data"]["who"] == "Polo"
    with site.conn:
        site.conn.execute("INSERT INTO cats(name, created_ts) VALUES('Mochi', 1.0)")
    time.sleep(live_routes.POLL_S)
    assert site.stream()[1]["data"]["who"] == "A cat"
    # The page's own name for the household ("Polo and Mochi") is not used in the sentence.
    assert "data-cat" not in site.client.get("/").text
    assert '"A cat"' in site.client.get("/static/live.js").text


def test_shadow_verdicts_are_signalled_apart_from_page_data(site, monkeypatch):
    monkeypatch.setattr(live_routes, "MAX_STREAM_S", 1.0)    # wide gaps, as above
    other = db.connect(site.db_path)
    timer = later(0.5, site.add_verdict, other, "shadow")
    messages = site.stream()
    timer.join()
    other.close()
    assert [m["event"] for m in messages if "event" in m and m["event"] != "live"] \
        == ["changed", "shadow"]
    assert next(m for m in messages if m.get("event") == "changed")["data"]["what"] == ["events"]


def test_a_browser_that_reconnects_is_told_if_it_missed_something(site):
    mark = site.stream()[1]["id"]
    again = site.stream(headers={"Last-Event-ID": mark})
    assert [m.get("event") for m in again if "event" in m] == ["live"]
    assert [m.get("event") for m in site.stream(params={"last": mark}) if "event" in m] == ["live"]

    site.add_verdict()
    for kwargs in ({"headers": {"Last-Event-ID": mark}}, {"params": {"last": mark}}):
        messages = site.stream(**kwargs)
        assert [m.get("event") for m in messages if "event" in m] == ["live", "changed"]
        assert messages[2]["data"] == {"what": ["reconnect"]}


def test_stream_sends_keep_alives_and_takes_no_connection_or_write(site, monkeypatch):
    monkeypatch.setattr(live_routes, "KEEPALIVE_S", 0.1)
    site.client.get("/")
    watcher = db.connect(site.db_path)
    before = watcher.execute("PRAGMA data_version").fetchone()[0]
    pool = site.app.state.pool
    assert pool._free.qsize() == 1              # the one connection every request so far shared
    messages = site.stream()
    assert sum(1 for m in messages if m.get("comment") == "keep-alive") >= 2
    assert watcher.execute("PRAGMA data_version").fetchone()[0] == before
    # The stream ran its checks on that same connection, taken and given back
    # each time: had the sign-in check kept it for the life of the stream, the
    # checks would have had to open a second one.
    assert pool._free.qsize() == 1
    assert live_routes.watch_of(site.app).streams == 0
    watcher.close()


def test_stream_ends_when_the_sign_in_ends_or_the_server_stops(site, monkeypatch):
    monkeypatch.setattr(live_routes, "MAX_STREAM_S", 30.0)
    monkeypatch.setattr(live_routes, "SESSION_CHECK_S", 0.05)
    other = db.connect(site.db_path)
    timer = later(0.2, auth.revoke_all, other, site.user_id)
    started = time.monotonic()
    site.stream()
    assert time.monotonic() - started < 5
    timer.join()
    other.close()
    assert site.client.get("/live/stream").status_code == 401

    fresh = Site.__new__(Site)                   # sign in again on the same site
    fresh.app, fresh.client = site.app, TestClient(site.app, follow_redirects=False)
    page = fresh.client.get("/login").text
    token = re.search(r'name="csrf_token" value="([^"]+)"', page).group(1)
    fresh.client.post("/login", data={"username": ADMIN[0], "password": ADMIN[1],
                                      "csrf_token": token})
    monkeypatch.setattr(live_routes, "SESSION_CHECK_S", 60.0)
    timer = later(0.2, live_routes._stop.__setitem__, "stopping", True)
    started = time.monotonic()
    assert fresh.client.get("/live/stream").status_code == 200
    assert time.monotonic() - started < 5
    timer.join()


def test_the_number_of_streams_is_capped(site):
    watch = live_routes.watch_of(site.app)
    slots = [watch.join(site.user_id) for _ in range(live_routes.MAX_STREAMS_PER_USER)]
    assert None not in slots
    r = site.client.get("/live/stream")
    assert r.status_code == 503 and r.headers["retry-after"] == str(live_routes.BUSY_RETRY_S)
    watch.leave(slots[0])
    assert site.client.get("/live/stream").status_code == 200
    assert watch.streams == live_routes.MAX_STREAMS_PER_USER - 1    # the stream gave its slot back

    others = [watch.join(1000 + i) for i in range(live_routes.MAX_STREAMS)]
    assert others.count(None) == live_routes.MAX_STREAMS_PER_USER - 1   # the total is capped too
    assert watch.streams == live_routes.MAX_STREAMS


def test_live_frame_serves_the_newest_complete_frame(site):
    assert site.client.get("/live/frame").status_code == 404        # nothing is being recorded
    site.camera.open(frames=0)
    site.camera.frame(jpeg(10))
    newest = jpeg(200)
    site.camera.frame(newest)
    site.camera.frame(newest[:50])                                   # still being copied
    site.publish()
    time.sleep(live_routes.POLL_S)
    r = site.client.get("/live/frame")
    assert r.status_code == 200 and r.content == newest
    assert r.headers["content-type"] == "image/jpeg" and r.headers["cache-control"] == "no-store"

    # A path in the status row cannot lead out of the events folder.
    outside = site.data / "secret.open"
    outside.mkdir()
    (outside / "f_0000.jpg").write_bytes(JPEG)
    db.set_status(site.conn, live.STATUS_KEY, json.dumps(
        {"state": "active", "label": "drinking", "event": "events/../secret.open"}))
    time.sleep(live_routes.POLL_S)
    assert site.client.get("/live/frame").status_code == 404
    assert site.stream()[1]["data"]["state"] == "idle"


def test_every_page_carries_the_banner_and_the_script_fires_the_dom_event(site):
    for path in ("/", "/events", "/system"):
        html = site.client.get(path).text
        assert 'data-live data-stream="/live/stream"' in html and 'id="live-banner" hidden' in html
        assert re.search(r'<script src="/static/live\.js\?v=\d+" defer>', html)
        assert not re.search(r"<script(?![^>]*\bsrc=)", html)        # the CSP allows no inline script
    script = site.client.get("/static/live.js").text
    assert "new EventSource" in script and '"polo:changed"' in script
    assert "document.body.dispatchEvent" in script
    assert ".live-banner" in site.client.get("/static/live.css").text
