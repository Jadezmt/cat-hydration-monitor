"""Tests for the model trial: polo.shadow (a candidate judging real events in
the background, and its comparison with production) and polo.web.shadow_routes
(the page, and the admin's controls including promotion). No network: the
model is a fake handed to the worker as `judge_fn`."""

import json
import re
import time
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from polo import auth, core, db, ingest, judge, retention, shadow, worker
from polo.web.app import create_app

T0 = datetime(2026, 12, 7, 8, 0, 0).astimezone()
PROD = "qwen3.5:4b"
CAND = shadow.Candidate("qwen3.5:2b", "frame-short-v1", False)


def make_event(data_dir, minute, n=6):
    """A closed event folder that started `minute` minutes after T0."""
    start = T0 + timedelta(minutes=minute)
    folder = data_dir / "events" / start.strftime("%Y-%m-%d") / start.strftime("%H%M%S")
    folder.mkdir(parents=True)
    frames = []
    for i in range(n):
        (folder / f"f_{i:04d}.jpg").write_bytes(b"x" * 100)
        frames.append({"file": f"f_{i:04d}.jpg", "score": 0.02,
                       "time": (start + timedelta(seconds=i * 0.5)).isoformat(timespec="milliseconds")})
    (folder / "event.json").write_text(json.dumps({
        "start": frames[0]["time"], "end": frames[-1]["time"], "closed_by": "quiet",
        "peak_score": 0.02, "frames": frames}))
    return folder


def name_of(minute):
    return (T0 + timedelta(minutes=minute)).strftime("%H%M%S")


def ts_of(minute):
    return (T0 + timedelta(minutes=minute)).timestamp()


class FakeJudge:
    """Stands in for judge.judge_event. `plan` maps (model, folder name) to a
    label or an error text; anything else gets `default`."""

    def __init__(self, default="no_cat"):
        self.plan = {}
        self.default = default
        self.calls = []   # (model, folder name), in the order judged
        self.hook = None

    def __call__(self, event_dir, *, model, prompt_id, thinking, ollama_url, timeout_s):
        self.calls.append((model, event_dir.name))
        if self.hook:
            self.hook(model, event_dir)
        outcome = self.plan.get((model, event_dir.name), self.default)
        v = core.Verdict(model=model, prompt_id=prompt_id, thinking=thinking,
                         latency_ms=7000 if model == PROD else 3000)
        if outcome in core.LABELS:
            v.label, v.confidence, v.note = outcome, 0.9, "a note"
        else:
            v.error = outcome
        return v

    def by(self, model):
        return [name for m, name in self.calls if m == model]


class Clock:
    def __init__(self):
        self.offset = 0.0

    def __call__(self):
        return time.time() + self.offset

    def forward(self, seconds):
        self.offset += seconds


@pytest.fixture
def env(tmp_path):
    ingest._seen.clear()
    retention._sizes.clear()
    conn = db.connect(":memory:")

    class Env:
        pass
    e = Env()
    e.dir, e.conn, e.judge, e.clock = tmp_path, conn, FakeJudge(), Clock()
    e.trouble = {}                      # model -> what the server says it cannot do
    e.worker = worker.Worker(conn, tmp_path, "http://pc", judge_fn=e.judge,
                             ping_fn=lambda url: None,
                             check_fn=lambda model, url: e.trouble.get(model),
                             clock=e.clock, frame_fn=lambda *a, **k: 1 / 0)

    def step():
        e.worker.next_wait_s = worker.LOOP_S
        return e.worker.step()
    e.step = step
    e.rows = lambda: conn.execute(
        "SELECT j.*, e.path FROM judgments j JOIN events e ON e.id = j.event_id "
        "WHERE j.run = ? ORDER BY j.id", (shadow.RUN,)).fetchall()

    def trial(candidate=CAND, since_minute=-1):
        """Sets the candidate and starts the trial on events from that minute on."""
        shadow.set_candidate(conn, candidate)
        shadow.start(conn, now=ts_of(since_minute))
    e.trial = trial
    yield e
    conn.close()


# --- the worker side ---------------------------------------------------------------

def test_nothing_happens_until_a_trial_is_started(env):
    make_event(env.dir, 0)
    assert env.step() == 1
    shadow.set_candidate(env.conn, CAND)            # chosen, not started
    before = env.conn.total_changes
    env.step()
    assert env.judge.by(CAND.model) == [] and env.rows() == []
    assert env.conn.total_changes == before
    assert shadow.config(env.conn) == shadow.Config(False, CAND, float("inf"))


def test_one_event_per_pass_newest_first_and_production_always_first(env):
    for minute in (0, 30, 10):
        make_event(env.dir, minute)
    env.trial()
    env.judge.plan = {(CAND.model, name_of(30)): "drinking"}

    assert env.step() == 3                           # production's three, then one for the candidate
    assert env.judge.calls == [(PROD, name_of(30)), (PROD, name_of(10)), (PROD, name_of(0)),
                               (CAND.model, name_of(30))]
    assert env.worker.next_wait_s == shadow.BUSY_WAIT_S   # more waiting: come back soon
    (row,) = env.rows()
    assert (row["run"], row["model"], row["prompt_id"], row["thinking"], row["label"]) \
        == ("shadow", CAND.model, CAND.prompt_id, 0, "drinking")

    make_event(env.dir, 40)                          # a new event arrives during the backlog
    assert env.step() == 1
    assert env.judge.calls[4:] == [(PROD, name_of(40)), (CAND.model, name_of(40))]
    env.step()
    env.step()
    assert env.judge.by(CAND.model) == [name_of(30), name_of(40), name_of(10), name_of(0)]
    assert env.worker.next_wait_s > shadow.BUSY_WAIT_S   # that was the last one: no hurry

    # Nothing the candidate said reached the product.
    verdicts = env.conn.execute("SELECT label FROM event_verdict").fetchall()
    assert [v["label"] for v in verdicts] == ["no_cat"] * 4
    assert env.conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 0
    assert shadow.progress(env.conn, CAND, ts_of(-1)) == {"eligible": 4, "done": 4, "left": 0}

    before, calls = env.conn.total_changes, len(env.judge.calls)
    env.clock.forward(10)
    env.step()                                       # up to date: no call, no write
    assert len(env.judge.calls) == calls and env.conn.total_changes == before


def test_only_events_production_has_judged_and_that_still_have_frames(env):
    make_event(env.dir, 0)
    make_event(env.dir, 10)
    make_event(env.dir, 20)
    env.judge.plan = {(PROD, name_of(10)): "invalid_json: {"}
    env.trial()
    env.step()                                       # shadow takes minute 20
    with env.conn:                                   # retention deleted minute 0's frames
        env.conn.execute("UPDATE events SET frames = '[]' WHERE path LIKE ?",
                         (f"%{name_of(0)}",))
    for _ in range(3):
        env.step()
    assert env.judge.by(CAND.model) == [name_of(20)]


def test_never_while_the_server_is_in_an_outage(env):
    make_event(env.dir, 0)
    env.step()
    env.trial()
    make_event(env.dir, 10)
    env.judge.plan = {(PROD, name_of(10)): "network: ConnectError"}
    env.trouble[PROD] = "network: ConnectError"
    env.step()
    assert env.worker.outages == 1 and env.judge.by(CAND.model) == []
    env.judge.plan, env.trouble = {}, {}
    env.clock.forward(worker.OUTAGE_WAIT_S[0] + 1)
    env.step()
    assert env.worker.outages == 0 and env.judge.by(CAND.model) == [name_of(10)]


def test_a_failed_shadow_verdict_is_a_result_and_is_not_tried_again(env):
    make_event(env.dir, 0)
    env.judge.plan = {(CAND.model, name_of(0)): "truncated: no complete answer"}
    env.trial()
    for _ in range(4):
        env.step()
        env.clock.forward(700)
    (row,) = env.rows()
    assert row["label"] is None and row["error"].startswith("truncated")
    assert env.judge.by(CAND.model) == [name_of(0)]
    result = shadow.compare(env.conn, CAND)
    assert (result["n"], result["judged"], result["failed"]) == (0, 1, 1)
    assert result["failures"][0]["error"].startswith("truncated")


def test_a_candidate_the_server_cannot_run_stores_nothing_and_leaves_production_alone(env):
    make_event(env.dir, 0)
    env.step()
    env.trial()
    env.judge.plan = {(CAND.model, name_of(minute)): "http: 404 model not found"
                      for minute in (0, 10)}
    env.trouble[CAND.model] = "http: 404 model 'qwen3.5:2b' not found"
    env.step()
    assert env.rows() == [] and env.worker.outages == 0
    assert db.get_status(env.conn)[shadow.STATUS_ERROR]["value"].startswith("http: 404")
    assert db.get_status(env.conn)["ollama_last_error"]["value"] == ""

    make_event(env.dir, 10)                          # production carries on
    assert env.step() == 1
    env.clock.forward(shadow.SERVER_WAIT_S[0] - 5)
    env.step()
    assert len(env.judge.by(CAND.model)) == 1        # still waiting
    env.clock.forward(10)
    env.step()
    assert len(env.judge.by(CAND.model)) == 2 and env.rows() == []

    env.judge.plan, env.trouble = {}, {}             # the model was installed
    env.clock.forward(shadow.SERVER_WAIT_S[1] + 1)
    env.step()
    assert len(env.rows()) == 1
    assert db.get_status(env.conn)[shadow.STATUS_ERROR]["value"] == ""


def test_a_timeout_with_a_healthy_server_is_the_events_result(env):
    make_event(env.dir, 0)
    env.step()
    env.trial()
    env.judge.plan = {(CAND.model, name_of(0)): "timeout: no reply in 120 s"}
    env.step()
    (row,) = env.rows()
    assert row["error"].startswith("timeout")
    assert shadow.STATUS_ERROR not in db.get_status(env.conn)   # no row just to say all is well


def test_changing_the_candidate_never_mixes_two_candidates(env):
    for minute in (0, 10):
        make_event(env.dir, minute)
    env.trial()
    env.judge.plan = {(CAND.model, name_of(10)): "drinking"}
    env.step()
    env.step()
    assert shadow.compare(env.conn, CAND)["n"] == 2

    other = shadow.Candidate(CAND.model, "frame-detailed-v1", False)   # same model, another prompt
    assert shadow.set_candidate(env.conn, other) is True
    assert shadow.config(env.conn) == shadow.Config(False, other, ts_of(-1))   # stopped
    assert env.rows() == []                           # the old candidate's rows are gone
    assert shadow.compare(env.conn, other)["n"] == 0
    assert shadow.set_candidate(env.conn, other) is False             # no change, no write

    shadow.start(env.conn, now=ts_of(-1))
    env.step()
    # Even a stray row of another configuration is not counted.
    stray = core.Verdict(model=CAND.model, prompt_id=CAND.prompt_id, thinking=True, label="other")
    judge.save_verdict(env.conn, 1, stray, shadow.RUN)
    result = shadow.compare(env.conn, other)
    assert result["n"] == 1 and result["matrix"]["no_cat"]["drinking"] == 1
    assert shadow.progress(env.conn, other, ts_of(-1))["done"] == 1


def test_an_answer_for_a_candidate_that_was_replaced_meanwhile_is_dropped(env):
    make_event(env.dir, 0)
    env.step()
    env.trial()
    other = shadow.Candidate("another:1b", CAND.prompt_id, False)

    def swap(model, event_dir):
        if model == CAND.model:
            shadow.set_candidate(env.conn, other)
    env.judge.hook = swap
    env.step()
    assert env.rows() == []


def test_the_trial_reaches_back_only_as_far_as_asked(env):
    for minute in (0, 10, 20):
        make_event(env.dir, minute)
    env.step()
    shadow.set_candidate(env.conn, CAND)
    shadow.start(env.conn, days=0, now=ts_of(15))    # new events only
    env.step()
    env.step()
    assert env.judge.by(CAND.model) == [name_of(20)]

    shadow.backfill(env.conn, days=1, now=ts_of(15))
    assert shadow.config(env.conn).since_ts == ts_of(15) - 86400
    shadow.backfill(env.conn, days=0.001, now=ts_of(15))        # never forwards
    assert shadow.config(env.conn).since_ts == ts_of(15) - 86400
    env.step()
    env.step()
    assert env.judge.by(CAND.model) == [name_of(20), name_of(10), name_of(0)]

    shadow.stop(env.conn)
    make_event(env.dir, 30)
    env.step()
    assert len(env.judge.by(CAND.model)) == 3 and len(env.rows()) == 3   # results are kept


def test_shadow_waits_while_the_camera_is_recording(env):
    make_event(env.dir, 0)
    env.step()
    env.trial()
    now = datetime.fromtimestamp(env.clock())
    recording = env.dir / "events" / now.strftime("%Y-%m-%d") / (now.strftime("%H%M%S") + ".open")
    recording.mkdir(parents=True)
    env.worker.frame_fn = lambda *a, **k: {"label": "drinking", "confidence": 1, "note": ""}
    env.step()
    assert env.judge.by(CAND.model) == []
    recording.rmdir()
    env.step()
    assert env.judge.by(CAND.model) == [name_of(0)]


# --- the comparison ----------------------------------------------------------------

def add(conn, minute, prod, cand, human=None, source="review", prod_ms=7000, cand_ms=3000,
        candidate=CAND, prod_model=PROD):
    """One event with a production verdict, a shadow verdict (a label, an
    error text, or None for not judged) and maybe the owner's label."""
    start = ts_of(minute)
    with conn:
        event_id = conn.execute(
            "INSERT INTO events(path, started_at, ended_at, start_ts, end_ts, n_frames, frames, "
            "ingested_at) VALUES(?,?,?,?,?,?,?,?)",
            (f"events/2026-12-07/{minute:06d}", "", "", start, start + 20, 1,
             '[{"file":"f_0000.jpg","t":0}]', start)).lastrowid
    judge.save_verdict(conn, event_id, core.Verdict(
        model=prod_model, prompt_id="frame-short-v1", thinking=False, label=prod,
        latency_ms=prod_ms))
    if cand is not None:
        v = core.Verdict(model=candidate.model, prompt_id=candidate.prompt_id,
                         thinking=candidate.thinking, latency_ms=cand_ms)
        if cand in core.LABELS:
            v.label = cand
        else:
            v.error = cand
        judge.save_verdict(conn, event_id, v, shadow.RUN)
    if human:
        with conn:
            conn.execute("INSERT INTO labels(event_id, label, source, updated_ts) VALUES(?,?,?,?)",
                         (event_id, human, source, start))
    return event_id


def small_trial(conn):
    """Eight events judged by both, one the candidate failed on, one it has
    not judged. Returns their ids by name."""
    return {
        "both_drink": add(conn, 0, "drinking", "drinking", "drinking", "blind", 6000, 2000),
        "cand_missed": add(conn, 1, "drinking", "sniffing", "drinking", "review", 7000, 3000),
        "cand_alarm": add(conn, 2, "no_cat", "drinking", "no_cat", "review", 8000, 4000),
        "prod_missed": add(conn, 3, "sniffing", "drinking", "drinking", "blind", 9000, 5000),
        "prod_alarm": add(conn, 4, "drinking", "other", "other", "review"),
        "both_wrong": add(conn, 5, "other", "sniffing", "no_cat", "review"),
        "unlabelled_same": add(conn, 6, "no_cat", "no_cat"),
        "unlabelled_differ": add(conn, 7, "no_cat", "other"),
        "failed": add(conn, 8, "no_cat", "invalid_json: {", "no_cat"),
        "not_judged": add(conn, 9, "drinking", None, "drinking"),
    }


def test_compare_counts_agreement_and_measures_both_against_the_labels():
    conn = db.connect(":memory:")
    ids = small_trial(conn)
    r = shadow.compare(conn, CAND)

    assert (r["n"], r["judged"], r["failed"]) == (8, 9, 1)
    assert r["agree"] == 2 and r["agree_pct"] == 25.0
    assert r["matrix"]["drinking"] == {"drinking": 1, "sniffing": 1, "other": 1, "no_cat": 0}
    assert r["matrix"]["no_cat"] == {"drinking": 1, "sniffing": 0, "other": 1, "no_cat": 1}
    assert sum(sum(row.values()) for row in r["matrix"].values()) == 8
    assert r["by_label"]["production"]["drinking"] == 3
    assert r["by_label"]["candidate"]["drinking"] == 3
    assert r["drinking"] == {"both": 1, "production_only": 2, "candidate_only": 2}

    truth = r["truth"]
    assert (truth["n"], truth["drinks"], truth["blind"], truth["review"]) == (6, 3, 2, 4)
    assert truth["production"] == {"found": 2, "missed": 1, "false_alarms": 1, "right": 3,
                                   "right_pct": 50.0, "found_pct": pytest.approx(66.67, abs=0.01)}
    assert truth["candidate"] == {"found": 2, "missed": 1, "false_alarms": 1, "right": 3,
                                  "right_pct": 50.0, "found_pct": pytest.approx(66.67, abs=0.01)}
    assert truth["split"] == {"production": 2, "candidate": 2, "neither": 1} and truth["split_n"] == 5

    assert r["latency"] == {"production_ms": 7000, "candidate_ms": 3000}
    assert r["n_disagreements"] == 6
    assert [d["id"] for d in r["disagreements"]] == [
        ids[k] for k in ("unlabelled_differ", "both_wrong", "prod_alarm", "prod_missed",
                         "cand_alarm", "cand_missed")]       # newest first
    by_id = {d["id"]: d for d in r["disagreements"]}
    assert by_id[ids["prod_missed"]]["right"] == "candidate"
    assert by_id[ids["cand_alarm"]]["right"] == "production"
    assert by_id[ids["both_wrong"]]["right"] == "neither"
    assert by_id[ids["unlabelled_differ"]]["right"] is None
    assert r["production_configs"] == [{"model": PROD, "prompt": "frame-short-v1",
                                        "thinking": False, "n": 8}]
    # Eight events and three labelled drinks: the page must say that this is thin.
    assert len(r["warnings"]) == 2
    assert "Only 8 events" in r["warnings"][0] and "Only 3 of the labelled" in r["warnings"][1]

    blind = shadow.compare(conn, CAND, blind_only=True)["truth"]
    assert (blind["n"], blind["drinks"]) == (2, 2)
    assert blind["production"]["found"] == 1 and blind["candidate"]["found"] == 2
    assert blind["split"] == {"production": 0, "candidate": 1, "neither": 0}
    conn.close()


def test_compare_uses_the_newest_production_verdict_and_says_when_setups_were_mixed():
    conn = db.connect(":memory:")
    first = add(conn, 0, "no_cat", "drinking")
    add(conn, 1, "drinking", "drinking", prod_model="older:1b")
    # Production judged the first event again later (a setting was changed).
    judge.save_verdict(conn, first, core.Verdict(model=PROD, prompt_id="frame-short-v1",
                                                 thinking=False, label="drinking"))
    r = shadow.compare(conn, CAND)
    assert r["agree"] == 2 and r["n_disagreements"] == 0
    assert {c["model"]: c["n"] for c in r["production_configs"]} == {PROD: 1, "older:1b": 1}
    assert any("None of these events has a label" in w for w in r["warnings"])
    conn.close()


def test_compare_stops_warning_once_there_is_enough():
    conn = db.connect(":memory:")
    for i in range(shadow.MIN_COMPARED):
        drink = i < shadow.MIN_LABELLED_DRINKS
        add(conn, i, "drinking" if drink else "no_cat", "drinking" if drink else "no_cat",
            "drinking" if drink else None)
    r = shadow.compare(conn, CAND)
    assert r["warnings"] == [] and r["agree_pct"] == 100.0
    assert shadow.compare(conn, shadow.Candidate("nobody:1b", "frame-short-v1", False))["n"] == 0
    conn.close()


# --- the page and the admin's controls ---------------------------------------------

ADMIN = ("jade", "correct horse battery")
SAM = ("sam", "another long password")


class Site:
    def __init__(self, tmp_path):
        self.data = tmp_path / "data"
        self.data.mkdir()
        self.db_path = self.data / "polo.db"
        self.app = create_app(db_path=self.db_path, data_dir=self.data,
                              ollama_url="http://127.0.0.1:9")
        self.conn = db.connect(self.db_path)
        auth.create_user(self.conn, *ADMIN, is_admin=True)
        auth.create_user(self.conn, *SAM, is_admin=False)
        self.admin = self.sign_in(*ADMIN)
        self.sam = self.sign_in(*SAM)

    def sign_in(self, name, password) -> TestClient:
        client = TestClient(self.app, follow_redirects=False)
        token = form_token(client.get("/login").text)
        assert client.post("/login", data={"username": name, "password": password,
                                           "csrf_token": token}).status_code == 303
        client.csrf = form_token(client.get("/account").text)
        return client

    def post(self, client, path, **data):
        return client.post(path, data={"csrf_token": client.csrf, **data})

    def setting(self, key):
        return db.get_setting(self.conn, key)


def form_token(html: str) -> str:
    return re.search(r'name="csrf_token" value="([^"]+)"', html).group(1)


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "SCRYPT_N", 2 ** 8)
    monkeypatch.setattr(auth, "_dummy", None)
    s = Site(tmp_path)
    yield s
    s.conn.close()
    s.app.state.pool.close()


CANDIDATE_FORM = {"model": CAND.model, "prompt": CAND.prompt_id}
POSTS = ("/shadow/candidate", "/shadow/start", "/shadow/stop", "/shadow/backfill",
         "/shadow/promote")


def test_page_renders_before_anything_is_set_up(site):
    for client in (site.admin, site.sam):
        r = client.get("/shadow", headers={"accept": "text/html"})
        assert r.status_code == 200
        assert "Nothing to compare yet" in r.text and "Not chosen" in r.text
        assert PROD in r.text                        # what is in use now
    assert 'action="/shadow/candidate"' in site.admin.get("/shadow").text
    html = site.sam.get("/shadow").text              # others can read, not change
    assert "<form" not in html.split('<main class="container">')[1].split("</main>")[0]
    partial = site.admin.get("/shadow/results").text
    assert "<html" not in partial and 'id="shadow-results"' in partial
    assert 'hx-trigger="polo:shadow from:body' in partial


def test_only_admins_can_change_the_trial(site):
    for path in POSTS:
        r = site.post(site.sam, path, days="7", confirm="yes", **CANDIDATE_FORM)
        assert r.status_code == 403, path
        assert site.admin.post(path, data=CANDIDATE_FORM).status_code == 403   # no CSRF token
    assert site.sam.get("/shadow/promote").status_code == 403
    assert site.conn.execute("SELECT COUNT(*) FROM settings WHERE key LIKE 'shadow%' "
                             "OR key LIKE 'judge%'").fetchone()[0] == 0


def test_admin_sets_a_candidate_starts_backfills_and_stops(site):
    r = site.post(site.admin, "/shadow/candidate", model="  ", prompt="nope")
    assert r.status_code == 400 and "Choose one of the listed prompts" in r.text
    r = site.post(site.admin, "/shadow/candidate", model=PROD, prompt="frame-short-v1")
    assert r.status_code == 400 and "nothing to compare" in r.text
    r = site.post(site.admin, "/shadow/start", days="7")
    assert r.status_code == 400 and "Choose a candidate first" in r.text
    assert shadow.config(site.conn).candidate is None

    r = site.post(site.admin, "/shadow/candidate", **CANDIDATE_FORM)
    assert r.status_code == 303 and r.headers["location"] == "/shadow?ok=candidate"
    assert shadow.config(site.conn) == shadow.Config(False, CAND, float("inf"))
    page = site.admin.get(r.headers["location"]).text
    assert "Candidate saved" in page and "Stopped" in page and CAND.model in page

    assert site.post(site.admin, "/shadow/start", days="99").status_code == 400
    assert site.post(site.admin, "/shadow/backfill", days="3").status_code == 400   # not started
    r = site.post(site.admin, "/shadow/start", days="7")
    assert r.status_code == 303
    cfg = shadow.config(site.conn)
    assert cfg.enabled and cfg.since_ts == pytest.approx(time.time() - 7 * 86400, abs=5)
    assert "Trial running" in site.admin.get("/shadow").text

    assert site.post(site.admin, "/shadow/backfill", days="0").status_code == 400
    assert site.post(site.admin, "/shadow/backfill", days="30").status_code == 303
    assert shadow.config(site.conn).since_ts == pytest.approx(time.time() - 30 * 86400, abs=5)
    assert site.post(site.admin, "/shadow/stop").status_code == 303
    assert not shadow.config(site.conn).enabled
    assert "Stopped" in site.admin.get("/shadow").text

    # A candidate with thinking on is a different candidate.
    site.post(site.admin, "/shadow/candidate", thinking="1", **CANDIDATE_FORM)
    assert shadow.config(site.conn).candidate == shadow.Candidate(CAND.model, CAND.prompt_id, True)


def test_page_shows_the_comparison_and_warns_when_it_is_thin(site):
    ids = small_trial(site.conn)
    shadow.set_candidate(site.conn, CAND)
    shadow.start(site.conn, now=ts_of(-1))
    db.set_status(site.conn, shadow.STATUS_ERROR, "http: 404 model not found")
    watcher = db.connect(site.db_path)
    before = watcher.execute("PRAGMA data_version").fetchone()[0]

    html = site.admin.get("/shadow").text
    assert "Too little to go on" in html and "Only 8 events" in html
    assert "The PC cannot run the candidate" in html and "404 model not found" in html
    assert "9</b> of 10 events" in html and "1 to go" in html            # progress
    assert "25%" in html and "2 of 8 events" in html                     # agreement
    assert "3.0 s" in html and "7.0 s" in html                           # median time per event
    assert "2 of 3" in html                                              # drinks found
    assert f'href="/events/{ids["prod_missed"]}"' in html
    assert f'href="/events/{ids["unlabelled_same"]}"' not in html        # they agreed there
    assert "the one in use was right 2 times, the candidate 2 times, neither 1 time" in html
    assert "The candidate failed on 1 event" in html
    assert 'href="/shadow/promote"' in html
    assert 'href="/shadow?labels=blind"' in html

    blind = site.sam.get("/shadow?labels=blind").text
    assert "2 labelled events, blind only" in blind and "2 of 2" in blind
    assert 'hx-get="/shadow/results?labels=blind"' in blind
    assert 'href="/shadow/promote"' not in blind                         # not an admin
    assert site.sam.get("/shadow/results").status_code == 200
    assert watcher.execute("PRAGMA data_version").fetchone()[0] == before   # reading writes nothing
    watcher.close()


def test_promotion_takes_an_explicit_confirmation(site):
    shadow.set_candidate(site.conn, CAND)
    shadow.start(site.conn, now=ts_of(-1))
    confirmed = {"confirm": "yes", "model": CAND.model, "prompt": CAND.prompt_id, "thinking": "0"}

    # Nothing compared yet: switching would be a guess, and is refused.
    assert site.admin.get("/shadow/promote").status_code == 409
    assert site.post(site.admin, "/shadow/promote", **confirmed).status_code == 409
    assert site.setting("judge_model") is None

    small_trial(site.conn)
    page = site.admin.get("/shadow/promote")
    assert page.status_code == 200
    assert "Switch to the candidate?" in page.text and 'name="confirm" value="yes" required' in page.text
    assert PROD in page.text and CAND.model in page.text and "Only 8 events" in page.text

    r = site.post(site.admin, "/shadow/promote", **{**confirmed, "confirm": ""})
    assert r.status_code == 400 and "Tick the box" in r.text
    r = site.post(site.admin, "/shadow/promote", **{**confirmed, "model": "something-else:1b"})
    assert r.status_code == 400 and "candidate was changed" in r.text
    r = site.post(site.admin, "/shadow/promote", **{**confirmed, "thinking": "1"})
    assert r.status_code == 400
    assert site.setting("judge_model") is None and shadow.config(site.conn).enabled

    before = time.time()
    r = site.post(site.admin, "/shadow/promote", **confirmed)
    assert r.status_code == 303 and r.headers["location"] == "/shadow?ok=promoted"
    assert (site.setting("judge_model"), site.setting("judge_prompt"),
            site.setting("judge_thinking")) == (CAND.model, CAND.prompt_id, "0")
    assert not shadow.config(site.conn).enabled                          # the trial stopped
    (record,) = shadow.promotions(site.conn)
    assert before - 1 <= record["ts"] <= time.time() + 1 and record["by"] == ADMIN[0]
    assert (record["model"], record["prompt"], record["thinking"]) == (CAND.model, CAND.prompt_id, False)
    assert record["was"] == {"model": PROD, "prompt": "frame-short-v1", "thinking": False}
    assert record["compared"] == 8

    # The worker now judges with the candidate.
    w = worker.Worker(site.conn, site.data, "http://pc", ping_fn=lambda url: None)
    assert w.settings() == worker.JudgeSettings(CAND.model, CAND.prompt_id, False)

    html = site.admin.get("/shadow?ok=promoted").text
    assert "Now in use" in html and "Earlier switches" in html and "Done." in html
    assert 'href="/shadow/promote"' not in html
    assert site.admin.get("/shadow/promote").status_code == 409          # nothing left to switch to
    assert site.post(site.admin, "/shadow/start", days="0").status_code == 400
    assert len(shadow.promotions(site.conn)) == 1
