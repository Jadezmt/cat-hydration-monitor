"""Tests for the several-cats feature: the list of cats, the identity step
after a verdict, a person's correction of the cat, the per-cat numbers, and
the pages (one cat: as before; several: each cat has its place).

The first half needs no web framework; the page tests are skipped where
FastAPI is not installed.
"""

import io
import json
import re
import time
from types import SimpleNamespace

import pytest
from PIL import Image

from polo import cats, core, db, sessions, stats
from polo.web import labeling

T0 = 1_800_000_000.0


@pytest.fixture
def conn(tmp_path):
    c = db.connect(tmp_path / "polo.db")
    yield c
    c.close()


def photo_bytes(size=(1200, 900), fmt="PNG", colour=(120, 120, 130)) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", size, colour).save(out, fmt)
    return out.getvalue()


def add_event(conn, start, label="drinking", cat_id=None, cat_note="", length=20.0,
              span=(None, None), device_id=1, frame_labels=None, path=None) -> int:
    """An event with a production verdict (label None: not judged yet)."""
    frames = [{"file": f"f_{i:04d}.jpg", "t": i * 0.5} for i in range(int(length * 2) + 1)]
    with conn:
        event_id = conn.execute(
            "INSERT INTO events(path, started_at, ended_at, start_ts, end_ts, n_frames, frames, "
            "ingested_at, device_id) VALUES(?,?,?,?,?,?,?,?,?)",
            (path or f"events/x/{int(start)}-{device_id}", "", "", start, start + length,
             len(frames), json.dumps(frames), start, device_id)).lastrowid
        if label:
            conn.execute(
                "INSERT INTO judgments(event_id, run, model, prompt_id, thinking, label, "
                "confidence, drink_start_s, drink_end_s, frame_labels, cat_id, cat_note, "
                "created_ts) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (event_id, "production", "m", "p", 0, label, 0.9, *span,
                 json.dumps(frame_labels or []), cat_id, cat_note, start))
    return event_id


def effective(conn, event_id):
    row = conn.execute("SELECT label, cat_id, source FROM event_effective WHERE event_id = ?",
                       (event_id,)).fetchone()
    return (row["label"], row["cat_id"], row["source"]) if row else None


def label_row(conn, event_id):
    return conn.execute("SELECT * FROM labels WHERE event_id = ?", (event_id,)).fetchone()


def session_rows(conn):
    return [(r["cat_id"], r["n_events"], r["duration_s"]) for r in conn.execute(
        "SELECT * FROM sessions ORDER BY start_ts")]


# --- the list of cats ---------------------------------------------------------

def test_add_rename_and_describe(conn):
    assert [(c["id"], c["name"], c["active"]) for c in cats.all_cats(conn)] == [(1, "Polo", 1)]
    mochi = cats.add(conn, "  Mochi   the  second ", " orange  tabby ")
    assert cats.get(conn, mochi)["name"] == "Mochi the second"
    assert cats.get(conn, mochi)["description"] == "orange tabby"
    assert cats.update(conn, mochi, name="Mochi") is True
    assert cats.update(conn, mochi, name="Mochi") is False          # nothing to write
    assert cats.update(conn, 1, description="solid grey") is True
    assert [c["name"] for c in cats.active_cats(conn)] == ["Polo", "Mochi"]
    for bad in (lambda: cats.add(conn, "mochi"),                    # names differ by more than case
                lambda: cats.update(conn, 1, name="MOCHI"),
                lambda: cats.add(conn, ""),
                lambda: cats.add(conn, "x" * (cats.NAME_MAX + 1)),
                lambda: cats.update(conn, 1, description="d" * (cats.DESCRIPTION_MAX + 1)),
                lambda: cats.update(conn, 99, name="Nobody")):
        with pytest.raises(cats.CatError):
            bad()
    assert [c["name"] for c in cats.all_cats(conn)] == ["Polo", "Mochi"]


def test_the_household_has_a_largest_size(conn):
    for i in range(cats.MAX_ACTIVE - 1):
        cats.add(conn, f"Cat {i}")
    with pytest.raises(cats.CatError, match="at most"):
        cats.add(conn, "One too many")


def test_a_cat_with_history_is_deactivated_and_one_without_is_deleted(conn, tmp_path):
    mochi = cats.add(conn, "Mochi")
    miso = cats.add(conn, "Miso")
    photo = cats.set_photo(conn, tmp_path, miso, photo_bytes())
    add_event(conn, T0, cat_id=mochi)
    assert cats.has_history(conn, mochi) and not cats.has_history(conn, miso)

    assert cats.remove(conn, tmp_path, miso) == "deleted"
    assert cats.get(conn, miso) is None and not (tmp_path / photo).exists()

    assert cats.remove(conn, tmp_path, mochi) == "deactivated"
    gone = cats.get(conn, mochi)
    assert gone["active"] == 0 and gone["name"] == "Mochi"           # its drinks keep their name
    assert conn.execute("SELECT cat_id FROM judgments").fetchone()[0] == mochi
    assert [c["id"] for c in cats.active_cats(conn)] == [1]
    # The site is about a cat: the last one stays.
    with pytest.raises(cats.CatError, match="only cat"):
        cats.remove(conn, tmp_path, 1)
    cats.reactivate(conn, mochi)
    assert [c["id"] for c in cats.active_cats(conn)] == [1, mochi]


def test_reference_photo_is_shrunk_re_encoded_and_replaced(conn, tmp_path):
    first = cats.set_photo(conn, tmp_path, 1, photo_bytes((1600, 1200)))
    assert first.startswith("cats/") and first.endswith(".jpg")
    with Image.open(tmp_path / first) as im:
        assert im.format == "JPEG" and max(im.size) == cats.PHOTO_MAX_SIDE
    assert cats.get(conn, 1)["photo"] == first
    second = cats.set_photo(conn, tmp_path, 1, photo_bytes((300, 200), "JPEG"))
    assert second != first                       # a new address: browsers cache /media for a week
    assert not (tmp_path / first).exists() and (tmp_path / second).exists()
    with Image.open(tmp_path / second) as im:
        assert im.size == (300, 200)             # small photos are not blown up
    cats.clear_photo(conn, tmp_path, 1)
    assert cats.get(conn, 1)["photo"] is None and not (tmp_path / second).exists()


def test_reference_photo_must_be_a_photo(conn, tmp_path, monkeypatch):
    for bad in (b"", b"<html>not a picture</html>", photo_bytes()[:200],
                photo_bytes((40, 30), "GIF"), photo_bytes((40, 30), "BMP")):
        with pytest.raises(cats.CatError):
            cats.set_photo(conn, tmp_path, 1, bad)
    monkeypatch.setattr(cats, "PHOTO_MAX_BYTES", 100)
    with pytest.raises(cats.CatError, match="too large"):
        cats.set_photo(conn, tmp_path, 1, photo_bytes())
    monkeypatch.setattr(cats, "PHOTO_MAX_BYTES", 10 ** 7)
    monkeypatch.setattr(cats, "PHOTO_MAX_PIXELS", 1000)
    with pytest.raises(cats.CatError, match="pixels"):
        cats.set_photo(conn, tmp_path, 1, photo_bytes())
    with pytest.raises(cats.CatError):
        cats.set_photo(conn, tmp_path, 99, photo_bytes())
    assert cats.get(conn, 1)["photo"] is None and not (tmp_path / "cats").exists()


# --- which cat is it? (the identity step) ----------------------------------------

class FakeAsk:
    """Stands in for judge.ask_json. `answer` is the reply to "which cat?",
    `coat` the reply to "describe this photo"; either may be an exception to
    raise. `calls` are the identity questions, `photo_calls` the others."""

    def __init__(self, answer=None, coat=None):
        self.answer = answer
        self.coat = coat
        self.calls = []
        self.photo_calls = []

    def __call__(self, model, prompt, image_paths, schema, *, ollama_url, timeout_s):
        call = SimpleNamespace(model=model, prompt=prompt, schema=schema,
                               images=[str(p) for p in image_paths],
                               ollama_url=ollama_url, timeout_s=timeout_s)
        about_photo = "coat" in schema["properties"]
        (self.photo_calls if about_photo else self.calls).append(call)
        reply = self.coat if about_photo else self.answer
        if isinstance(reply, Exception):
            raise reply
        return reply


def yes(key: str, note: str = "seen", keys: str = "AB") -> dict:
    """The model's reply: yes for cat `key` (or for none), no for the others."""
    return {"note": note, **{k: "yes" if k == key else "no" for k in keys}}


def fake_worker(conn, data_dir, ask):
    return SimpleNamespace(conn=conn, data_dir=data_dir, ask_fn=ask, ollama_url="http://pc",
                           settings=lambda: SimpleNamespace(model="the-model"))


FRAME_LABELS = [{"file": f"f_{i:04d}.jpg", "t": i * 2.0,
                 "label": ("no_cat", "sniffing", "drinking", "drinking", "drinking", "drinking",
                           "drinking", "no_cat")[i]} for i in range(8)]


def judged(conn, data_dir, label="drinking", frame_labels=FRAME_LABELS, files=True):
    """An event on disk with a stored verdict, as the worker has it when it
    calls cats.after_verdict. Returns (queue row, judgment id, verdict)."""
    event_id = add_event(conn, T0, label=label, path="events/2026-12-01/101500",
                         frame_labels=frame_labels)
    if files:
        folder = data_dir / "events/2026-12-01/101500"
        folder.mkdir(parents=True, exist_ok=True)
        for f in FRAME_LABELS:
            (folder / f["file"]).write_bytes(b"jpeg")
    verdict = core.Verdict(model="the-model", prompt_id="frame-short-v1", thinking=False,
                           label=label, frame_labels=frame_labels,
                           frames_used=[f["file"] for f in FRAME_LABELS])
    event = conn.execute("SELECT id, path FROM events WHERE id = ?", (event_id,)).fetchone()
    judgment_id = conn.execute("SELECT id FROM judgments WHERE event_id = ?",
                               (event_id,)).fetchone()[0]
    return event, judgment_id, verdict


def stored(conn, judgment_id):
    return tuple(conn.execute("SELECT cat_id, cat_note FROM judgments WHERE id = ?",
                              (judgment_id,)).fetchone())


def test_one_cat_gets_every_visit_without_asking_the_model(conn, tmp_path):
    ask = FakeAsk(yes("A"))
    event, judgment_id, verdict = judged(conn, tmp_path)
    cats.after_verdict(fake_worker(conn, tmp_path, ask), event, judgment_id, verdict)
    assert stored(conn, judgment_id) == (1, "") and ask.calls == []


@pytest.mark.parametrize("label", ["other", "no_cat"])
def test_no_cat_at_the_bowl_means_no_cat_and_no_question(conn, tmp_path, label):
    cats.add(conn, "Mochi", "orange tabby")
    ask = FakeAsk(yes("A"))
    event, judgment_id, verdict = judged(conn, tmp_path, label=label)
    cats.after_verdict(fake_worker(conn, tmp_path, ask), event, judgment_id, verdict)
    assert stored(conn, judgment_id) == (None, "") and ask.calls == []


def test_no_active_cat_does_nothing(conn, tmp_path):
    with conn:
        conn.execute("UPDATE cats SET active = 0")
    ask = FakeAsk(yes("A"))
    event, judgment_id, verdict = judged(conn, tmp_path)
    cats.after_verdict(fake_worker(conn, tmp_path, ask), event, judgment_id, verdict)
    assert stored(conn, judgment_id) == (None, "") and ask.calls == []


def test_several_cats_are_told_apart_by_a_second_call(conn, tmp_path):
    cats.update(conn, 1, description="Solid grey shorthair")
    mochi = cats.add(conn, "Mochi", "Orange tabby with white paws.")
    gone = cats.add(conn, "Gone", "left the household")
    add_event(conn, T0 - 5000, cat_id=gone)
    cats.remove(conn, tmp_path, gone)
    cats.set_photo(conn, tmp_path, mochi, photo_bytes((64, 48)))
    ask = FakeAsk(yes("B", "  An orange cat with\nwhite paws. "))
    event, judgment_id, verdict = judged(conn, tmp_path)
    cats.after_verdict(fake_worker(conn, tmp_path, ask), event, judgment_id, verdict)
    assert stored(conn, judgment_id) == (mochi, "An orange cat with white paws.")

    (call,) = ask.calls                                  # exactly one more call per event
    assert ask.photo_calls == []                         # Mochi has a description: no need
    assert call.model == "the-model" and call.ollama_url == "http://pc"
    # Three frames the verdict called drinking, spread over them: never the
    # empty frames at either end, and no reference photo (see polo.cats).
    folder = str(tmp_path / "events/2026-12-01/101500")
    assert call.images == [f"{folder}/f_0002.jpg", f"{folder}/f_0004.jpg", f"{folder}/f_0006.jpg"]
    # Each active cat is described; the one that left is not offered.
    assert "Cat A is called Polo. It looks like this: Solid grey shorthair." in call.prompt
    assert "Cat B is called Mochi. It looks like this: Orange tabby with white paws." in call.prompt
    assert "The 3 photos were taken by the camera at the water bowl" in call.prompt
    assert "Gone" not in call.prompt and "reference photo" not in call.prompt
    # A yes or no for each cat, in the prompt and in the schema the answer must fit.
    assert '"A": "<yes or no: is it Polo?>", "B": "<yes or no: is it Mochi?>"' in call.prompt
    assert "Say no for every cat" in call.prompt
    assert call.schema["properties"]["A"]["enum"] == ["yes", "no"]
    assert call.schema["required"] == ["note", "A", "B"]


def test_the_identity_question_is_not_the_drinking_prompt():
    """The validated drinking prompt must not grow: the identity text lives in
    polo.cats alone and none of it is in any of the judge's prompts."""
    from polo import judge
    prompt, _schema, _keys = cats.identity_question(
        [{"id": 1, "name": "Polo", "description": "grey"},
         {"id": 2, "name": "Mochi", "description": "orange"}], 3)
    for strategy in judge.PROMPTS.values():
        text = strategy.prompt() if strategy.mode == "per_frame" else ""
        assert "Cat A" not in text and "is it Polo" not in text
        assert text == "" or text not in prompt
    assert cats.IDENTITY_PROMPT_ID not in judge.PROMPTS
    assert cats.PHOTO_WORDS_PROMPT_ID not in judge.PROMPTS


@pytest.mark.parametrize("answer, note_start", [
    (yes(None, "Only a tail is in view."), "Only a tail is in view."),     # fits no cat
    ({"note": "", "A": "No", "B": "no"}, cats.NO_REASON),
    ({"note": "A grey cat.", "A": "yes", "B": "yes"}, "A grey cat. (fits Polo and Mochi alike)"),
    (RuntimeError("timeout: no answer within 60 s"), cats.NOT_ASKED + "timeout"),
    ({"note": "a cat", "A": "yes", "B": "maybe"}, cats.NOT_ASKED),   # not yes or no
    ({"note": "a cat", "A": "yes"}, cats.NOT_ASKED),                 # no answer for Mochi
    ({"note": "a cat", "cat": "A"}, cats.NOT_ASKED),                 # the old answer format
    ("B", cats.NOT_ASKED),                                           # not an object
])
def test_no_single_yes_or_any_failure_leaves_the_cat_unknown_and_never_raises(conn, tmp_path,
                                                                              answer, note_start):
    cats.update(conn, 1, description="Solid grey")
    cats.add(conn, "Mochi", "Orange tabby")
    ask = FakeAsk(answer)
    event, judgment_id, verdict = judged(conn, tmp_path)
    cats.after_verdict(fake_worker(conn, tmp_path, ask), event, judgment_id, verdict)   # no raise
    cat_id, note = stored(conn, judgment_id)
    assert cat_id is None and note.startswith(note_start) and len(note) <= cats.CAT_NOTE_MAX
    assert len(ask.calls) == 1
    # The verdict itself is untouched.
    assert conn.execute("SELECT label, error FROM judgments WHERE id = ?",
                        (judgment_id,)).fetchone()[:] == ("drinking", None)


def test_a_reference_photo_counts_through_the_models_words_for_it(conn, tmp_path):
    """On real frames the model did not match a cat to a photo sent along with
    the question, so a photo is put into words once and the words are used."""
    mochi = cats.add(conn, "Mochi", "Orange tabby")
    photo = cats.set_photo(conn, tmp_path, 1, photo_bytes((64, 48)))     # Polo: a photo, no words
    polo = cats.get(conn, 1)
    assert cats.photo_words(conn, polo) == "" and cats.words_for(conn, polo) == ""
    ask = FakeAsk(yes("A", "A grey cat."), coat={"coat": " A solid grey coat,\n no markings. "})
    event, judgment_id, verdict = judged(conn, tmp_path)
    worker = fake_worker(conn, tmp_path, ask)
    cats.after_verdict(worker, event, judgment_id, verdict)
    assert stored(conn, judgment_id) == (1, "A grey cat.")
    # The photo was described first, on its own, and the words went into the question.
    (about_photo,) = ask.photo_calls
    assert about_photo.images == [str(tmp_path / photo)] and about_photo.prompt == cats.PHOTO_WORDS_PROMPT
    assert "Cat A is called Polo. It looks like this: A solid grey coat, no markings." \
        in ask.calls[0].prompt
    assert str(tmp_path / photo) not in ask.calls[0].images
    assert cats.photo_words(conn, polo) == "A solid grey coat, no markings."
    # Once per photo, not once per event.
    cats.after_verdict(worker, event, judgment_id, verdict)
    assert len(ask.photo_calls) == 1 and len(ask.calls) == 2
    # The owner's own description wins over the model's words for the photo.
    cats.update(conn, 1, description="Grey, with a nick in the left ear")
    cats.after_verdict(worker, event, judgment_id, verdict)
    assert "It looks like this: Grey, with a nick in the left ear." in ask.calls[-1].prompt
    assert "no markings" not in ask.calls[-1].prompt
    # A new photo needs new words; no photo, no words.
    cats.update(conn, 1, description="")
    cats.set_photo(conn, tmp_path, 1, photo_bytes((64, 48)))
    assert cats.photo_words(conn, cats.get(conn, 1)) == ""
    cats.after_verdict(worker, event, judgment_id, verdict)
    assert len(ask.photo_calls) == 2
    cats.clear_photo(conn, tmp_path, 1)
    assert conn.execute("SELECT COUNT(*) FROM settings WHERE key LIKE 'cat_photo_words:%'") \
        .fetchone()[0] == 0
    assert mochi == 2


def test_a_photo_that_cannot_be_described_does_not_stand_in_for_words(conn, tmp_path):
    mochi = cats.add(conn, "Mochi")
    cats.set_photo(conn, tmp_path, 1, photo_bytes((64, 48)))
    cats.set_photo(conn, tmp_path, mochi, photo_bytes((64, 48)))
    event, judgment_id, verdict = judged(conn, tmp_path)
    # Both cats have only a photo and the model cannot be reached: not asked on photos alone.
    ask = FakeAsk(yes("A"), coat=RuntimeError("network: connection refused"))
    cats.after_verdict(fake_worker(conn, tmp_path, ask), event, judgment_id, verdict)
    cat_id, note = stored(conn, judgment_id)
    assert cat_id is None and note.startswith(cats.NOT_ASKED) and "could not be described" in note
    assert ask.calls == [] and len(ask.photo_calls) == 2
    # An answer without words is no description either.
    ask = FakeAsk(yes("A"), coat={"coat": "  "})
    cats.after_verdict(fake_worker(conn, tmp_path, ask), event, judgment_id, verdict)
    assert stored(conn, judgment_id)[0] is None and ask.calls == []
    # One cat with words is asked about alone: yes is that cat, no is unknown.
    cats.update(conn, mochi, description="Orange tabby")
    ask = FakeAsk({"note": "A grey cat.", "A": "no"}, coat=RuntimeError("network: refused"))
    cats.after_verdict(fake_worker(conn, tmp_path, ask), event, judgment_id, verdict)
    assert stored(conn, judgment_id) == (None, "A grey cat.")
    assert "Polo" not in ask.calls[0].prompt and ask.calls[0].schema["required"] == ["note", "A"]
    ask = FakeAsk({"note": "An orange cat.", "A": "yes"}, coat=RuntimeError("network: refused"))
    cats.after_verdict(fake_worker(conn, tmp_path, ask), event, judgment_id, verdict)
    assert stored(conn, judgment_id) == (mochi, "An orange cat.")


def test_the_question_goes_through_the_judges_single_call(conn, tmp_path, monkeypatch):
    """With the worker's real ask_fn (judge.ask_json) and only the HTTP call
    faked: both requests carry the judge's own settings (num_ctx above all, or
    the server would reload the model), reasoning off, and the right images."""
    from polo import judge
    mochi = cats.add(conn, "Mochi")
    cats.update(conn, 1, description="Solid grey")
    cats.set_photo(conn, tmp_path, mochi, photo_bytes((64, 48)))
    event, judgment_id, verdict = judged(conn, tmp_path)
    for f in FRAME_LABELS:
        Image.new("RGB", (64, 48), "grey").save(tmp_path / event["path"] / f["file"], "JPEG")
    sent = []

    def fake_call(url, body, timeout_s):
        sent.append(SimpleNamespace(url=url, body=body, timeout_s=timeout_s))
        content = '{"coat": "Orange with darker stripes."}' if "coat" in body["format"]["properties"] \
            else '{"note": "An orange cat.", "A": "no", "B": "yes"}'
        return {"message": {"content": content}, "done_reason": "stop"}

    monkeypatch.setattr(judge, "call_ollama", fake_call)
    cats.after_verdict(fake_worker(conn, tmp_path, judge.ask_json), event, judgment_id, verdict)
    assert stored(conn, judgment_id) == (mochi, "An orange cat.")
    about_photo, which_cat = sent
    for request in sent:
        body = request.body
        assert request.url == "http://pc" and body["model"] == "the-model" and body["think"] is False
        assert body["options"]["num_ctx"] == judge.NUM_CTX and body["options"]["temperature"] == 0
    assert len(about_photo.body["messages"][0]["images"]) == 1
    (message,) = which_cat.body["messages"]
    assert len(message["images"]) == 3
    assert message["content"].startswith("More than one cat lives in this home")
    assert "It looks like this: Orange with darker stripes." in message["content"]
    assert which_cat.body["format"]["properties"]["B"]["enum"] == ["yes", "no"]
    # A reply cut off by the token cap is a failure like any other.
    monkeypatch.setattr(judge, "call_ollama", lambda *a: {"message": {"content": '{"note": "An'},
                                                          "done_reason": "length"})
    cats.after_verdict(fake_worker(conn, tmp_path, judge.ask_json), event, judgment_id, verdict)
    assert stored(conn, judgment_id)[0] is None
    assert stored(conn, judgment_id)[1].startswith(cats.NOT_ASKED + "truncated")


def test_the_model_is_not_asked_when_it_has_nothing_to_go_by(conn, tmp_path):
    cats.add(conn, "Mochi")                                # neither cat is described
    ask = FakeAsk(yes("A"))
    event, judgment_id, verdict = judged(conn, tmp_path)
    worker = fake_worker(conn, tmp_path, ask)
    cats.after_verdict(worker, event, judgment_id, verdict)
    cat_id, note = stored(conn, judgment_id)
    assert cat_id is None and note.startswith(cats.NOT_ASKED) and "description" in note
    # One description is enough to ask; frames that are gone are not.
    cats.update(conn, 1, description="grey")
    for f in FRAME_LABELS:
        (tmp_path / "events/2026-12-01/101500" / f["file"]).unlink()
    cats.after_verdict(worker, event, judgment_id, verdict)
    assert stored(conn, judgment_id)[1].startswith(cats.NOT_ASKED) and ask.calls == []


def test_a_broken_worker_cannot_make_the_identity_step_raise(conn, tmp_path):
    event, judgment_id, verdict = judged(conn, tmp_path)
    cats.after_verdict(SimpleNamespace(), event, judgment_id, verdict)
    cats.after_verdict(fake_worker(conn, tmp_path, None), {"id": 1}, judgment_id, verdict)


def test_frames_for_the_question():
    pick = cats.identity_frames
    assert pick("drinking", FRAME_LABELS, []) == ["f_0002.jpg", "f_0004.jpg", "f_0006.jpg"]
    assert pick("sniffing", FRAME_LABELS, []) == ["f_0001.jpg"]
    # A verdict without per-frame labels of its own kind: any frame with a cat
    # at the bowl, then whatever the verdict was made from.
    assert pick("sniffing", [f for f in FRAME_LABELS if f["label"] != "sniffing"], []) == \
        ["f_0002.jpg", "f_0004.jpg", "f_0006.jpg"]
    assert pick("drinking", [], ["a.jpg", "b.jpg"]) == ["a.jpg", "b.jpg"]
    assert pick("drinking", [], ["a", "b", "c", "d", "e"], n=1) == ["c"]
    assert pick("drinking", None, None) == []


def test_the_worker_names_the_cat_before_it_rebuilds_sessions(tmp_path):
    """Through the real worker: two drinks a few seconds apart by two cats are
    two sessions, because the cat is known when sessions are rebuilt."""
    worker_module = pytest.importorskip("polo.worker")
    from datetime import datetime, timedelta
    from polo import ingest, retention
    ingest._seen.clear()
    retention._sizes.clear()
    conn = db.connect(":memory:")
    cats.update(conn, 1, description="grey")
    mochi = cats.add(conn, "Mochi", "orange")
    start = datetime.now().astimezone().replace(microsecond=0) - timedelta(minutes=5)
    for offset in (0, 30):                                  # 30 s apart: one session if one cat
        t = start + timedelta(seconds=offset)
        folder = tmp_path / "events" / t.strftime("%Y-%m-%d") / t.strftime("%H%M%S")
        folder.mkdir(parents=True)
        frames = []
        for i in range(4):
            (folder / f"f_{i:04d}.jpg").write_bytes(b"x")
            frames.append({"file": f"f_{i:04d}.jpg", "score": 0.1,
                           "time": (t + timedelta(seconds=i * 0.5)).isoformat(timespec="milliseconds")})
        (folder / "event.json").write_text(json.dumps({
            "start": frames[0]["time"], "end": frames[-1]["time"], "closed_by": "quiet",
            "peak_score": 0.1, "frames": frames}))

    def judge_fn(event_dir, *, model, prompt_id, thinking, ollama_url, timeout_s):
        files = sorted(p.name for p in event_dir.glob("*.jpg"))
        return core.Verdict(model=model, prompt_id=prompt_id, thinking=thinking, label="drinking",
                            confidence=0.9, frames_used=files, latency_ms=10,
                            frame_labels=[{"file": f, "t": 0.0, "label": "drinking"} for f in files])

    asked = []

    def ask_fn(model, prompt, image_paths, schema, *, ollama_url, timeout_s):
        asked.append(str(image_paths[0]))
        # The worker judges newest first: the later drink is Mochi's.
        return yes("B" if len(asked) == 1 else "A")

    w = worker_module.Worker(conn, tmp_path, "http://pc", judge_fn=judge_fn,
                             ping_fn=lambda url: None, check_fn=lambda model, url: None,
                             ask_fn=ask_fn)
    assert w.step() == 2 and len(asked) == 2
    assert [r["cat_id"] for r in conn.execute("SELECT cat_id FROM judgments ORDER BY event_id")] \
        == [1, mochi]
    assert sorted(r[0] for r in conn.execute("SELECT cat_id FROM sessions")) == [1, mochi]
    conn.close()


# --- a person's correction ------------------------------------------------------

def test_with_one_cat_a_label_for_a_cat_at_the_bowl_gets_that_cat(conn):
    drink = add_event(conn, T0, label="other")
    sniff = add_event(conn, T0 + 100, label=None)
    nothing = add_event(conn, T0 + 200, label="drinking", cat_id=1)
    labeling.save_review(conn, [drink], "drinking", user_id=None)
    labeling.save_blind(conn, sniff, "sniffing")
    labeling.save_review(conn, [nothing], "no_cat")
    assert [label_row(conn, e)["cat_id"] for e in (drink, sniff, nothing)] == [1, 1, None]
    assert effective(conn, drink) == ("drinking", 1, "human")
    assert effective(conn, nothing) == ("no_cat", None, "human")
    assert session_rows(conn) == [(1, 1, 20.0)]


def test_with_several_cats_an_unnamed_cat_leaves_the_models_answer(conn):
    mochi = cats.add(conn, "Mochi")
    named = add_event(conn, T0, cat_id=mochi, span=(2.0, 12.0))
    unknown = add_event(conn, T0 + 500, cat_id=None, cat_note="too dark")
    missed = add_event(conn, T0 + 900, label="other")
    labeling.save_review(conn, [named, unknown, missed], "drinking")
    assert [label_row(conn, e)["cat_id"] for e in (named, unknown, missed)] == [None, None, None]
    assert effective(conn, named) == ("drinking", mochi, "human")
    assert effective(conn, unknown) == ("drinking", None, "human")
    assert effective(conn, missed) == ("drinking", None, "human")
    assert session_rows(conn) == [(mochi, 1, 10.0), (None, 1, 20.0), (None, 1, 20.0)]
    # A blind label names no cat either.
    blind = add_event(conn, T0 + 1300, label=None)
    labeling.save_blind(conn, blind, "drinking")
    assert label_row(conn, blind)["cat_id"] is None

    # Naming the cat with the answer stores it, and it wins over the model.
    labeling.save_review(conn, [named], "sniffing", cat_id=1)
    assert effective(conn, named) == ("sniffing", 1, "human")
    # A later change of the label alone keeps the cat the person chose...
    labeling.save_review(conn, [named], "drinking")
    assert effective(conn, named) == ("drinking", 1, "human")
    # ...and a label without a cat at the bowl has none.
    labeling.save_review(conn, [named], "other")
    assert label_row(conn, named)["cat_id"] is None
    # The same label again, now with a cat: only the cat changes.
    labeling.save_review(conn, [unknown], "drinking", cat_id=mochi)
    assert effective(conn, unknown) == ("drinking", mochi, "human")
    with pytest.raises(labeling.LabelError, match="cat does not exist"):
        labeling.save_review(conn, [missed], "drinking", cat_id=99)


def test_changing_only_the_cat_keeps_the_label_and_the_span(conn):
    mochi = cats.add(conn, "Mochi")
    a = add_event(conn, T0, cat_id=1, span=(3.0, 15.0))
    b = add_event(conn, T0 + 40, cat_id=None, span=(1.0, 9.0), cat_note="too dark")
    sniff = add_event(conn, T0 + 500, label="sniffing", cat_id=1)
    sessions.rebuild(conn)
    assert session_rows(conn) == [(1, 1, 12.0), (None, 1, 8.0)]

    # No label yet: a review label is created that repeats the model's answer.
    assert labeling.set_cat(conn, [b], 1, user_id=None) == 1
    row = label_row(conn, b)
    assert (row["label"], row["source"], row["drink_start_s"], row["drink_end_s"], row["cat_id"]) \
        == ("drinking", "review", 1.0, 9.0, 1)
    assert session_rows(conn) == [(1, 2, 20.0)]            # the two clips are one drink of Polo's
    labeling.set_cat(conn, [a, b], mochi)
    assert session_rows(conn) == [(mochi, 2, 20.0)]        # same length, other cat
    labeling.set_cat(conn, [sniff], mochi)
    assert effective(conn, sniff) == ("sniffing", mochi, "human")
    assert labeling.set_cat(conn, [sniff], mochi) == 0     # nothing to write

    # An existing label keeps everything but the cat; a blind one stays blind.
    blind = add_event(conn, T0 + 900, label=None)
    labeling.save_blind(conn, blind, "drinking", 2.0, 6.0)
    before = dict(label_row(conn, blind))
    labeling.set_cat(conn, [blind], mochi)
    after = dict(label_row(conn, blind))
    assert after.pop("cat_id") == mochi and before.pop("cat_id") is None and after == before

    # Removing the person's answer hands the event, cat included, back to the model.
    labeling.clear(conn, b)
    assert effective(conn, b) == ("drinking", None, "model")


def test_only_a_cat_at_the_bowl_can_be_given_a_cat(conn):
    cats.add(conn, "Mochi")
    other = add_event(conn, T0, label="other")
    waiting = add_event(conn, T0 + 100, label=None)
    corrected = add_event(conn, T0 + 200, label="drinking", cat_id=1)
    labeling.save_review(conn, [corrected], "no_cat")
    for event in (other, waiting, corrected):
        with pytest.raises(labeling.LabelError, match="at the bowl"):
            labeling.set_cat(conn, [event], 2)
    with pytest.raises(labeling.LabelError, match="cat does not exist"):
        labeling.set_cat(conn, [other], 99)
    with pytest.raises(labeling.LabelError, match="no longer exists"):
        labeling.set_cat(conn, [999], 2)
    assert label_row(conn, other) is None and label_row(conn, waiting) is None


# --- numbers per cat ----------------------------------------------------------------

def today_at(seconds: float) -> float:
    return stats.day_start(stats.local_date(time.time())) + seconds


def days_ago_at(days: int, seconds: float) -> float:
    """`seconds` after local midnight, `days` calendar days ago (not days of
    24 hours: the clocks may have changed in between)."""
    from datetime import timedelta
    return stats.day_start(stats.local_date(time.time()) - timedelta(days=days)) + seconds


def test_numbers_for_one_cat_for_all_and_for_the_unidentified(conn):
    mochi = cats.add(conn, "Mochi")
    add_event(conn, today_at(600), cat_id=1)
    add_event(conn, today_at(4000), cat_id=mochi, length=30.0)
    add_event(conn, today_at(8000), cat_id=None)
    add_event(conn, today_at(9000), label="sniffing", cat_id=mochi)
    add_event(conn, today_at(9500), label="sniffing", cat_id=None)
    sessions.rebuild(conn)
    now, day = today_at(10000), stats.local_date(time.time())
    count = lambda who: stats.today(conn, now, who)["count"]                   # noqa: E731
    assert (count(None), count(1), count(mochi), count(stats.UNIDENTIFIED)) == (3, 1, 1, 1)
    assert stats.today(conn, now, stats.UNIDENTIFIED)["last_start_ts"] == today_at(8000)
    assert [s["cat_id"] for s in stats.recent_sessions(conn, now=now,
                                                       cat_id=stats.UNIDENTIFIED)] == [None]
    daily = lambda who: stats.daily(conn, day, day, cat_id=who)[0]             # noqa: E731
    assert (daily(None)["count"], daily(mochi)["count"], daily(mochi)["drinking_s"]) == (3, 1, 30.0)
    # Visits follow the cat too: Mochi came twice and drank once.
    assert (daily(mochi)["visits"], daily(mochi)["visits_no_drink"]) == (2, 1)
    assert stats.visit_share(conn, day, day, cat_id=stats.UNIDENTIFIED)["visits"] == 2
    assert stats.by_hour(conn, day, day, mochi)[1]["count"] == 1
    assert stats.heatmap(conn, day, day, 1)["max"] == 1
    assert stats.duration_histogram(conn, day, day, mochi)["median_s"] == 30.0
    assert stats.longest_gap(conn, day, day, mochi) is None                    # one drink only
    assert stats.longest_gap(conn, day, day)["gap_s"] == 8000 - 4030
    assert [(r["cat_id"], r["count"], r["drinking_s"]) for r in stats.by_cat(conn, day, day)] == \
        [(1, 1, 20.0), (mochi, 1, 30.0), (None, 1, 20.0)]


def test_overlapping_drinks_of_two_cats_are_not_a_negative_gap(conn):
    mochi = cats.add(conn, "Mochi")
    add_event(conn, today_at(600), cat_id=1, length=60.0)
    add_event(conn, today_at(620), cat_id=mochi, length=10.0)
    add_event(conn, today_at(700), cat_id=mochi, length=10.0)
    sessions.rebuild(conn, gap_s=5)
    day = stats.local_date(time.time())
    assert stats.longest_gap(conn, day, day) == \
        {"gap_s": 40.0, "from_ts": today_at(660), "to_ts": today_at(700)}


def test_a_new_cats_normal_day_starts_with_its_own_first_drink(conn):
    """Days before a cat joined must not count as days on which it drank nothing."""
    mochi = cats.add(conn, "Mochi")
    for day in range(1, 9):
        add_event(conn, days_ago_at(day, 3600), cat_id=1)
    for day in range(1, 4):                                 # Mochi was first seen 3 days ago
        add_event(conn, days_ago_at(day, 7200), cat_id=mochi)
        add_event(conn, days_ago_at(day, 9000), cat_id=mochi)
    sessions.rebuild(conn)
    now = today_at(36000)
    assert stats.usual(conn, now, cat_id=1)["days_used"] == 7
    usual = stats.usual(conn, now, cat_id=mochi)
    assert usual["days_used"] == 2 and usual["count_full"] == 2.0     # not 6 drinks over 7 days
    assert stats.compare(stats.today(conn, now, mochi), usual)["state"] == "no_baseline"
    nobody = cats.add(conn, "Nobody yet")
    assert stats.usual(conn, now, cat_id=nobody)["days_used"] == 0


def test_how_the_model_did_at_telling_cats_apart(conn):
    mochi = cats.add(conn, "Mochi")
    day = stats.local_date(time.time())
    add_event(conn, today_at(100), cat_id=1)                                   # one-cat era: no note
    right = add_event(conn, today_at(200), cat_id=1, cat_note="grey")
    wrong = add_event(conn, today_at(300), cat_id=1, cat_note="grey")
    unsure = add_event(conn, today_at(400), cat_id=None, cat_note="too dark")
    add_event(conn, today_at(500), cat_id=mochi, cat_note="orange")
    add_event(conn, today_at(600), cat_id=None, cat_note=cats.NOT_ASKED + "timeout")
    add_event(conn, today_at(700), label="other")
    labeling.set_cat(conn, [right], 1)
    labeling.set_cat(conn, [wrong, unsure], mochi)
    assert stats.cat_metrics(conn, day, day) == {
        "asked": 4, "named": 3, "unknown": 1, "not_asked": 1, "checked": 3, "agreed": 1,
        "corrected": 2}


# --- the pages ------------------------------------------------------------------------

@pytest.fixture
def web(tmp_path, monkeypatch):
    """A site with a signed-in admin: (site, admin client), from tests/test_web.py."""
    pytest.importorskip("fastapi")
    import test_web
    from polo import auth
    monkeypatch.setattr(auth, "SCRYPT_N", 2 ** 8)
    monkeypatch.setattr(auth, "_dummy", None)
    site = test_web.Site(tmp_path)
    site.add_user(*test_web.ADMIN, admin=True)
    admin = site.client()
    assert test_web.sign_in(admin).status_code == 303
    admin.csrf = test_web.form_token(admin.get("/account").text)
    admin.htmx = {"X-CSRF-Token": admin.csrf, "HX-Request": "true"}
    yield SimpleNamespace(site=site, admin=admin, conn=site.conn, data=site.data,
                          sign_in=test_web.sign_in)
    site.conn.close()
    site.app.state.pool.close()


def a_week(conn, second_cat=None):
    """Drinks on each of the last 8 days and today; with `second_cat`, every
    other one is that cat's and one today is nobody's."""
    now = time.time()
    ids = []
    for day in range(8, -1, -1):
        for i, hour in enumerate((1, 2, 3)):
            start = days_ago_at(day, hour * 600)
            if start > now - 60:
                continue
            cat_id, note = 1, ""
            if second_cat:
                cat_id, note = (1, "grey") if i != 1 else (second_cat, "orange")
                if day == 0 and i == 2:
                    cat_id, note = None, "too dark to tell"
            ids.append(add_event(conn, start, cat_id=cat_id, cat_note=note))
    sessions.rebuild(conn)
    return ids


MULTI_ONLY = ("cat-card", "cat-tag", "Which cat", "seg-cats", "Not identified", "Cat by cat",
              "Telling the cats apart", "/sessions/cat", "?cat=", "device-tag")


def test_with_one_cat_no_page_mentions_cats(web):
    """The one-cat site is the site as it was: no cat names next to drinks, no
    filters by cat, nothing to choose."""
    ids = a_week(web.conn)
    for path in ("/", "/home/live", "/sessions", "/events", "/analytics", "/label",
                 f"/events/{ids[-1]}", f"/sessions/by-event/{ids[-1]}", "/?cat=1",
                 "/sessions?cat=none", "/analytics?cat=1", "/events?cat=none"):
        r = web.admin.get(path, headers={"accept": "text/html"})
        assert r.status_code == 200, path
        for word in MULTI_ONLY:
            assert word not in r.text, (path, word)
    home = web.admin.get("/").text
    assert '<section class="card hero" aria-label="Today">' in home
    assert 'data-refresh="/home/live"' in home and "<title>Polo today" in home
    # A filter by cat means nothing here and is ignored, not an empty page.
    assert web.admin.get("/sessions?cat=none").text.count('class="row session-row"') >= 20
    # The cat is still managed somewhere.
    assert "Polo" in web.admin.get("/cats").text
    assert 'name="cat_name" value="Polo"' in web.admin.get("/settings").text


def test_home_shows_each_cat_first_and_the_unidentified_drinks(web):
    mochi = cats.add(web.conn, "Mochi", "orange tabby")
    a_week(web.conn, second_cat=mochi)
    home = web.admin.get("/").text
    assert "<title>Polo and Mochi today" in home
    assert 'class="card hero"' not in home
    cards = re.findall(r'<a class="card cat-card cat-c(\d)[^"]*" href="([^"]+)"', home)
    assert cards == [("1", "/?cat=1"), ("2", f"/?cat={mochi}")]
    # The cats come before the charts.
    assert home.index("cat-card") < home.index("Today against a normal day")
    if "could not be matched to a cat" in home:            # (not in the first minutes of a day)
        assert 'href="/sessions?cat=none"' in home
    assert "all cats together" in home

    one = web.admin.get(f"/?cat={mochi}").text
    assert f'data-refresh="/home/live?cat={mochi}"' in one and "is-picked" in one
    assert f'href="/sessions?cat={mochi}"' in one
    live = web.admin.get(f"/home/live?cat={mochi}", headers={"HX-Request": "true"}).text
    assert live.startswith("<div") and f'data-refresh="/home/live?cat={mochi}"' in live
    # The detail is Mochi's alone: Mochi has one drink a day, the household three.
    weekly = lambda html: re.findall(r"<b>(\d+)</b>(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)", html)  # noqa: E731
    assert set(weekly(one)) == {"1"} and set(weekly(home)) == {"3"}
    # Nonsense, an unknown cat and a cat that left fall back to all cats.
    cats.remove(web.conn, web.data, cats.add(web.conn, "Third", "x"))
    for value in ("abc", "99", "none"):
        assert 'data-refresh="/home/live"' in web.admin.get(f"/?cat={value}").text


def test_home_warns_about_the_cat_that_drinks_too_little(web):
    mochi = cats.add(web.conn, "Mochi", "orange tabby")
    now = time.time()
    if now - stats.day_start(stats.local_date(now)) < 3 * 3600:
        pytest.skip("too early in the day for a comparison")
    for day in range(1, 9):                          # both cats drink three times every morning
        for cat_id in (1, mochi):
            for k in range(3):
                add_event(web.conn, days_ago_at(day, 600 * (k + 1) + 60 * cat_id), cat_id=cat_id,
                          cat_note="seen")
    for k in range(3):                               # today only Polo did
        add_event(web.conn, today_at(600 * (k + 1)), cat_id=1, cat_note="seen")
    sessions.rebuild(web.conn)
    home = web.admin.get("/").text
    assert "Mochi is drinking much less than usual today" in home
    assert "Polo is drinking much less" not in home


def test_sessions_and_events_say_which_cat_and_can_be_filtered(web):
    mochi = cats.add(web.conn, "Mochi", "orange tabby")
    polo = add_event(web.conn, T0, cat_id=1, cat_note="grey")
    hers = add_event(web.conn, T0 + 500, cat_id=mochi, cat_note="orange")
    nobody = add_event(web.conn, T0 + 900, cat_id=None, cat_note="too dark")
    sniff = add_event(web.conn, T0 + 1300, label="sniffing", cat_id=mochi, cat_note="orange")
    person = add_event(web.conn, T0 + 1700, label="other")
    sessions.rebuild(web.conn)

    def shown(path, prefix, ids):
        html = web.admin.get(path).text
        return {e for e in ids if f'id="{prefix}{e}"' in html}

    drinks = (polo, hers, nobody)
    assert shown("/sessions", "session-e", drinks) == set(drinks)
    assert shown(f"/sessions?cat={mochi}", "session-e", drinks) == {hers}
    assert shown("/sessions?cat=none", "session-e", drinks) == {nobody}
    page = web.admin.get("/sessions").text
    assert page.count('<span class="cat-tag cat-c2"><i></i>Mochi</span>') == 1
    assert page.count("Cat not identified") == 1 and "Which cat?" in page
    assert "Every drink has a cat" not in web.admin.get("/sessions?cat=none").text

    everything = (polo, hers, nobody, sniff, person)
    assert shown("/events", "event-", everything) == set(everything)
    assert shown(f"/events?cat={mochi}", "event-", everything) == {hers, sniff}
    assert shown(f"/events?cat={mochi}&label=sniffing", "event-", everything) == {sniff}
    assert shown("/events?cat=none", "event-", everything) == {nobody}   # not the person walking by
    rows = web.admin.get("/events").text
    assert rows.count("Cat not identified") == 1 and rows.count("</i>Mochi</span>") == 2

    card = web.admin.get(f"/events/{nobody}").text
    assert "Which cat it is" in card and "The model could not tell" in card and "too dark" in card
    assert "Which cat it is" not in web.admin.get(f"/events/{person}").text
    session_page = web.admin.get(f"/sessions/by-event/{hers}").text
    assert "</i>Mochi</span>" in session_page


def test_saying_which_cat_on_the_event_and_on_the_session(web):
    mochi = cats.add(web.conn, "Mochi", "orange tabby")
    a = add_event(web.conn, T0, cat_id=None, cat_note="too dark", span=(2.0, 12.0))
    b = add_event(web.conn, T0 + 900, cat_id=1, cat_note="grey")
    c = add_event(web.conn, T0 + 930, cat_id=None, cat_note="too dark")    # 10 s after b
    sessions.rebuild(web.conn)
    assert session_rows(web.conn) == [(None, 1, 10.0), (1, 1, 20.0), (None, 1, 20.0)]

    # On the event page: the card comes back with the person's choice marked.
    r = web.admin.post(f"/events/{a}/cat", headers=web.admin.htmx, data={"cat_id": str(mochi)})
    assert r.status_code == 200 and "You said it was Mochi" in r.text
    assert re.search(r'value="%d"\s+class="is-human "\s+aria-pressed="true"' % mochi, r.text)
    row = label_row(web.conn, a)
    assert (row["label"], row["source"], row["cat_id"], row["drink_start_s"], row["user_id"]) \
        == ("drinking", "review", mochi, 2.0, 1)
    assert session_rows(web.conn)[0] == (mochi, 1, 10.0)

    # In session review: the row comes back with the cat...
    r = web.admin.post("/sessions/cat", headers=web.admin.htmx,
                       data={"event_ids": str(a), "cat_id": "1"})
    assert r.status_code == 200 and "</i>Polo</span>" in r.text and "Confirmed by a person" in r.text
    # ...unless the drink joined its neighbour: then the page is loaded again.
    r = web.admin.post("/sessions/cat", headers=web.admin.htmx,
                       data={"event_ids": str(c), "cat_id": "1"})
    assert r.status_code == 204 and r.headers["hx-refresh"] == "true"
    assert session_rows(web.conn) == [(1, 1, 10.0), (1, 2, 40.0)]
    # Without HTMX both go back to the page they came from.
    r = web.admin.post("/sessions/cat", data={"event_ids": f"{b},{c}", "cat_id": str(mochi),
                                              "csrf_token": web.admin.csrf})
    assert r.status_code == 303 and session_rows(web.conn)[1] == (mochi, 2, 40.0)
    # The cat can come with the label as well.
    r = web.admin.post(f"/events/{b}/label", headers=web.admin.htmx,
                       data={"label": "sniffing", "cat_id": "1"})
    assert r.status_code == 200 and effective(web.conn, b) == ("sniffing", 1, "human")

    person = add_event(web.conn, T0 + 5000, label="other")
    for path, data in ((f"/events/{person}/cat", {"cat_id": "1"}),
                       (f"/events/{a}/cat", {"cat_id": "99"}),
                       (f"/events/{a}/cat", {"cat_id": "x"}),
                       (f"/events/{a}/cat", {"cat_id": ""}),
                       ("/sessions/cat", {"event_ids": str(a), "cat_id": ""}),
                       ("/sessions/cat", {"event_ids": "1;drop", "cat_id": "1"}),
                       (f"/events/{a}/label", {"label": "drinking", "cat_id": "99"})):
        assert web.admin.post(path, headers=web.admin.htmx, data=data).status_code in (400, 422), \
            (path, data)
    assert web.admin.post("/events/999/cat", headers=web.admin.htmx,
                          data={"cat_id": "1"}).status_code == 404


def test_analytics_can_be_asked_for_one_cat(web):
    mochi = cats.add(web.conn, "Mochi", "orange tabby")
    a_week(web.conn, second_cat=mochi)
    chart_data = lambda html: json.loads(re.search(                              # noqa: E731
        r'<script type="application/json" id="chart-data">(.*?)</script>', html, re.S).group(1))
    everyone = web.admin.get("/analytics?days=7")
    assert everyone.status_code == 200 and "Cat by cat" in everyone.text
    assert "Telling the cats apart" in everyone.text
    data = chart_data(everyone.text)
    names = [s["name"] for s in data["daily"]["by_cat"]]
    assert names[:2] == ["Polo", "Mochi"] and [s["slot"] for s in data["daily"]["by_cat"]][:2] == [1, 2]
    # The split adds up to the whole.
    assert [sum(day) for day in zip(*(s["count"] for s in data["daily"]["by_cat"]))] \
        == data["daily"]["count"]

    hers = web.admin.get(f"/analytics?days=7&cat={mochi}")
    assert "Mochi alone" in hers.text and "Cat by cat" not in hers.text
    mine = chart_data(hers.text)
    assert "by_cat" not in mine["daily"] and set(mine["daily"]["count"][:-1]) == {1}
    assert sum(mine["daily"]["count"]) < sum(data["daily"]["count"])
    assert f'href="/analytics?days=30&amp;cat={mochi}"' in hers.text   # the range keeps the cat
    assert web.admin.get("/analytics?cat=none").status_code == 200
    assert "Cat by cat" in web.admin.get("/analytics?cat=nonsense").text


def test_cats_page_lets_an_admin_manage_the_household(web):
    admin = web.admin
    page = admin.get("/cats").text
    assert "Polo" in page and "Add a cat" in page and "Remove from the household" not in page
    r = admin.post("/cats", data={"name": " Mochi ", "description": "orange tabby",
                                  "csrf_token": admin.csrf})
    assert r.status_code == 303 and r.headers["location"] == "/cats?ok=added"
    mochi = web.conn.execute("SELECT id FROM cats WHERE name = 'Mochi'").fetchone()[0]
    page = admin.get("/cats?ok=added").text
    assert "Added." in page and "How the cats are told apart" in page
    # Polo has neither description nor photo yet, and the page says what that means.
    assert "the model cannot recognise Polo" in page
    r = admin.post("/cats/1", data={"name": "Polo", "description": "solid grey",
                                    "csrf_token": admin.csrf})
    assert r.status_code == 303 and cats.get(web.conn, 1)["description"] == "solid grey"
    assert "cannot recognise" not in admin.get("/cats").text

    # A photo: checked, shrunk, stored under cats/ and served to signed-in people only.
    r = admin.post(f"/cats/{mochi}/photo", data={"csrf_token": admin.csrf},
                   files={"photo": ("mochi.png", photo_bytes((1400, 700)), "image/png")})
    assert r.status_code == 303
    stored_at = cats.get(web.conn, mochi)["photo"]
    with Image.open(web.data / stored_at) as im:
        assert im.format == "JPEG" and im.size == (640, 320)
    assert f'src="/media/{stored_at}"' in admin.get("/cats").text
    assert admin.get(f"/media/{stored_at}").headers["content-type"] == "image/jpeg"
    assert web.site.client().get(f"/media/{stored_at}").status_code == 401
    r = admin.post(f"/cats/{mochi}/photo", data={"csrf_token": admin.csrf},
                   files={"photo": ("evil.jpg", b"<script>alert(1)</script>", "image/jpeg")})
    assert r.status_code == 400 and "not a photo" in r.text
    assert cats.get(web.conn, mochi)["photo"] == stored_at
    assert admin.post(f"/cats/{mochi}/photo", data={"csrf_token": admin.csrf}).status_code in (400, 422)
    r = admin.post(f"/cats/{mochi}/photo/remove", data={"csrf_token": admin.csrf})
    assert r.status_code == 303 and cats.get(web.conn, mochi)["photo"] is None
    assert list((web.data / "cats").iterdir()) == []

    # Refusals come back on the page, with what was typed.
    r = admin.post("/cats", data={"name": "polo", "description": "another",
                                  "csrf_token": admin.csrf})
    assert r.status_code == 400 and "already a cat called polo" in r.text and "another" in r.text
    assert admin.post("/cats/1", data={"name": "", "csrf_token": admin.csrf}).status_code == 400
    assert admin.post("/cats/99", data={"name": "X", "csrf_token": admin.csrf}).status_code == 404

    # A cat with history leaves the household but keeps its drinks and its name.
    event = add_event(web.conn, T0, cat_id=mochi, cat_note="orange")
    sessions.rebuild(web.conn)
    r = admin.post(f"/cats/{mochi}/remove", data={"csrf_token": admin.csrf})
    assert r.headers["location"] == "/cats?ok=deactivated"
    assert cats.get(web.conn, mochi)["active"] == 0
    page = admin.get("/cats").text
    assert "No longer here" in page and "Back in the household" in page
    assert "</i>Mochi</span>" in admin.get("/sessions").text          # still named
    assert "cat-card" not in admin.get("/").text                      # one cat again: the old home page
    assert admin.get(f"/events/{event}").status_code == 200
    r = admin.post("/cats/1/remove", data={"csrf_token": admin.csrf})
    assert r.status_code == 400 and "only cat" in r.text
    r = admin.post(f"/cats/{mochi}/restore", data={"csrf_token": admin.csrf})
    assert r.status_code == 303 and cats.get(web.conn, mochi)["active"] == 1


def test_an_uploaded_photo_is_put_into_words_for_a_cat_without_a_description(web, monkeypatch):
    from polo.web import cats_routes
    admin = web.admin
    mochi = cats.add(web.conn, "Mochi", "orange tabby")
    upload = lambda cat_id: admin.post(                                      # noqa: E731
        f"/cats/{cat_id}/photo", data={"csrf_token": admin.csrf},
        files={"photo": ("cat.png", photo_bytes((80, 60)), "image/png")})

    # The PC does not answer (nothing listens at the test site's Ollama address):
    # the photo is kept, and the page says plainly that it does not count yet.
    r = upload(1)
    assert r.status_code == 303 and r.headers["location"] == "/cats?ok=photo-later"
    assert cats.get(web.conn, 1)["photo"]
    page = admin.get("/cats?ok=photo-later").text
    assert "has not been put into words yet" in page
    assert "cannot recognise a cat by a photo alone" in page

    ask = FakeAsk(coat={"coat": "A solid grey coat with no markings."})
    monkeypatch.setattr(cats_routes, "ask_fn", ask)
    r = upload(1)
    assert r.headers["location"] == "/cats?ok=photo"
    (call,) = ask.photo_calls
    assert call.images == [str(web.data / cats.get(web.conn, 1)["photo"])]
    assert call.ollama_url == "http://127.0.0.1:9" and call.model      # the production model
    page = admin.get("/cats").text
    assert "A solid grey coat with no markings." in page and "The model's own words" in page
    assert "cannot recognise" not in page
    # A cat with a description needs no words for its photo: no call.
    assert upload(mochi).headers["location"] == "/cats?ok=photo" and len(ask.photo_calls) == 1
    # Emptying the description makes the photo the only thing to go by: described then.
    admin.post(f"/cats/{mochi}", data={"name": "Mochi", "description": "", "csrf_token": admin.csrf})
    assert len(ask.photo_calls) == 2
    assert cats.words_for(web.conn, cats.get(web.conn, mochi)) == "A solid grey coat with no markings."
    # The owner's description takes its place on the page.
    admin.post("/cats/1", data={"name": "Polo", "description": "Grey, nick in one ear",
                                "csrf_token": admin.csrf})
    page = admin.get("/cats").text
    assert "Grey, nick in one ear" in page and page.count("own words") == 1    # Mochi's only


def test_only_an_admin_can_change_the_cats(web):
    web.site.add_user("guest", "guest password 1")
    guest = web.site.client()
    assert web.sign_in(guest, "guest", "guest password 1").status_code == 303
    page = guest.get("/cats")
    assert page.status_code == 200 and "Polo" in page.text
    assert "Add a cat" not in page.text and 'action="/cats' not in page.text
    token = re.search(r'name="csrf_token" value="([^"]+)"', page.text).group(1)
    for path in ("/cats", "/cats/1", "/cats/1/photo", "/cats/1/photo/remove", "/cats/1/remove",
                 "/cats/1/restore"):
        r = guest.post(path, data={"name": "Hacked", "csrf_token": token},
                       files={"photo": ("p.png", photo_bytes((20, 20)), "image/png")})
        assert r.status_code == 403, path
    assert [c["name"] for c in cats.all_cats(web.conn)] == ["Polo"]
    # Saying which cat an event shows is labelling, which everyone may do.
    cats.add(web.conn, "Mochi", "orange")
    event = add_event(web.conn, T0, cat_id=None, cat_note="too dark")
    r = guest.post(f"/events/{event}/cat", data={"cat_id": "2", "csrf_token": token})
    assert r.status_code == 303 and effective(web.conn, event)[1] == 2


def test_settings_names_the_one_cat_and_points_to_the_cats_page_for_several(web):
    good = {"cat_name": "  Miso ", "judge_model": "qwen3.5:4b", "judge_prompt": "",
            "judge_thinking": "", "alert_low_pct": "50", "alert_gap_hours": "18",
            "session_gap_s": "60", "csrf_token": web.admin.csrf}
    assert web.admin.post("/settings", data=good).status_code == 303
    assert cats.get(web.conn, 1)["name"] == "Miso"
    assert "<title>Miso today" in web.admin.get("/").text
    assert db.get_setting(web.conn, "cat_name") is None        # the old setting is not written

    cats.add(web.conn, "Mochi")
    page = web.admin.get("/settings").text
    assert 'name="cat_name"' not in page and 'href="/cats"' in page and "Miso and Mochi" in page
    del good["cat_name"]
    assert web.admin.post("/settings", data={**good, "alert_low_pct": "40"}).status_code == 303
    assert db.get_setting(web.conn, "alert_low_pct") == "40"
    assert [c["name"] for c in cats.active_cats(web.conn)] == ["Miso", "Mochi"]


def test_the_camera_is_named_once_there_are_two(web):
    event = add_event(web.conn, T0, cat_id=1)
    sessions.rebuild(web.conn)
    pages = ("/sessions", "/events", f"/events/{event}", f"/sessions/by-event/{event}")
    for path in pages:
        assert "device-tag" not in web.admin.get(path).text, path
    with web.conn:
        web.conn.execute("INSERT INTO devices(id, name, bowl, kind, created_ts) "
                         "VALUES(2, 'Kitchen cam', 'Kitchen bowl', 'remote', 0)")
    other = add_event(web.conn, T0 + 10, cat_id=1, device_id=2)
    sessions.rebuild(web.conn)
    assert len(session_rows(web.conn)) == 2                    # same cat, two bowls: two sessions
    for path in pages:
        assert "Pi camera · Water bowl" in web.admin.get(path).text, path
    for path in ("/sessions", "/events", f"/events/{other}", f"/sessions/by-event/{other}"):
        assert "Kitchen cam · Kitchen bowl" in web.admin.get(path).text, path


def test_pages_with_several_cats_write_nothing_and_load_nothing_from_elsewhere(web):
    """The SD card rule holds for the new pages too."""
    mochi = cats.add(web.conn, "Mochi", "orange tabby")
    cats.set_photo(web.conn, web.data, mochi, photo_bytes((64, 48)))
    ids = a_week(web.conn, second_cat=mochi)
    paths = ["/", f"/?cat={mochi}", "/home/live", "/sessions", "/sessions?cat=none", "/events",
             f"/events?cat={mochi}", "/analytics", f"/analytics?cat={mochi}", "/cats",
             "/settings", f"/events/{ids[-1]}", f"/sessions/by-event/{ids[-1]}"]
    web.admin.get("/")
    watcher = db.connect(web.site.db_path)
    before = watcher.execute("PRAGMA data_version").fetchone()[0]
    for path in paths:
        r = web.admin.get(path, headers={"accept": "text/html"})
        assert r.status_code == 200, path
        assert not re.search(r'(src|href|action)=["\'](https?:)?//', r.text), path
        assert "<script>" not in r.text and " onclick=" not in r.text, path
    assert watcher.execute("PRAGMA data_version").fetchone()[0] == before
    watcher.close()


def test_home_refreshes_when_the_server_reports_new_data():
    """The other half lives in another feature's script, which dispatches
    polo:changed on <body>; this one must be listening for it there."""
    pytest.importorskip("fastapi")
    from polo.web import deps
    script = (deps.STATIC_DIR / "app.js").read_text()
    assert 'document.body.addEventListener("polo:changed"' in script
    assert "data-refresh" in script


def test_seed_can_make_a_household_of_two(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    import test_web
    from fastapi.testclient import TestClient
    from polo import auth, seed
    from polo.web.app import create_app
    monkeypatch.setattr(auth, "SCRYPT_N", 2 ** 8)
    data = tmp_path / "demo"
    quiet = lambda *a: None                                                    # noqa: E731
    summary = seed.seed(data, data / "polo.db", days=3, admin=test_web.ADMIN, log=quiet,
                        second_cat="Mochi")
    assert summary["cats"] == 2
    conn = db.connect(data / "polo.db")
    both = cats.active_cats(conn)
    assert [c["name"] for c in both] == ["Polo", "Mochi"]
    assert all(c["description"] and (data / c["photo"]).is_file() for c in both)
    per_cat = dict(conn.execute("SELECT cat_id, COUNT(*) FROM sessions GROUP BY cat_id"))
    assert per_cat[1] > 2 and per_cat[2] > 2                  # the drinks are split between them
    assert conn.execute("SELECT COUNT(*) FROM judgments WHERE cat_note != ''").fetchone()[0] > 10
    # Running it again for one cat puts the household back to one.
    again = seed.seed(data, data / "polo.db", days=1, force=True, log=quiet)
    assert again["cats"] == 1 and [c["name"] for c in cats.all_cats(conn)] == ["Polo"]
    assert not (data / "cats").exists()
    assert {r[0] for r in conn.execute("SELECT cat_id FROM sessions")} <= {1}
    seed.seed(data, data / "polo.db", days=2, force=True, log=quiet, second_cat="Mochi")
    conn.close()

    app = create_app(db_path=data / "polo.db", data_dir=data, ollama_url="http://127.0.0.1:9")
    client = TestClient(app, follow_redirects=False)
    assert test_web.sign_in(client).status_code == 303
    for path in ("/", "/?cat=2", "/sessions", "/sessions?cat=none", "/events", "/analytics",
                 "/analytics?cat=2", "/cats", "/events/1"):
        assert client.get(path, headers={"accept": "text/html"}).status_code == 200, path
    assert "cat-card" in client.get("/").text
    app.state.pool.close()
