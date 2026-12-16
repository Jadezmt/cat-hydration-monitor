"""Demo data: `python -m polo.seed`.

Fills a database and a data folder with a few weeks of made-up events, model
verdicts, sessions and labels, with drawn placeholder frames, so that every
page of the website has something to show before the real camera has
recorded a cat.

It writes only to the folder named by POLO_DATA_DIR (or --data-dir) and the
database named by POLO_DB (or --db; default: polo.db inside that folder). It
refuses to run without an explicit folder, so it can never land in the real
~/polo-data by default. It refuses a database that already holds events;
--force replaces them only if this script created them (it leaves a
`.polo-seed` marker in the folder).

    POLO_DATA_DIR=/tmp/polo-dev python -m polo.seed --admin demo:demo-password

--second-cat adds a second, orange cat (default name Mochi), gives both cats a
description and a reference photo, and splits the made-up visits between
them, with a pretend identity step that is mostly right, sometimes wrong and
sometimes cannot tell, so the pages for several cats have something to show.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import shutil
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from PIL import Image, ImageDraw

from . import auth, cats, config, db, sessions
from .core import PRODUCTION_RUN

MARKER = ".polo-seed"
FPS = 2.0
SIZE = (480, 360)           # the real camera gives 640x480; smaller keeps the demo light
SCALE = SIZE[0] / 640

# Relative chance of a drink starting in each hour of the day.
HOUR_WEIGHTS = [1, 1, 0.5, 0.5, 1, 3, 8, 10, 8, 5, 4, 4, 6, 5, 3, 3, 4, 7, 9, 9, 8, 6, 4, 2]

NOTES = {
    "drinking": ["The cat's head is lowered into the bowl and stays there across the frames.",
                 "The cat is lapping water; its head bobs at the rim of the bowl.",
                 "Cat crouched at the bowl with its muzzle at the water for most frames."],
    "sniffing": ["The cat comes up to the bowl and looks at it, but its head stays above the rim.",
                 "Cat sniffs around the bowl and walks away without lowering its head."],
    "other": ["A person walks past the bowl; no cat at the water.",
              "Something moves through the frame without stopping at the bowl."],
    "no_cat": ["The scene is empty; only the lighting changes.",
               "No animal or person is visible in any frame."],
}
# What the pretend model answers for each true label, as (label, weight).
CONFUSION = {
    "drinking": [("drinking", 90), ("sniffing", 8), ("other", 2)],
    "sniffing": [("sniffing", 76), ("drinking", 17), ("other", 7)],
    "other": [("other", 89), ("no_cat", 7), ("sniffing", 4)],
    "no_cat": [("no_cat", 93), ("other", 7)],
}


# The cats of the demo household: (default name, description, fur, legs, inner ear).
COATS = [
    ("Polo", "Solid grey shorthair with no markings.",
     (112, 114, 122), (84, 86, 94), (150, 120, 124)),
    ("Mochi", "Orange tabby, lighter and warmer in colour than the grey cat.",
     (214, 140, 62), (172, 104, 40), (236, 178, 150)),
]
# What the pretend identity step says about a cat it names, by coat.
CAT_NOTES = [
    ["A grey cat with a plain coat is at the bowl.",
     "The cat at the bowl is solid grey, like the reference photo of the grey cat."],
    ["An orange cat is at the bowl.",
     "The cat's coat is orange, which matches the orange tabby."],
]
CAT_UNSURE = ["Only part of the cat's back is in view, so its coat cannot be made out.",
              "The frames are too dark to tell the coat colour."]
CAT_KINDS = ("drinking", "sniffing", "passing")   # event kinds that show a cat


@dataclass
class Event:
    start_ts: float
    truth: str
    kind: str                       # drinking | sniffing | person | passing | light
    active_s: float                 # length of the main action
    in_s: float = 0.0               # walking in, before the action
    out_s: float = 0.0              # walking out, after it
    frames: list[dict] = field(default_factory=list)
    path: str = ""
    cat: int = 0                    # index into COATS: which cat it shows, if any

    PRE_S = 2.0                     # pre-roll kept by the capture script
    HOLD_S = 4.0                    # quiet time before it closes the event

    @property
    def length_s(self) -> float:
        return self.PRE_S + self.in_s + self.active_s + self.out_s + self.HOLD_S

    @property
    def end_ts(self) -> float:
        return self.start_ts + self.length_s

    @property
    def span(self) -> tuple[float, float]:
        """When the main action happens, in seconds from the event start."""
        a = self.PRE_S + self.in_s
        return a, a + self.active_s


# --- drawing -----------------------------------------------------------------

def _p(*values: float) -> list[float]:
    return [v * SCALE for v in values]


def _brightness(hour: int) -> float:
    if 7 <= hour < 17:
        return 1.0
    if 17 <= hour < 23 or hour == 6:
        return 0.82
    return 0.6


def _scene(d: ImageDraw.ImageDraw) -> None:
    d.rectangle(_p(0, 0, 640, 300), fill=(231, 224, 212))            # wall
    d.rectangle(_p(0, 300, 640, 480), fill=(193, 160, 124))          # floor
    d.rectangle(_p(0, 292, 640, 304), fill=(245, 241, 233))          # skirting board
    d.rounded_rectangle(_p(318, 362, 560, 440), radius=14 * SCALE, fill=(126, 148, 160))  # mat
    d.ellipse(_p(372, 372, 506, 426), fill=(206, 212, 218))          # bowl body
    d.ellipse(_p(366, 356, 512, 404), fill=(232, 236, 240))          # rim
    d.ellipse(_p(380, 362, 498, 398), fill=(112, 168, 216))          # water


def _cat(d: ImageDraw.ImageDraw, x: float, facing: int, head: str, phase: int,
         coat: int = 0) -> None:
    """A cat seen from the side, its body centred on x, in the colours of
    COATS[coat]. head: up | mid | down (down = muzzle at the water)."""
    fur, dark, ear = COATS[coat][2:]
    step = 6 if phase % 2 else -6
    for dx in (-58, -34, 34, 58):                                    # legs
        lift = step if head == "up" and dx in (-58, 34) else 0
        d.rounded_rectangle(_p(x + dx - 9, 352, x + dx + 9, 412 - abs(lift)),
                            radius=6 * SCALE, fill=dark)
    d.ellipse(_p(x - 92, 296, x + 92, 388), fill=fur)                # body
    tail_x = x - facing * 88
    d.line(_p(tail_x, 330, tail_x - facing * 34, 300, tail_x - facing * 40, 262),
           fill=fur, width=max(int(13 * SCALE), 2), joint="curve")
    if head == "down":
        hx, hy = x + facing * 104, 344 + (3 if phase % 2 else 0)
    elif head == "mid":
        hx, hy = x + facing * (100 + (4 if phase % 4 < 2 else -4)), 316
    else:
        hx, hy = x + facing * 96, 286
    d.polygon(_p(hx - 30, hy - 18, hx - 22, hy - 54, hx - 4, hy - 28), fill=fur)   # ears
    d.polygon(_p(hx + 30, hy - 18, hx + 22, hy - 54, hx + 4, hy - 28), fill=fur)
    d.polygon(_p(hx + facing * 24, hy - 22, hx + facing * 21, hy - 44, hx + facing * 9, hy - 28),
              fill=ear)
    d.ellipse(_p(hx - 36, hy - 34, hx + 36, hy + 30), fill=fur)      # head
    ex = hx + facing * 16
    d.ellipse(_p(ex - 5, hy - 10, ex + 5, hy), fill=(226, 204, 92))  # eye
    d.ellipse(_p(ex - 2, hy - 9, ex + 2, hy - 1), fill=(20, 20, 20))
    nx = hx + facing * 34
    d.ellipse(_p(nx - 4, hy + 4, nx + 4, hy + 11), fill=(196, 132, 136))            # nose
    if head == "down" and phase % 2:
        d.line(_p(nx - facing * 4, hy + 14, nx - facing * 2, hy + 26),
               fill=(226, 120, 132), width=max(int(5 * SCALE), 2))                   # tongue


def _person(d: ImageDraw.ImageDraw, x: float, phase: int) -> None:
    swing = 26 if phase % 2 else -26
    for dx, s in ((-30, swing), (30, -swing)):
        d.rounded_rectangle(_p(x + dx - 26 + s, 40, x + dx + 26 + s, 420), radius=18 * SCALE,
                            fill=(52, 66, 96))
        d.rounded_rectangle(_p(x + dx - 34 + s, 404, x + dx + 44 + s, 440), radius=12 * SCALE,
                            fill=(238, 238, 234))


def render(ev: Event | None, t: float, when: datetime) -> Image.Image:
    """One frame: the bowl scene t seconds into event ev (None = empty scene)."""
    img = Image.new("RGB", SIZE)
    d = ImageDraw.Draw(img)
    _scene(d)
    factor = _brightness(when.hour)
    if ev is not None:
        a, b = ev.span
        phase = int(t * FPS)
        if ev.kind in ("drinking", "sniffing", "passing"):
            rest_x = 292 if ev.kind == "drinking" else 268
            if t < ev.PRE_S or t >= b + ev.out_s:
                pass                                    # not in view yet / gone
            elif t < a:                                 # walking in from the left
                k = (t - ev.PRE_S) / max(ev.in_s, 0.5)
                _cat(d, -110 + (rest_x + 110) * k, 1, "up", phase, ev.cat)
            elif t < b:
                if ev.kind == "passing":                # straight through, left to right
                    k = (t - a) / max(ev.active_s, 0.5)
                    _cat(d, -110 + 860 * k, 1, "up", phase, ev.cat)
                else:
                    _cat(d, rest_x, 1, "down" if ev.kind == "drinking" else "mid", phase,
                         ev.cat)
            else:                                       # walking back out
                k = (t - b) / max(ev.out_s, 0.5)
                _cat(d, rest_x - (rest_x + 110) * k, -1, "up", phase, ev.cat)
        elif ev.kind == "person" and a <= t < b:
            k = (t - a) / max(ev.active_s, 0.5)
            _person(d, 720 - 800 * k, phase)
        elif ev.kind == "light" and a <= t < b:
            factor *= 1.22 if when.hour >= 17 or when.hour < 7 else 0.8
    if factor != 1.0:
        img = img.point(lambda v: min(int(v * factor), 255))
        d = ImageDraw.Draw(img)
    d.text((6, 4), when.strftime("%Y-%m-%d %H:%M:%S"), fill=(255, 255, 255))
    return img


# --- the made-up three weeks -------------------------------------------------

def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds")


def _pick_time(rng: random.Random, day_start: float, weights: list[float]) -> float:
    hour = rng.choices(range(24), weights=weights)[0]
    return day_start + hour * 3600 + rng.uniform(0, 3600)


def plan_day(rng: random.Random, day_start: float, n_drinks: int) -> list[Event]:
    events: list[Event] = []
    for _ in range(n_drinks):
        t = _pick_time(rng, day_start, HOUR_WEIGHTS)
        total = min(max(rng.lognormvariate(math.log(26), 0.55), 6), 100)
        walk_in, walk_out = rng.uniform(2, 4), rng.uniform(2, 3.5)
        if total > 24 and rng.random() < 0.25:
            # The cat pauses mid-drink long enough for the capture to close the
            # event: two events, one session.
            first = total * rng.uniform(0.4, 0.6)
            e1 = Event(t, "drinking", "drinking", first, in_s=walk_in)
            pause = rng.uniform(8, 30)
            e2 = Event(e1.end_ts + pause, "drinking", "drinking", total - first, out_s=walk_out)
            events += [e1, e2]
        else:
            events.append(Event(t, "drinking", "drinking", total, in_s=walk_in, out_s=walk_out))
    for _ in range(rng.choice([1, 2, 3, 3, 4, 5])):
        events.append(Event(_pick_time(rng, day_start, HOUR_WEIGHTS), "sniffing", "sniffing",
                            rng.uniform(3, 9), in_s=rng.uniform(2, 4), out_s=rng.uniform(2, 3)))
    daytime = [0 if h < 7 or h > 22 else 1 for h in range(24)]
    for _ in range(rng.randint(4, 7)):
        kind = "person" if rng.random() < 0.7 else "passing"
        events.append(Event(_pick_time(rng, day_start, daytime), "other", kind,
                            rng.uniform(3, 6)))
    for _ in range(rng.randint(1, 3)):
        events.append(Event(_pick_time(rng, day_start, daytime), "no_cat", "light",
                            rng.uniform(1.5, 4)))
    return events


def plan(rng: random.Random, now: float, days: int, low_today: bool) -> list[Event]:
    today = datetime.fromtimestamp(now).replace(hour=0, minute=0, second=0, microsecond=0)
    events: list[Event] = []
    for ago in range(days - 1, -1, -1):
        start = (today - timedelta(days=ago)).timestamp()
        n = round(min(max(rng.gauss(9, 1.6), 5), 13))
        if ago == 9:
            n = 4                                     # one visibly quiet day in the history
        if ago == 0 and low_today:
            n = 2
        events += plan_day(rng, start, n)
    events.sort(key=lambda e: e.start_ts)
    out: list[Event] = []
    for e in events:                                  # no overlaps; nothing in the future
        if out and e.start_ts < out[-1].end_ts + 6:
            e.start_ts = out[-1].end_ts + 6 + rng.uniform(0, 40)
        out.append(e)
    return [e for e in out if e.end_ts < now - 90]


def write_frames(ev: Event, data_dir: Path) -> None:
    start = datetime.fromtimestamp(ev.start_ts)
    ev.path = f"events/{start:%Y-%m-%d}/{start:%H%M%S}"
    folder = data_dir / ev.path
    folder.mkdir(parents=True, exist_ok=True)
    n = int(ev.length_s * FPS) + 1
    meta = []
    for i in range(n):
        t = i / FPS
        name = f"f_{i:04d}.jpg"
        when = datetime.fromtimestamp(ev.start_ts + t)
        render(ev, t, when).save(folder / name, "JPEG", quality=62)
        ev.frames.append({"file": name, "t": t})
        meta.append({"file": name, "time": _iso(ev.start_ts + t), "score": 0.0})
    (folder / "event.json").write_text(json.dumps({
        "start": _iso(ev.start_ts), "end": _iso(ev.start_ts + (n - 1) / FPS),
        "closed_by": "quiet", "seeded": True, "frames": meta}, indent=1))


def model_answer(rng: random.Random, ev: Event) -> dict:
    labels, weights = zip(*CONFUSION[ev.truth])
    label = rng.choices(labels, weights=weights)[0]
    right = label == ev.truth
    conf = rng.betavariate(9, 1.6) if right else rng.betavariate(5, 3.2)
    conf = round(min(max(conf, 0.35), 0.99), 2)
    start = end = None
    if label == "drinking":
        a, b = ev.span
        start = round(max(a + rng.uniform(-1.5, 2.0), 0.0) * 2) / 2
        end = round(min(max(b + rng.uniform(-2.0, 1.5), start + 0.5), ev.length_s) * 2) / 2
    step = max(len(ev.frames) // 6, 1)
    used = ev.frames[::step][:6]
    a, b = ev.span
    quiet = "no_cat" if label != "other" else "other"
    return {"label": label, "confidence": conf, "note": rng.choice(NOTES[label]),
            "drink_start_s": start, "drink_end_s": end,
            "frames_used": [f["file"] for f in used],
            "frame_labels": [{"file": f["file"], "t": f["t"],
                              "label": label if a <= f["t"] <= b else quiet} for f in used],
            "latency_ms": int(min(max(rng.lognormvariate(math.log(2300), 0.35), 900), 9000))}


def assign_cats(rng: random.Random, events: list[Event], share: float = 0.4) -> None:
    """Splits the visits between two cats: about `share` of them are the
    second cat's. Visits that follow each other within a minute (a drink in
    two clips, a sniff and then a drink) are the same cat's."""
    last_end, last_cat = float("-inf"), 0
    for ev in events:
        if ev.kind not in CAT_KINDS:
            continue
        ev.cat = last_cat if ev.start_ts - last_end < 60 else int(rng.random() < share)
        last_end, last_cat = ev.end_ts, ev.cat


def identity_answer(rng: random.Random, ev: Event, cat_ids: list[int]) -> tuple[int | None, str]:
    """What the pretend identity step stored for an event whose verdict put a
    cat at the bowl: (judgments.cat_id, cat_note)."""
    if ev.kind not in CAT_KINDS:               # the verdict was wrong: no cat is there
        return None, "No cat can be seen clearly at the bowl."
    roll = rng.random()
    if roll < 0.02:
        return None, cats.NOT_ASKED + "timeout: no answer within 60 s"
    if roll < 0.11:
        return None, rng.choice(CAT_UNSURE)
    said = ev.cat if roll < 0.96 else 1 - ev.cat
    return cat_ids[said], rng.choice(CAT_NOTES[said])


def reference_photo(coat: int) -> bytes:
    """A drawn "photo" of one of the demo cats at the bowl, as JPEG bytes."""
    ev = Event(0.0, "drinking", "drinking", 10.0, cat=coat)
    out = io.BytesIO()
    render(ev, ev.span[0] + 1.0, datetime(2026, 1, 1, 12, 0, 0)).save(out, "JPEG", quality=80)
    return out.getvalue()


def _prompt_id() -> str:
    if config.DEFAULT_PROMPT:
        return config.DEFAULT_PROMPT
    try:
        from . import judge  # written by the pipeline; may not exist yet
        prompts = getattr(judge, "PROMPTS", None)
        default = getattr(judge, "DEFAULT_PROMPT", None)
        if isinstance(default, str) and default:
            return default
        if prompts:
            return str(next(iter(prompts)))
    except Exception:
        pass
    return "default"


def seed(data_dir: Path, db_path: Path, days: int = 21, rng_seed: int = 7,
         force: bool = False, low_today: bool = False, admin: tuple[str, str] | None = None,
         now: float | None = None, log=print, second_cat: str | None = None) -> dict:
    """Writes the demo data. Raises SystemExit with a message when refused.
    `second_cat` names a second cat to add; see the module docstring."""
    now = time.time() if now is None else now
    data_dir = Path(data_dir).expanduser().resolve()
    db_path = Path(db_path).expanduser().resolve()
    marker = data_dir / MARKER
    conn = db.connect(db_path)
    try:
        existing = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        if existing:
            if not force:
                raise SystemExit(f"{db_path} already holds {existing} events. "
                                 "Nothing was changed. Use --force to replace demo data.")
            if not marker.exists():
                raise SystemExit(f"{db_path} holds {existing} events and {data_dir} was not "
                                 "created by this script, so it looks like real data. "
                                 "Nothing was changed.")
            with conn:
                conn.execute("DELETE FROM sessions")
                conn.execute("DELETE FROM events")   # judgments and labels cascade
                conn.execute("DELETE FROM status")
                # Back to the one cat every database starts with (its name is kept).
                conn.execute("DELETE FROM cats WHERE id != 1")
                conn.execute("UPDATE cats SET description = '', photo = NULL, active = 1 "
                             "WHERE id = 1")
            for sub in ("events", "heartbeat", cats.PHOTO_DIR):
                shutil.rmtree(data_dir / sub, ignore_errors=True)
        data_dir.mkdir(parents=True, exist_ok=True)
        marker.write_text("Demo data written by `python -m polo.seed`. Safe to delete.\n")

        rng = random.Random(rng_seed)
        events = plan(rng, now, days, low_today)
        # The cats draw from their own random stream, so the demo with one cat
        # is the same whether or not this option exists.
        cat_rng = random.Random(rng_seed + 1)
        cat_ids = [r[0] for r in conn.execute("SELECT id FROM cats WHERE active = 1 ORDER BY id")]
        if second_cat:
            try:
                cat_ids = [cat_ids[0], cats.add(conn, second_cat, COATS[1][1])]
            except (cats.CatError, IndexError) as e:
                raise SystemExit(f"--second-cat: {e}") from None
            cats.update(conn, cat_ids[0], description=COATS[0][1])
            for coat, cat_id in enumerate(cat_ids):
                cats.set_photo(conn, data_dir, cat_id, reference_photo(coat))
            assign_cats(cat_rng, events)
        several = len(cat_ids) > 1
        log(f"drawing frames for {len(events)} events into {data_dir} ...")
        admin_id = None
        if admin and not conn.execute("SELECT 1 FROM users WHERE username = ?",
                                      (admin[0],)).fetchone():
            admin_id = auth.create_user(conn, admin[0], admin[1], is_admin=True)

        model, prompt_id, thinking = config.DEFAULT_MODEL, _prompt_id(), int(config.DEFAULT_THINKING)
        today0 = datetime.fromtimestamp(now).replace(hour=0, minute=0, second=0, microsecond=0)
        n_frames = n_bytes = 0
        pending_from = len(events) - 3               # the newest events are still in the queue
        with conn:
            for i, ev in enumerate(events):
                write_frames(ev, data_dir)
                n_frames += len(ev.frames)
                cur = conn.execute(
                    "INSERT INTO events(path, started_at, ended_at, start_ts, end_ts, n_frames, "
                    "peak_score, closed_by, frames, ingested_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (ev.path, _iso(ev.start_ts), _iso(ev.end_ts), ev.start_ts, ev.end_ts,
                     len(ev.frames), round(rng.uniform(0.02, 0.4), 4), "quiet",
                     json.dumps(ev.frames), ev.end_ts + 5))
                event_id = cur.lastrowid
                if i >= pending_from:
                    if i == pending_from:            # one failed attempt, so errors show up
                        conn.execute(
                            "INSERT INTO judgments(event_id, run, model, prompt_id, thinking, "
                            "error, created_ts) VALUES(?,?,?,?,?,?,?)",
                            (event_id, PRODUCTION_RUN, model, prompt_id, thinking,
                             "ConnectError: connection refused", ev.end_ts + 8))
                    continue
                ans = model_answer(rng, ev)
                # Which cat: with one cat every visit is that cat's, as the
                # worker stores it; with two, the pretend identity step answers.
                said_cat, cat_note = None, ""
                if ans["label"] in cats.AT_BOWL and several:
                    said_cat, cat_note = identity_answer(cat_rng, ev, cat_ids)
                elif ans["label"] in cats.AT_BOWL and cat_ids:
                    said_cat = cat_ids[0]
                conn.execute(
                    "INSERT INTO judgments(event_id, run, model, prompt_id, thinking, label, "
                    "confidence, note, drink_start_s, drink_end_s, frames_used, frame_labels, "
                    "latency_ms, raw, created_ts, cat_id, cat_note) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (event_id, PRODUCTION_RUN, model, prompt_id, thinking, ans["label"],
                     ans["confidence"], ans["note"], ans["drink_start_s"], ans["drink_end_s"],
                     json.dumps(ans["frames_used"]), json.dumps(ans["frame_labels"]),
                     ans["latency_ms"],
                     json.dumps({k: ans[k] for k in ("label", "confidence", "note")}),
                     ev.end_ts + 6 + ans["latency_ms"] / 1000, said_cat, cat_note))
                # The cat on a person's label, by the rules of polo.web.labeling:
                # the only cat when there is one; with two, only where the
                # person corrected the model's cat on a review page.
                true_cat = cat_ids[ev.cat] if ev.kind in CAT_KINDS and cat_ids else None
                label_cat = true_cat if ev.truth in cats.AT_BOWL and not several else None

                ago = (today0 - datetime.fromtimestamp(ev.start_ts).replace(
                    hour=0, minute=0, second=0, microsecond=0)).days
                a, b = ev.span
                if 12 <= ago <= 16:
                    # A blind-labelled stretch: the person's answer is the truth.
                    span = (round(a * 2) / 2, round(b * 2) / 2) if ev.truth == "drinking" \
                        else (None, None)
                    conn.execute(
                        "INSERT INTO labels(event_id, label, drink_start_s, drink_end_s, source, "
                        "user_id, updated_ts, cat_id) VALUES(?,?,?,?,?,?,?,?)",
                        (event_id, ev.truth, *span, "blind", admin_id, now - 3 * 86400,
                         label_cat))
                elif 1 <= ago <= 3 and rng.random() < 0.6:
                    # Recent days reviewed on the Sessions and Events pages.
                    keep = ans["label"] == ev.truth == "drinking"
                    if several and ev.truth in cats.AT_BOWL and said_cat != true_cat:
                        label_cat = true_cat             # the reviewer put the cat right
                    conn.execute(
                        "INSERT INTO labels(event_id, label, drink_start_s, drink_end_s, source, "
                        "user_id, updated_ts, cat_id) VALUES(?,?,?,?,?,?,?,?)",
                        (event_id, ev.truth, ans["drink_start_s"] if keep else None,
                         ans["drink_end_s"] if keep else None, "review", admin_id, now - 3600,
                         label_cat))
        n_sessions = sessions.rebuild(conn)

        # Heartbeat frames for the last three hours, the newest a few minutes old.
        beat = now - 4 * 60
        while beat > now - 3 * 3600:
            when = datetime.fromtimestamp(beat)
            dest = data_dir / "heartbeat" / f"{when:%Y-%m-%d}" / f"{when:%H%M%S}.jpg"
            dest.parent.mkdir(parents=True, exist_ok=True)
            render(None, 0, when).save(dest, "JPEG", quality=62)
            beat -= 10 * 60
        for path in (data_dir / "events").rglob("*.jpg"):
            n_bytes += path.stat().st_size

        # What the judging worker would report about itself.
        judged = [e for e in events[:pending_from]]
        # Same keys and formats as polo.worker writes.
        db.set_status(conn, "worker_last_run", _iso(now - 40))
        db.set_status(conn, "ollama_last_ok", _iso(now - 40))
        db.set_status(conn, "ollama_last_error", "")
        db.set_status(conn, "queue_pending", "3")
        db.set_status(conn, "queue_failed", "0")
        db.set_status(conn, "judge_last_latency_ms", "2140" if judged else "0")
        db.set_status(conn, "events_bytes", str(n_bytes))
        summary = {"events": len(events), "frames": n_frames, "sessions": n_sessions,
                   "bytes": n_bytes, "data_dir": str(data_dir), "db": str(db_path),
                   "cats": len(cat_ids)}
        log(f"done: {len(events)} events, {n_frames} frames ({n_bytes / 1e6:.0f} MB), "
            f"{n_sessions} drinking sessions in {db_path}")
        return summary
    finally:
        conn.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m polo.seed", description=__doc__.split("\n\n")[1])
    ap.add_argument("--data-dir", help="folder to write (default: $POLO_DATA_DIR)")
    ap.add_argument("--db", help="database file (default: $POLO_DB, else polo.db in the folder)")
    ap.add_argument("--days", type=int, default=21)
    ap.add_argument("--seed", type=int, default=7, help="random seed")
    ap.add_argument("--force", action="store_true",
                    help="replace demo data written by an earlier run")
    ap.add_argument("--low-today", action="store_true",
                    help="make today unusually quiet, to show the home page alert")
    ap.add_argument("--second-cat", metavar="NAME", nargs="?", const=COATS[1][0],
                    help="add a second cat (default name: Mochi) and split the visits "
                         "between the two")
    ap.add_argument("--admin", metavar="USER:PASSWORD",
                    help="also create this admin account, skipping the setup page")
    a = ap.parse_args(argv)

    data_dir = a.data_dir or os.environ.get("POLO_DATA_DIR")
    if not data_dir:
        print("Refusing to guess where to write. Set POLO_DATA_DIR or pass --data-dir "
              "(for example /tmp/polo-dev).", file=sys.stderr)
        return 2
    db_path = a.db or os.environ.get("POLO_DB") or Path(data_dir) / "polo.db"
    admin = None
    if a.admin:
        name, sep, password = a.admin.partition(":")
        if not sep:
            ap.error("--admin takes USER:PASSWORD")
        admin = (name, password)
    try:
        seed(Path(data_dir), Path(db_path), days=a.days, rng_seed=a.seed, force=a.force,
             low_today=a.low_today, admin=admin, second_cat=a.second_cat)
    except auth.AuthError as e:
        print(f"--admin: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
