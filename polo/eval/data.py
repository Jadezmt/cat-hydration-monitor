"""The harness's view of the database: labelled events, the dev/test split,
stored verdicts and per-run facts.

Everything here works on the evaluation database, a local file with the same
schema as the Pi's. `sync` mirrors events and labels into it from a snapshot of
the Pi's database; verdicts from evaluation runs exist only here.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from ..core import LABELS, PRODUCTION_RUN

REPO = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("POLO_EVAL_DATA_DIR", REPO / "data_pi")).expanduser()
REPORTS_DIR = REPO / "reports"
EVAL_DB_NAME = "eval.db"
SNAPSHOT_NAME = "pi_snapshot.db"

# Labels made without seeing a model verdict. 'review' labels were made while
# looking at the production model's answer, so they lean towards it.
DEFAULT_SOURCES = ("blind",)
ALL_SOURCES = ("blind", "review")
SPLITS = ("dev", "test", "all")

_CUTOFF_KEY = "eval_cutoff"
_CUTOFF_HISTORY_KEY = "eval_cutoff_history"
_EVENT_COLS = ("path", "started_at", "ended_at", "start_ts", "end_ts", "n_frames",
               "peak_score", "closed_by", "frames")


@dataclass(frozen=True)
class Config:
    """One cell of the grid."""

    model: str
    prompt_id: str
    thinking: bool

    @property
    def name(self) -> str:
        return f"{self.model} / {self.prompt_id} / thinking {'on' if self.thinking else 'off'}"


@dataclass(frozen=True)
class Event:
    """A labelled event."""

    id: int
    path: str            # relative to the data directory
    day: str             # local date on the Pi, YYYY-MM-DD
    start_ts: float
    length_s: float
    label: str
    drink_start_s: float | None
    drink_end_s: float | None
    source: str


@dataclass(frozen=True)
class Cell:
    """The stored verdict for one event under one configuration."""

    label: str | None    # None when the verdict failed
    error: str | None
    latency_ms: int
    drink_start_s: float | None
    drink_end_s: float | None
    attempts: int        # rows stored for this cell; more than 1 means it was re-judged

    @property
    def failed(self) -> bool:
        return self.label not in LABELS


# ---------------------------------------------------------------- snapshot

def sync(conn: sqlite3.Connection, snapshot: Path) -> dict:
    """Mirrors events and labels from a snapshot of the Pi's database.

    Events are matched by path, not id, so verdicts stay attached to the right
    folder even if the Pi's database is rebuilt. Events that have gone from the
    Pi are kept (their verdicts are still valid); labels are replaced
    wholesale, because the Pi's are the truth.
    """
    src = sqlite3.connect(f"{snapshot.resolve().as_uri()}?mode=ro", uri=True)
    src.row_factory = sqlite3.Row
    try:
        tables = {r[0] for r in src.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        if not {"events", "labels"} <= tables:
            raise ValueError(f"{snapshot} has no events/labels tables: not a polo database")
        events = src.execute(f"SELECT {', '.join(_EVENT_COLS)} FROM events").fetchall()
        labels = src.execute(
            "SELECT e.path, l.label, l.drink_start_s, l.drink_end_s, l.source, l.updated_ts "
            "FROM labels l JOIN events e ON e.id = l.event_id").fetchall()
    finally:
        src.close()

    before = conn.execute("SELECT COUNT(*) FROM labels").fetchone()[0]
    updates = ", ".join(f"{c} = excluded.{c}" for c in _EVENT_COLS if c != "path")
    with conn:
        conn.executemany(
            f"INSERT INTO events({', '.join(_EVENT_COLS)}, ingested_at) "
            f"VALUES({', '.join('?' * len(_EVENT_COLS))}, ?) "
            f"ON CONFLICT(path) DO UPDATE SET {updates}",
            [(*r, time.time()) for r in events])
        ids = {r["path"]: r["id"] for r in conn.execute("SELECT id, path FROM events")}
        conn.execute("DELETE FROM labels")
        conn.executemany(
            "INSERT INTO labels(event_id, label, drink_start_s, drink_end_s, source, updated_ts) "
            "VALUES(?,?,?,?,?,?)",
            [(ids[r["path"]], r["label"], r["drink_start_s"], r["drink_end_s"], r["source"],
              r["updated_ts"]) for r in labels])
    by_source = {s: sum(1 for r in labels if r["source"] == s) for s in ALL_SOURCES}
    return {"events": len(events), "labels": len(labels), "labels_before": before,
            "by_source": by_source, "snapshot_mtime": snapshot.stat().st_mtime}


# ------------------------------------------------------------------- split

def parse_day(text: str) -> str:
    """Checks a YYYY-MM-DD date and returns it normalised."""
    return date.fromisoformat(text).isoformat()


def get_cutoff(conn: sqlite3.Connection) -> str | None:
    row = conn.execute("SELECT value FROM settings WHERE key = ?", (_CUTOFF_KEY,)).fetchone()
    return row["value"] if row else None


def cutoff_history(conn: sqlite3.Connection) -> list[dict]:
    row = conn.execute("SELECT value FROM settings WHERE key = ?",
                       (_CUTOFF_HISTORY_KEY,)).fetchone()
    return json.loads(row["value"]) if row else []


def set_cutoff(conn: sqlite3.Connection, day: str, *, change: bool = False) -> None:
    """Sets the first day of the test set.

    Moving the cutoff after looking at results leaks test data into the
    choices made on the development set, so changing it has to be asked for
    and is recorded; the report shows the history.
    """
    day = parse_day(day)
    current = get_cutoff(conn)
    if current == day:
        return
    if current is not None and not change:
        raise ValueError(f"the cutoff is already {current}; pass --change to move it to {day}")
    history = cutoff_history(conn) + [{"cutoff": day, "set_ts": time.time()}]
    with conn:
        for key, value in ((_CUTOFF_KEY, day), (_CUTOFF_HISTORY_KEY, json.dumps(history))):
            conn.execute("INSERT INTO settings(key, value) VALUES(?, ?) "
                         "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (key, value))


def split_of(day: str, cutoff: str) -> str:
    """Events before the cutoff day are 'dev'; from the cutoff day on, 'test'."""
    return "dev" if day < cutoff else "test"


def _day(started_at: str, start_ts: float) -> str:
    # started_at carries the Pi's own UTC offset, so its date is the Pi's local
    # day wherever this runs.
    try:
        return parse_day(started_at[:10])
    except ValueError:
        return datetime.fromtimestamp(start_ts).date().isoformat()


def labelled_events(conn: sqlite3.Connection, *, sources: tuple[str, ...] = DEFAULT_SOURCES,
                    split: str = "all", cutoff: str | None = None) -> list[Event]:
    """Labelled events in time order, filtered by label source and split."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if split != "all" and cutoff is None:
        raise ValueError("no cutoff is set: run `python -m polo.eval split --cutoff YYYY-MM-DD` "
                         "or use --split all")
    marks = ", ".join("?" * len(sources))
    rows = conn.execute(
        f"""SELECT e.id, e.path, e.started_at, e.start_ts, e.end_ts,
                   l.label, l.drink_start_s, l.drink_end_s, l.source
            FROM labels l JOIN events e ON e.id = l.event_id
            WHERE l.source IN ({marks})
            ORDER BY e.start_ts, e.id""", sources).fetchall()
    events = [Event(r["id"], r["path"], _day(r["started_at"], r["start_ts"]), r["start_ts"],
                    r["end_ts"] - r["start_ts"], r["label"], r["drink_start_s"],
                    r["drink_end_s"], r["source"]) for r in rows]
    if split == "all":
        return events
    return [e for e in events if split_of(e.day, cutoff) == split]


def label_counts(conn: sqlite3.Connection, cutoff: str | None) -> dict:
    """{split: {source: {label: n}}} over every label, for the split overview."""
    out: dict = {}
    for e in labelled_events(conn, sources=ALL_SOURCES):
        split = split_of(e.day, cutoff) if cutoff else "all"
        by_label = out.setdefault(split, {}).setdefault(e.source, dict.fromkeys(LABELS, 0))
        by_label[e.label] += 1
    return out


# ---------------------------------------------------------------- verdicts

def check_run_id(run: str) -> str:
    if not run or run == PRODUCTION_RUN:
        raise ValueError(f"an evaluation run cannot be called {run!r}")
    return run


def load_cells(conn: sqlite3.Connection, run: str) -> dict[Config, dict[int, Cell]]:
    """The newest stored verdict per (configuration, event) for a run."""
    rows = conn.execute(
        """SELECT j.event_id, j.model, j.prompt_id, j.thinking, j.label, j.error,
                  j.latency_ms, j.drink_start_s, j.drink_end_s, newest.n
           FROM judgments j
           JOIN (SELECT MAX(id) AS id, COUNT(*) AS n FROM judgments WHERE run = ?
                 GROUP BY event_id, model, prompt_id, thinking) newest ON newest.id = j.id
           ORDER BY j.id""", (run,)).fetchall()
    cells: dict[Config, dict[int, Cell]] = {}
    for r in rows:
        config = Config(r["model"], r["prompt_id"], bool(r["thinking"]))
        usable = r["error"] is None and r["label"] in LABELS
        cells.setdefault(config, {})[r["event_id"]] = Cell(
            r["label"] if usable else None,
            r["error"] if r["error"] is not None else (None if usable else "no label"),
            r["latency_ms"], r["drink_start_s"], r["drink_end_s"], r["n"])
    return cells


def run_ids(conn: sqlite3.Connection) -> list[str]:
    return [r[0] for r in conn.execute(
        "SELECT DISTINCT run FROM judgments WHERE run != ? ORDER BY run", (PRODUCTION_RUN,))]


# ---------------------------------------------------------------- run facts

def get_meta(conn: sqlite3.Connection, run: str) -> dict:
    """Facts recorded about a run (models, timeout, GPU memory ...), kept as
    one JSON value in the status table."""
    row = conn.execute("SELECT value FROM status WHERE key = ?", (f"eval_run:{run}",)).fetchone()
    return json.loads(row["value"]) if row else {}


def put_meta(conn: sqlite3.Connection, run: str, meta: dict) -> None:
    with conn:
        conn.execute("INSERT INTO status(key, value, updated_ts) VALUES(?, ?, ?) "
                     "ON CONFLICT(key) DO UPDATE SET value = excluded.value, "
                     "updated_ts = excluded.updated_ts",
                     (f"eval_run:{run}", json.dumps(meta), time.time()))
