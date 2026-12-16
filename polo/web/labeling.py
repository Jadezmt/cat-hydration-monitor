"""Saving a person's answer for an event.

Two kinds of answer exist and the difference matters for the model
comparison in the course report:

  blind   given on the Label page, where no model verdict is shown. These are
          the ground truth for evaluation.
  review  given on the Sessions or Events pages, next to the model's verdict.

A review never downgrades a blind label it agrees with: if the event already
has a blind label with the same value, nothing is written.

A label can also say which cat it was (labels.cat_id), and a person's choice
of cat wins over the model's. The rules, in one place (`_cat_for`):

  - Only a label that puts a cat at the bowl (drinking, sniffing) has a cat.
  - A cat the person names is stored.
  - Otherwise a cat this person chose earlier for the event is kept.
  - Otherwise, with exactly one active cat, the label gets that cat: there is
    nobody else it could be.
  - Otherwise (several cats, none named) the label's cat stays NULL, which
    means "the person did not say": the model's answer stands.

`set_cat` changes only the cat. On an event nobody has labelled yet it has to
create a label to hold the choice: a review label that repeats the model's
label and drinking span, so nothing else about the event changes.

Every change ends with polo.sessions.rebuild, because sessions are derived
from the effective labels and are kept per cat.
"""

from __future__ import annotations

import json
import sqlite3
import time

from .. import sessions
from ..core import LABELS

# Labels that put a cat at the bowl; only those have a cat.
AT_BOWL = ("drinking", "sniffing")


class LabelError(ValueError):
    pass


def session_gap(conn: sqlite3.Connection) -> float:
    """The gap that merges drinking events into one session: the owner's
    setting, else the default. One shared reader, so the site, the worker and
    retention always rebuild with the same value."""
    return sessions.gap_setting(conn)


def rebuild(conn: sqlite3.Connection) -> int:
    return sessions.rebuild(conn)


def _check_label(label: str) -> str:
    if label not in LABELS:
        raise LabelError(f"Unknown label: {label!r}")
    return label


def _check_cat(conn: sqlite3.Connection, cat_id: int | None) -> int | None:
    """A cat a person named must exist. It may be one that no longer lives
    here: an old event can still be put right."""
    if cat_id is not None and conn.execute("SELECT 1 FROM cats WHERE id = ?",
                                           (cat_id,)).fetchone() is None:
        raise LabelError("That cat does not exist.")
    return cat_id


def only_cat(conn: sqlite3.Connection) -> int | None:
    """The id of the active cat when there is exactly one, else None."""
    rows = conn.execute("SELECT id FROM cats WHERE active = 1 LIMIT 2").fetchall()
    return rows[0][0] if len(rows) == 1 else None


def _cat_for(conn: sqlite3.Connection, label: str, named: int | None,
             earlier: int | None) -> int | None:
    """The cat to store with a label; see the rules at the top of this file.
    `named` is the cat given with this answer, `earlier` the cat already on
    the event's label."""
    if label not in AT_BOWL:
        return None
    if named is not None:
        return named
    if earlier is not None:
        return earlier
    return only_cat(conn)


def _upsert(conn: sqlite3.Connection, event_id: int, label: str, start_s: float | None,
            end_s: float | None, source: str, user_id: int | None,
            cat_id: int | None = None) -> None:
    conn.execute(
        """INSERT INTO labels(event_id, label, drink_start_s, drink_end_s, source, user_id,
                              updated_ts, cat_id) VALUES(?,?,?,?,?,?,?,?)
           ON CONFLICT(event_id) DO UPDATE SET
               label = excluded.label, drink_start_s = excluded.drink_start_s,
               drink_end_s = excluded.drink_end_s, source = excluded.source,
               user_id = excluded.user_id, updated_ts = excluded.updated_ts,
               cat_id = excluded.cat_id""",
        (event_id, label, start_s, end_s, source, user_id, time.time(), cat_id))


def save_blind(conn: sqlite3.Connection, event_id: int, label: str,
               drink_start_s: float | None = None, drink_end_s: float | None = None,
               user_id: int | None = None) -> None:
    """Stores a label given without sight of the model's verdict.

    For drinking, the span is the time of the first and last drinking frame in
    seconds from the event start; both or neither. Without a span the columns
    stay NULL ("drinking, extent not marked"). Refuses an event that already
    has a review label: that answer was given with the verdict visible, and
    relabelling it here would pass it off as blind.
    """
    _check_label(label)
    event = conn.execute("SELECT id, frames FROM events WHERE id = ?", (event_id,)).fetchone()
    if event is None:
        raise LabelError("That event no longer exists.")
    times = [f["t"] for f in json.loads(event["frames"] or "[]")]
    if not times:
        raise LabelError("The frames of this clip have been deleted to save space, "
                         "so there is nothing to label it by.")
    existing = conn.execute("SELECT source, cat_id FROM labels WHERE event_id = ?",
                            (event_id,)).fetchone()
    if existing and existing["source"] != "blind":
        raise LabelError("This event was already checked next to the model's answer, "
                         "so it cannot be labelled blind.")
    start_s = end_s = None
    if label == "drinking" and (drink_start_s is not None or drink_end_s is not None):
        if drink_start_s is None or drink_end_s is None:
            raise LabelError("Mark both the first and the last drinking frame, or neither.")
        last = max(times)
        if not (0 <= drink_start_s <= drink_end_s <= last + 1e-6):
            raise LabelError("The drinking span must lie inside the event, start before end.")
        start_s, end_s = float(drink_start_s), float(drink_end_s)
    # The Label page does not ask which cat (it shows nothing the model said,
    # and the cat is not what the models are scored on).
    cat_id = _cat_for(conn, label, None, existing["cat_id"] if existing else None)
    with conn:
        _upsert(conn, event_id, label, start_s, end_s, "blind", user_id, cat_id)
    rebuild(conn)


def save_review(conn: sqlite3.Connection, event_ids: list[int], label: str,
                user_id: int | None = None, cat_id: int | None = None) -> int:
    """Confirms or corrects events while the model's verdict is on screen.
    Returns how many labels were written.

    An event whose existing label already has this value is left alone, which
    keeps a blind label blind. When the person agrees with a model verdict of
    "drinking", the model's drinking span is copied into the label, so that
    confirming a session does not change its length.

    `cat_id` is the cat the person named with the answer, if they did (see the
    rules at the top of this file). On an event whose label already has this
    value it changes the cat alone.
    """
    _check_label(label)
    _check_cat(conn, cat_id)
    written = 0
    with conn:
        for event_id in event_ids:
            row = conn.execute(
                """SELECT e.id, l.label AS human, l.cat_id AS human_cat, v.label AS model,
                          v.drink_start_s, v.drink_end_s
                   FROM events e LEFT JOIN labels l ON l.event_id = e.id
                   LEFT JOIN event_verdict v ON v.event_id = e.id
                   WHERE e.id = ?""", (event_id,)).fetchone()
            if row is None:
                raise LabelError("That event no longer exists.")
            cat = _cat_for(conn, label, cat_id, row["human_cat"])
            if row["human"] == label:
                if cat != row["human_cat"]:
                    conn.execute("UPDATE labels SET cat_id = ? WHERE event_id = ?",
                                 (cat, event_id))
                    written += 1
                continue
            agrees = label == "drinking" and row["model"] == "drinking"
            _upsert(conn, event_id, label, row["drink_start_s"] if agrees else None,
                    row["drink_end_s"] if agrees else None, "review", user_id, cat)
            written += 1
    rebuild(conn)
    return written


def set_cat(conn: sqlite3.Connection, event_ids: list[int], cat_id: int,
            user_id: int | None = None) -> int:
    """Says which cat the events show, changing nothing else about them.
    Returns how many labels were written.

    An event that has a label gets the cat on that label; the label, its span
    and its source stay as they are (a blind label stays blind: the cat is not
    what the models are scored on). An event without one gets a review label
    that repeats the model's label and span. Events that do not show a cat at
    the bowl cannot have a cat and are refused.
    """
    _check_cat(conn, cat_id)
    written = 0
    with conn:
        for event_id in event_ids:
            row = conn.execute(
                """SELECT e.id, l.label AS human, l.cat_id AS human_cat, v.label AS model,
                          v.drink_start_s, v.drink_end_s
                   FROM events e LEFT JOIN labels l ON l.event_id = e.id
                   LEFT JOIN event_verdict v ON v.event_id = e.id
                   WHERE e.id = ?""", (event_id,)).fetchone()
            if row is None:
                raise LabelError("That event no longer exists.")
            if (row["human"] or row["model"]) not in AT_BOWL:
                raise LabelError("Only an event with a cat at the bowl can be given a cat.")
            if row["human"] is not None:
                if row["human_cat"] != cat_id:
                    conn.execute("UPDATE labels SET cat_id = ? WHERE event_id = ?",
                                 (cat_id, event_id))
                    written += 1
                continue
            _upsert(conn, event_id, row["model"], row["drink_start_s"], row["drink_end_s"],
                    "review", user_id, cat_id)
            written += 1
    rebuild(conn)
    return written


def clear(conn: sqlite3.Connection, event_id: int) -> None:
    """Removes the person's label, so the model's verdict applies again."""
    with conn:
        conn.execute("DELETE FROM labels WHERE event_id = ?", (event_id,))
    rebuild(conn)
