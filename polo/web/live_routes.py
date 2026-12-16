"""Live updates pushed to open pages: /live. Owned by the live feature.

`GET /live/stream` is a Server-Sent Events stream. Every page opens one
(static/live.js) and gets:

    retry: 3000                      how long the browser waits before reconnecting

    id: 5f0c2a91d3b7                 a mark of the data as of this message
    event: live
    data: {"state": "idle", "now": 1797358510.2}

    event: live
    data: {"state": "active", "label": "drinking", "started_ts": ..., "since_ts": ...,
           "camera": "Pi camera", "who": "Polo", "frame": "/live/frame", "now": ...}

    event: changed                   something the pages show is different now
    data: {"what": ["verdicts"]}     any of: events, verdicts, labels, alerts, reconnect

    event: shadow                    the model trial has a new result (only /shadow cares)
    data: {}

    : keep-alive                     a comment, every KEEPALIVE_S of silence

The current live state is sent on connect. A browser that reconnects says
which mark it saw last (the Last-Event-ID header, or ?last=); if the data has
moved on in the meantime it gets one `changed` at once.

A stream ends by itself when the browser goes away, when its sign-in stops
being valid, after MAX_STREAM_S (the browser reconnects), and when the server
is told to stop: uvicorn waits for open responses before it exits, so without
that last one a single open tab would keep a restart of the site waiting.

The website and the worker are separate processes, so the stream learns of
changes by reading the database: one small read-only query every POLL_S,
shared by all open streams, on a connection taken from the pool for that
query alone and run off the event loop. Nothing here writes.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import signal
import threading
import time
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import PlainTextResponse, Response, StreamingResponse

from .. import auth, live
from . import deps

router = APIRouter(dependencies=[Depends(deps.require_user)])

POLL_S = 1.0                # how often the database is asked what is new
KEEPALIVE_S = 20.0          # silence longer than this gets a comment line
MAX_STREAM_S = 30 * 60.0    # a stream ends after this; the browser opens a new one
SESSION_CHECK_S = 60.0      # how often a stream checks that its sign-in still holds
MAX_STREAMS = 12            # open streams in all
MAX_STREAMS_PER_USER = 4    # a browser allows about six connections to one site
RETRY_MS = 3000
BUSY_RETRY_S = 30
# A waiting stream wakes this often to see whether the server is stopping.
STOP_CHECK_S = 0.25

# What `changed` can name. Shadow verdicts are kept out of it: they change
# nothing the ordinary pages show.
TOPICS = ("events", "verdicts", "labels", "alerts")

_SNAPSHOT_SQL = """
    SELECT (SELECT value FROM status WHERE key = 'live') AS live,
           (SELECT id FROM events ORDER BY id DESC LIMIT 1) AS events,
           (SELECT id FROM judgments WHERE run = 'production' ORDER BY id DESC LIMIT 1) AS verdicts,
           (SELECT COUNT(*) || ':' || COALESCE(MAX(id), 0) || ':' || COALESCE(MAX(end_ts), 0)
                   || ':' || COALESCE(SUM(duration_s), 0) FROM sessions) AS sessions,
           (SELECT COUNT(*) || ':' || COALESCE(MAX(updated_ts), 0) FROM labels) AS labels,
           (SELECT COUNT(*) || ':' || COALESCE(MAX(id), 0) || ':' || COUNT(seen_ts)
                   FROM alerts) AS alerts,
           (SELECT id FROM judgments WHERE run = 'shadow' ORDER BY id DESC LIMIT 1) AS shadow,
           (SELECT GROUP_CONCAT(name, char(10)) FROM
                (SELECT name FROM cats WHERE active = 1 ORDER BY id LIMIT 2)) AS cats"""


@dataclass(frozen=True)
class Snapshot:
    live: dict               # the state to show: idle, or an active one whose folder exists
    marks: dict              # topic -> a value that differs whenever the topic's data does
    shadow: object
    who: str | None          # the cat's name when the household has one cat; "A cat" for
                             # several (which one is not known before the event is judged)
    taken: float             # time.monotonic()

    @property
    def mark(self) -> str:
        """One short text for all topics together: the stream's event id."""
        text = "|".join(f"{k}={self.marks[k]}" for k in TOPICS)
        return hashlib.blake2s(text.encode(), digest_size=6).hexdigest()

    def changed_since(self, older: "Snapshot") -> list[str]:
        return [k for k in TOPICS if self.marks[k] != older.marks[k]]


class Watch:
    """What the database says now, for all streams of one app. Read at most
    once per POLL_S however many streams are open; also counts the streams."""

    def __init__(self, pool: deps.Pool, data_dir: Path):
        self.pool = pool
        self.data_dir = data_dir
        self._lock = threading.Lock()
        self._snapshot: Snapshot | None = None
        self._slots: dict[int, tuple[int, float]] = {}   # slot -> (user id, opened at)
        self._next_slot = 0

    def snapshot(self, max_age: float | None = None) -> Snapshot:
        """Blocking: call it from a worker thread."""
        max_age = POLL_S * 0.8 if max_age is None else max_age
        with self._lock:
            snap = self._snapshot
            if snap is not None and time.monotonic() - snap.taken < max_age:
                return snap
            conn = self.pool.acquire()
            try:
                row = conn.execute(_SNAPSHOT_SQL).fetchone()
            finally:
                self.pool.release(conn)
            state = live.parse(row["live"])
            if live.event_dir_of(state, self.data_dir) is None:
                # Idle, or the worker has not caught up with the folder closing.
                state = dict(live.IDLE)
            cats = (row["cats"] or "").split("\n") if row["cats"] else []
            marks = {"events": row["events"], "labels": row["labels"], "alerts": row["alerts"],
                     # The sessions follow a drinking verdict a moment later, and
                     # the pages show both.
                     "verdicts": f"{row['verdicts']}/{row['sessions']}"}
            self._snapshot = Snapshot(state, marks, row["shadow"],
                                      cats[0] if len(cats) == 1 else "A cat" if cats else None,
                                      time.monotonic())
            return self._snapshot

    def session_ok(self, token_hash: str) -> bool:
        """Whether the sign-in a stream was opened with still holds. Blocking."""
        conn = self.pool.acquire()
        try:
            row = conn.execute("SELECT expires_ts FROM auth_sessions WHERE token_hash = ?",
                               (token_hash,)).fetchone()
        finally:
            self.pool.release(conn)
        return row is not None and row[0] > time.time()

    # -- counting the streams -------------------------------------------------

    def join(self, user_id: int) -> int | None:
        """A slot for one more stream, or None when there are too many."""
        now = time.monotonic()
        with self._lock:
            # A slot whose stream never got to run its clean-up cannot be
            # older than a stream may be.
            for slot, (_user, opened) in list(self._slots.items()):
                if now - opened > MAX_STREAM_S + 60:
                    del self._slots[slot]
            mine = sum(1 for user, _opened in self._slots.values() if user == user_id)
            if len(self._slots) >= MAX_STREAMS or mine >= MAX_STREAMS_PER_USER:
                return None
            self._next_slot += 1
            self._slots[self._next_slot] = (user_id, now)
            return self._next_slot

    def leave(self, slot: int) -> None:
        with self._lock:
            self._slots.pop(slot, None)

    @property
    def streams(self) -> int:
        return len(self._slots)


_watch_lock = threading.Lock()


def watch_of(app) -> Watch:
    with _watch_lock:
        found = getattr(app.state, "live_watch", None)
        if found is None:
            found = app.state.live_watch = Watch(app.state.pool, app.state.data_dir)
        return found


# -- stopping with the server ----------------------------------------------------

_stop = {"hooked": False, "stopping": False}


def _watch_for_shutdown() -> None:
    """Makes SIGTERM and SIGINT end the open streams as well.

    The server's own handler stays in charge: ours notes that the process was
    told to stop and then calls it. Signal handlers can only be set from the
    main thread, which is where uvicorn runs the app; anywhere else (the
    tests) this does nothing.
    """
    if _stop["hooked"] or threading.current_thread() is not threading.main_thread():
        return
    _stop["hooked"] = True
    for sig in (signal.SIGTERM, signal.SIGINT):
        previous = signal.getsignal(sig)
        if previous in (signal.SIG_IGN, None):
            continue  # ignored, or set by something Python cannot call: leave it

        def handler(signum, frame, previous=previous):
            _stop["stopping"] = True
            if callable(previous):
                previous(signum, frame)
            else:  # the default action: put it back and let it happen
                signal.signal(signum, signal.SIG_DFL)
                signal.raise_signal(signum)

        signal.signal(sig, handler)


async def _pause(seconds: float) -> bool:
    """Waits; False as soon as the server is stopping."""
    end = time.monotonic() + seconds
    while not _stop["stopping"]:
        left = end - time.monotonic()
        if left <= 0:
            return True
        await asyncio.sleep(min(left, STOP_CHECK_S))
    return False


def live_message(snap: Snapshot) -> dict:
    """What the browser is told about the live state. The folder's path stays
    on the server; the browser asks /live/frame for the picture."""
    state = snap.live
    if state.get("state") != "active":
        return {"state": "idle", "now": round(time.time(), 1)}
    return {"state": "active", "label": state.get("label"),
            "started_ts": state.get("started_ts"), "since_ts": state.get("since_ts"),
            "camera": state.get("camera") or "", "who": snap.who,
            "frame": "/live/frame", "now": round(time.time(), 1)}


def sse(event: str, data: dict, mark: str) -> str:
    return f"id: {mark}\nevent: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n"


async def events(watch: Watch, slot: int, token_hash: str, last_mark: str, disconnected):
    """The body of one stream. `disconnected` is an async callable that says
    whether the client has gone."""
    try:
        opened = spoke = checked = time.monotonic()
        snap = await asyncio.to_thread(watch.snapshot)
        yield f"retry: {RETRY_MS}\n\n" + sse("live", live_message(snap), snap.mark)
        if last_mark and last_mark != snap.mark:
            # Things changed while this browser was not listening.
            yield sse("changed", {"what": ["reconnect"]}, snap.mark)
        while await _pause(POLL_S):
            now = time.monotonic()
            if await disconnected() or now - opened >= MAX_STREAM_S:
                return
            if now - checked >= SESSION_CHECK_S:
                checked = now
                if not await asyncio.to_thread(watch.session_ok, token_hash):
                    return  # signed out, or the sign-in ran out
            newer = await asyncio.to_thread(watch.snapshot)
            out = ""
            if newer.live != snap.live:
                out += sse("live", live_message(newer), newer.mark)
            what = newer.changed_since(snap)
            if what:
                out += sse("changed", {"what": what}, newer.mark)
            if newer.shadow != snap.shadow:
                out += sse("shadow", {}, newer.mark)
            snap = newer
            if not out and now - spoke >= KEEPALIVE_S:
                out = ": keep-alive\n\n"
            if out:
                spoke = now
                yield out
    finally:
        watch.leave(slot)


async def _give_back_the_request_connection(request: Request) -> None:
    """Returns the pooled connection that the sign-in check used.

    FastAPI closes a request's dependencies when the response has been sent,
    which for a stream is when the browser leaves: the connection from
    deps.get_conn would stay out of the pool all that time. The stack that
    holds it is closed here instead, before the stream starts; closing it a
    second time, when FastAPI gets to it, does nothing. If a FastAPI version
    keeps it elsewhere, the connection is simply held as before (a test
    notices).
    """
    stack = request.scope.get("fastapi_inner_astack")
    if isinstance(stack, AsyncExitStack):
        await stack.aclose()


@router.get("/live/stream")
async def live_stream(request: Request, last: str = ""):
    user: auth.AuthSession = request.state.user
    await _give_back_the_request_connection(request)
    _watch_for_shutdown()
    watch = watch_of(request.app)
    slot = watch.join(user.user_id)
    if slot is None:
        # live.js tries again later; an EventSource does not retry by itself
        # after an error status.
        return PlainTextResponse("Too many live connections. Close a tab and try again.",
                                 status_code=503, headers={"Retry-After": str(BUSY_RETRY_S)})
    last_mark = (request.headers.get("last-event-id") or last)[:40]
    return StreamingResponse(
        events(watch, slot, user.token_hash, last_mark, request.is_disconnected),
        media_type="text/event-stream",
        # no-transform and X-Accel-Buffering keep proxies from holding lines back.
        headers={"Cache-Control": "no-store, no-transform", "X-Accel-Buffering": "no"})


@router.get("/live/frame")
def live_frame(request: Request):
    """The newest complete frame of the event being recorded: the banner's
    small picture. 404 when nothing is being recorded."""
    snap = watch_of(request.app).snapshot()
    event_dir = live.event_dir_of(snap.live, request.app.state.data_dir)
    frame = live.newest_frame(event_dir) if event_dir is not None else None
    if frame is None:
        raise HTTPException(404, "Nothing is being recorded right now.")
    return Response(frame[1], media_type="image/jpeg", headers={"Cache-Control": "no-store"})
