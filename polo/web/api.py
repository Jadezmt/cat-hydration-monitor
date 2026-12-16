"""The HTTP API for cameras: /api/v1. Authenticated by a device token, not a
sign-in session, so it has no CSRF check. Owned by the devices feature.

A capture node (another Pi with a camera, running pi/capture.py and
pi/uploader.py) sends `Authorization: Bearer <token>` with every request.
Answers are JSON; an error is {"error": "..."} with one of these statuses:

    400  the request is malformed or its content is not acceptable
    401  no token, or one that belongs to no camera
    403  the camera is switched off on the hub
    409  another event of this camera already has that name
    411  a body was sent without a Content-Length
    413  the body, or one frame, is larger than allowed
    507  the hub's disk is too full to store the event (try again later)

Routes:

    GET  /api/v1/ping       checks the token; says which camera it is, the
                            hub's time and the upload limits
    POST /api/v1/heartbeat  "I am alive". The body is empty, or one JPEG frame
                            (Content-Type: image/jpeg) kept as the camera's
                            picture on the Cameras page
    POST /api/v1/events     one closed event, as multipart/form-data:
                              name    its folder on the node: 2026-12-07/220327
                              meta    the text of its event.json
                              frames  one file part per frame listed in meta,
                                      each with its file name (f_0000.jpg ...)
                            Answers 201 {"status": "stored"} or, when this
                            camera already sent the event (same name, or same
                            start time), 200 {"status": "already_stored"}.

An event is written to `devices/<id>/events/<date>/<time>.part`, flushed to
the card, and only then renamed to its final name and given its `events`
row. Whatever stops in between leaves a ".part" folder, which nothing reads
and which the next attempt replaces, or a complete folder without a row,
which the next attempt replaces too (and which polo.ingest.scan would record
by itself). So an upload that did not get its answer can simply be sent again.

SD card: a request writes to the database only when it stores an event; the
"last seen" time is written at most once a minute per camera.
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import shutil
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.routing import APIRoute
from PIL import Image
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import ClientDisconnect

from .. import devices, ingest
from . import deps

log = logging.getLogger("polo.api")

# pi/capture.py ends an event after 120 s; at its 2 fps that is 244 frames.
MAX_FRAMES = 600
# A 640x480 frame is 30-60 KB. Starlette keeps an uploaded file of up to 1 MB
# in memory, so a frame within this limit never touches the card on its way in.
MAX_FRAME_BYTES = 1_000_000
MAX_META_BYTES = 1_000_000
MAX_EVENT_BYTES = 64_000_000     # the whole request
MAX_FRAME_SIDE = 4096            # pixels
MAX_EVENT_S = 3600.0
# A node whose clock is wrong would put its events on the wrong day.
MAX_FUTURE_S = 24 * 3600.0
MIN_START_TS = datetime(2020, 1, 1).timestamp()
# Uploads stop when the hub's disk has less than this left: the same floor at
# which pi/capture.py stops saving events.
MIN_FREE_BYTES = 2_000_000_000
# The heartbeat picture is replaced no more often than this.
HEARTBEAT_FRAME_EVERY_S = 5 * 60.0

_NAME = re.compile(r"\d{4}-\d{2}-\d{2}/\d{6}")
_FRAME_NAME = re.compile(r"f_\d{4}\.jpg")
# Events are stored one at a time: the website is one process on a Pi, and
# two uploads writing the same folder must never interleave.
_store_lock = threading.Lock()


class _JsonErrors(APIRoute):
    """Answers errors as JSON. The site's own handlers answer with pages or
    plain text, which is right for a browser and wrong for a program."""

    def get_route_handler(self):
        handler = super().get_route_handler()

        async def with_json_errors(request: Request) -> Response:
            try:
                return await handler(request)
            except StarletteHTTPException as e:
                return JSONResponse({"error": str(e.detail)}, e.status_code, headers=e.headers)
            except RequestValidationError:
                return JSONResponse({"error": "The request was not understood."}, 400)

        return with_json_errors


def require_device(request: Request,
                   conn: sqlite3.Connection = Depends(deps.get_conn)) -> sqlite3.Row:
    """The camera whose token the request carries, or no entry. This is the
    API's only access control; it is a dependency of the router, so a route
    cannot forget it. It runs before anything of the request's body is read."""
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    device = devices.by_token(conn, token.strip()) if scheme.lower() == "bearer" else None
    if device is None:
        raise HTTPException(401, "Missing or wrong camera token.",
                            headers={"WWW-Authenticate": "Bearer"})
    if not device["enabled"]:
        raise HTTPException(403, "This camera is switched off on the hub.")
    return device


router = APIRouter(prefix="/api/v1", route_class=_JsonErrors,
                   dependencies=[Depends(require_device)])


def _body_length(request: Request, limit: int) -> int:
    """The announced size of the body. A body of unknown size is refused, so
    that nothing larger than the limit is ever read."""
    if "transfer-encoding" in request.headers:
        raise HTTPException(411, "Send the body with a Content-Length.")
    try:
        length = int(request.headers.get("content-length", "0"))
    except ValueError:
        raise HTTPException(400, "Content-Length is not a number.") from None
    if length < 0:
        raise HTTPException(400, "Content-Length is not a number.")
    if length > limit:
        raise HTTPException(413, f"The request is larger than {limit} bytes.")
    return length


def _check_jpeg(data: bytes, what: str) -> None:
    """Raises unless `data` is a JPEG that decodes completely (a file cut
    short does not) and is no larger than a camera frame can be."""
    try:
        if not data.startswith(b"\xff\xd8\xff"):
            raise ValueError("not a JPEG")
        with Image.open(io.BytesIO(data), formats=["JPEG"]) as im:
            width, height = im.size
            if not (0 < width <= MAX_FRAME_SIDE and 0 < height <= MAX_FRAME_SIDE):
                raise ValueError("too large")
            im.load()
    except Exception:
        raise HTTPException(400, f"{what} is not a complete JPEG image of at most "
                                 f"{MAX_FRAME_SIDE} pixels a side.") from None


def _device_info(device: sqlite3.Row) -> dict:
    return {"id": device["id"], "name": device["name"], "bowl": device["bowl"]}


# --- ping and heartbeat ------------------------------------------------------

@router.get("/ping")
def ping(device: sqlite3.Row = Depends(require_device),
         conn: sqlite3.Connection = Depends(deps.get_conn)):
    now = time.time()
    devices.touch(conn, device["id"], now)
    return {"ok": True, "device": _device_info(device), "time": now,
            "limits": {"max_frames": MAX_FRAMES, "max_frame_bytes": MAX_FRAME_BYTES,
                       "max_event_bytes": MAX_EVENT_BYTES}}


def _store_heartbeat(data_dir: Path, device_id: int, frame: bytes) -> bool:
    """Keeps `frame` as the camera's picture, unless the one already there is
    recent. Returns whether it was written."""
    _check_jpeg(frame, "The heartbeat frame")
    target = devices.heartbeat_file(data_dir, device_id)
    try:
        if time.time() - target.stat().st_mtime < HEARTBEAT_FRAME_EVERY_S:
            return False
    except OSError:
        pass
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    part.write_bytes(frame)
    os.replace(part, target)
    return True


@router.post("/heartbeat")
async def heartbeat(request: Request, device: sqlite3.Row = Depends(require_device),
                    conn: sqlite3.Connection = Depends(deps.get_conn)):
    length = _body_length(request, MAX_FRAME_BYTES)
    frame = await request.body() if length else b""
    data_dir: Path = request.app.state.data_dir

    def work() -> bool:
        stored = bool(frame) and _store_heartbeat(data_dir, device["id"], frame)
        devices.touch(conn, device["id"], time.time())
        return stored

    stored = await run_in_threadpool(work)
    return {"ok": True, "time": time.time(), "frame_stored": stored}


# --- events ------------------------------------------------------------------

class _Upload:
    """One event as it arrived, checked as far as that is possible without
    looking inside the frames."""

    def __init__(self, name: str, meta_text: str, event: dict, files: dict[str, UploadFile]):
        self.name = name            # 2026-12-07/220327
        self.meta_text = meta_text
        self.event = event          # ingest.parse_meta's result
        self.files = files          # frame file name -> uploaded file


def _text_field(form, key: str) -> str:
    value = form.get(key)
    if not isinstance(value, str) or not value.strip():
        raise HTTPException(400, f"The form field '{key}' is missing.")
    return value


def _read_form(form, now: float) -> _Upload:
    extra = set(form.keys()) - {"name", "meta", "frames"}
    if extra:
        raise HTTPException(400, f"Unknown form field: {sorted(extra)[0][:40]}.")

    name = _text_field(form, "name").strip()
    try:
        if not _NAME.fullmatch(name):
            raise ValueError
        datetime.strptime(name, "%Y-%m-%d/%H%M%S")
    except ValueError:
        raise HTTPException(400, "'name' must be the event's folder, like "
                                 "2026-12-07/220327.") from None

    meta_text = _text_field(form, "meta")
    try:
        meta = json.loads(meta_text)
        if not isinstance(meta, dict):
            raise ValueError("not a JSON object")
        if not isinstance(meta.get("frames"), list) or len(meta["frames"]) > MAX_FRAMES:
            raise ValueError(f"it must list 1 to {MAX_FRAMES} frames")
        event = ingest.parse_meta(meta)
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError) as e:
        raise HTTPException(400, f"'meta' is not a usable event.json: "
                                 f"{type(e).__name__}: {str(e)[:120]}") from None
    listed = [f["file"] for f in event["frames"]]
    for file_name in listed:
        if not _FRAME_NAME.fullmatch(file_name):
            raise HTTPException(400, f"Frame name {file_name[:40]!r} is not like f_0000.jpg.")
    if len(set(listed)) != len(listed):
        raise HTTPException(400, "'meta' lists a frame twice.")
    if not MIN_START_TS <= event["start_ts"] <= now + MAX_FUTURE_S:
        raise HTTPException(400, f"The event starts at {event['started_at']}, which the hub "
                                 "cannot believe. Check the camera's clock.")
    if event["end_ts"] - event["start_ts"] > MAX_EVENT_S:
        raise HTTPException(400, "The event is longer than an hour.")

    files: dict[str, UploadFile] = {}
    for part in form.getlist("frames"):
        if not isinstance(part, UploadFile):
            raise HTTPException(400, "Every 'frames' part must be a file.")
        file_name = part.filename or ""
        if file_name not in listed:
            raise HTTPException(400, f"Frame {file_name[:40]!r} was sent but is not listed "
                                     "in 'meta'.")
        if file_name in files:
            raise HTTPException(400, f"Frame {file_name} was sent twice.")
        if (part.size or 0) > MAX_FRAME_BYTES:
            raise HTTPException(413, f"Frame {file_name} is larger than "
                                     f"{MAX_FRAME_BYTES} bytes.")
        files[file_name] = part
    missing = [f for f in listed if f not in files]
    if missing:
        raise HTTPException(400, f"{len(missing)} of the {len(listed)} frames listed in 'meta' "
                                 f"were not sent (first: {missing[0]}).")
    return _Upload(name, meta_text, event, files)


def _already_stored(conn: sqlite3.Connection, device_id: int, rel: str,
                    start_ts: float) -> sqlite3.Row | None:
    """The row of this event if the camera sent it before: the same folder
    name with the same start, or the same start under another name. Raises
    409 when the name is taken by a different event."""
    row = conn.execute("SELECT id, path, start_ts, device_id FROM events WHERE path = ?",
                       (rel,)).fetchone()
    if row is not None:
        if abs(row["start_ts"] - start_ts) >= 0.001:
            raise HTTPException(409, "A different event of this camera is already stored "
                                     f"as {rel.split('/events/')[-1]}.")
        return row
    return conn.execute(
        "SELECT id, path, start_ts, device_id FROM events WHERE device_id = ? "
        "AND start_ts > ? AND start_ts < ? ORDER BY id LIMIT 1",
        (device_id, start_ts - 0.001, start_ts + 0.001)).fetchone()


def _free_bytes(path: Path) -> int:
    while not path.exists() and path != path.parent:
        path = path.parent
    return shutil.disk_usage(path).free


def _flush_folder(path: Path) -> None:
    """Makes a rename inside `path` survive a power cut."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass  # not every file system can flush a folder
    finally:
        os.close(fd)


def _answer(status: str, row: sqlite3.Row) -> dict:
    return {"ok": True, "status": status, "event_id": row["id"], "path": row["path"]}


def _store(conn: sqlite3.Connection, data_dir: Path, device: sqlite3.Row, upload: _Upload,
           now: float) -> tuple[int, dict]:
    """Stores one checked upload. Returns (HTTP status, answer)."""
    device_id = device["id"]
    rel = f"{ingest.device_events(device_id)}/{upload.name}"
    with _store_lock:
        row = _already_stored(conn, device_id, rel, upload.event["start_ts"])
        if row is not None:
            devices.touch(conn, device_id, now)
            return 200, _answer("already_stored", row)

        frames, total = [], len(upload.meta_text.encode())
        for file_name, part in upload.files.items():
            data = part.file.read(MAX_FRAME_BYTES + 1)
            if len(data) > MAX_FRAME_BYTES:
                raise HTTPException(413, f"Frame {file_name} is larger than "
                                         f"{MAX_FRAME_BYTES} bytes.")
            _check_jpeg(data, f"Frame {file_name}")
            frames.append((file_name, data))
            total += len(data)

        final = data_dir / rel
        if _free_bytes(final.parent) - total < MIN_FREE_BYTES:
            raise HTTPException(507, "The hub's disk is too full to store more events.")

        part_dir = final.with_name(final.name + ".part")
        shutil.rmtree(part_dir, ignore_errors=True)      # an earlier attempt that stopped halfway
        try:
            part_dir.mkdir(parents=True)
            for file_name, data in frames:
                (part_dir / file_name).write_bytes(data)
            (part_dir / "event.json").write_text(upload.meta_text, encoding="utf-8")
            os.sync()        # the frames are on the card before the folder gets its real name
            if final.exists():
                # Stored once before, but its row never made it (a crash at
                # just that moment): this copy takes its place.
                shutil.rmtree(final)
            os.rename(part_dir, final)
        except BaseException:
            shutil.rmtree(part_dir, ignore_errors=True)
            raise
        _flush_folder(final.parent)
        ingest.record(conn, [(rel, upload.event, device_id)], now)
        row = conn.execute("SELECT id, path FROM events WHERE path = ?", (rel,)).fetchone()
        devices.touch(conn, device_id, now)
    log.info("camera %s (%s): stored %s, %d frames, %.1f MB", device_id, device["name"],
             upload.name, len(frames), total / 1e6)
    return 201, _answer("stored", row)


@router.post("/events")
async def upload_event(request: Request, device: sqlite3.Row = Depends(require_device),
                       conn: sqlite3.Connection = Depends(deps.get_conn)):
    _body_length(request, MAX_EVENT_BYTES)
    if not request.headers.get("content-type", "").startswith("multipart/form-data"):
        raise HTTPException(400, "Send the event as multipart/form-data.")
    data_dir: Path = request.app.state.data_dir
    now = time.time()
    try:
        async with request.form(max_files=MAX_FRAMES, max_fields=4,
                                max_part_size=MAX_META_BYTES) as form:
            upload = _read_form(form, now)
            status, answer = await run_in_threadpool(_store, conn, data_dir, device, upload, now)
    except ClientDisconnect:
        # The node went away mid-upload. Nothing was stored; it will send again.
        return Response(status_code=400)
    return JSONResponse(answer, status)
