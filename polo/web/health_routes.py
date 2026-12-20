"""GET /healthz: is this site up, and on which build and schema.

It is the one page besides the sign-in that needs no account, because the
things that ask are not people: the deploy tool (pi/release.py), which rolls a
release back when the answer is wrong, and Docker's health check. So it says
nothing about the household: no names, no counts, no settings.

It reads two small values and writes nothing.
"""

from __future__ import annotations

import sqlite3
import time
from datetime import datetime

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from .. import config, db
from . import deps

router = APIRouter()


def _age_s(iso: str | None, now: float) -> int | None:
    try:
        return max(0, int(now - datetime.fromisoformat(iso).timestamp()))
    except (TypeError, ValueError):
        return None


@router.get("/healthz")
def healthz(conn: sqlite3.Connection = Depends(deps.get_conn)) -> JSONResponse:
    body: dict = {"status": "ok", "release": config.RELEASE, "schema": None,
                  "schema_expected": len(db.MIGRATIONS), "worker_last_run_age_s": None}
    try:
        body["schema"] = db.schema_version(conn)
        row = conn.execute("SELECT value FROM status WHERE key = 'worker_last_run'").fetchone()
        body["worker_last_run_age_s"] = _age_s(row["value"] if row else None, time.time())
    except sqlite3.Error as e:
        body["status"] = "database: " + type(e).__name__
    else:
        if body["schema"] != body["schema_expected"]:
            body["status"] = "schema"
    return JSONResponse(body, status_code=200 if body["status"] == "ok" else 503)
