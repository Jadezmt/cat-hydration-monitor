"""The pages: home, sessions, events, the blind label queue, analytics,
system, settings, and the frames they show. Every route here needs a session;
the router enforces that, not the individual functions."""

from __future__ import annotations

import shutil
import time
from datetime import datetime, timedelta
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

import httpx
from fastapi import APIRouter, Depends, Form, HTTPException, Query
from fastapi.responses import FileResponse, RedirectResponse, Response

from .. import cats, config, db, stats
from ..core import LABELS
from . import deps, labeling, views
from .deps import Page, admin_page, page
from .formatting import date_short, duration, number

router = APIRouter(dependencies=[Depends(deps.require_user)])

CAMERA_STALE_S = 30 * 60      # heartbeats arrive every 10 minutes
WORKER_STALE_S = 10 * 60
JUDGE_MODELS = ["qwen3.5:2b", "qwen3.5:4b"]
RANGES = (7, 30, 90)
HEATMAP_MAX_DAYS = 35
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
# "devices" holds the events uploaded by other cameras; "cats" the reference photos.
MEDIA_FOLDERS = {"events", "heartbeat", "devices", "cats"}


def _back(p: Page, default: str) -> str:
    """Where a plain (non-HTMX) form post returns to: the page it came from,
    if that page is on this site."""
    referer = urlsplit(p.request.headers.get("referer") or "")
    if referer.path.startswith("/") and referer.netloc == p.request.headers.get("host", ""):
        return referer.path + (f"?{referer.query}" if referer.query else "")
    return default


def _setting_float(conn, key: str, default: float) -> float:
    try:
        return float(db.get_setting(conn, key, "") or default)
    except ValueError:
        return default


# --- home --------------------------------------------------------------------

def _home(p: Page, cat: str = "") -> dict:
    """What the home page shows. With several cats `cat` (?cat=<id>) narrows
    the detail below the cats' cards to one of them."""
    conn, now, hh = p.conn, time.time(), p.household
    cat_id, cat_value = hh.cat_filter(cat) if hh.multi else (None, "")
    if cat_id is not None and not (hh.cat(cat_id) or {}).get("active"):
        cat_id, cat_value = None, ""        # the home page is about the cats that live here
    low_pct = _setting_float(conn, "alert_low_pct", stats.DEFAULT_LOW_PCT)
    gap_hours = _setting_float(conn, "alert_gap_hours", stats.DEFAULT_GAP_ALERT_H)

    # One card per cat, and the drinks nobody could put a name to.
    cat_cards, unknown = [], None
    if hh.multi:
        for c in hh.cats:
            t = stats.today(conn, now, c["id"])
            u = stats.usual(conn, now, cat_id=c["id"])
            cat_cards.append({"cat": c, "today": t, "usual": u,
                              "cmp": stats.compare(t, u, low_pct),
                              "gap_alert": stats.gap_alert(t, gap_hours)})
        week0 = stats.day_start(stats.local_date(now) - timedelta(days=6))
        n_today = stats.today(conn, now, stats.UNIDENTIFIED)["count"]
        n_week = conn.execute("SELECT COUNT(*) FROM sessions WHERE cat_id IS NULL "
                              "AND start_ts >= ? AND start_ts <= ?", (week0, now)).fetchone()[0]
        if n_week:
            unknown = {"today": n_today, "week": n_week}

    picked = next((c for c in cat_cards if c["cat"]["id"] == cat_id), None)
    today = picked["today"] if picked else stats.today(conn, now)
    usual = picked["usual"] if picked else stats.usual(conn, now)
    cmp = stats.compare(today, usual, low_pct)
    t0, length = today["day_start_ts"], today["day_length_s"]

    def mark(start_ts: float, end_ts: float) -> dict:
        return {"left": round(100 * (start_ts - t0) / length, 3),
                "width": round(100 * max(end_ts - start_ts, 0) / length, 3)}

    drinks = [{**mark(s["start_ts"], s["end_ts"]), **s} for s in today["sessions"]]
    other_visits = [{**mark(v["start_ts"], v["end_ts"]), **v}
                    for v in stats.visits(conn, t0, now, labeling.session_gap(conn), cat_id)
                    if not v["drank"]]

    # Meters: today so far against the usual amount by this time of day.
    meters = []
    for label, value, expected, fmt in (
            ("Drinks", today["count"], usual["count_by_now"], number),
            ("Drinking time", today["drinking_s"], usual["drinking_s_by_now"], duration)):
        scale = max(value, expected or 0, 1e-9) * 1.15
        meters.append({"label": label, "value": fmt(value),
                       "expected": fmt(expected) if expected is not None else None,
                       "fill": round(100 * value / scale, 1),
                       "mark": round(100 * expected / scale, 1) if expected else None})

    week = [{"date": d["date"], "count": d["count"], "used": d["used"], "today": False}
            for d in usual["per_day"]]
    week.append({"date": today["date"], "count": today["count"], "used": True, "today": True})
    week_max = max([d["count"] for d in week] + [usual["count_full"] or 0, 1])
    for d in week:
        d["height"] = round(100 * d["count"] / week_max, 1)

    beat = views.heartbeat(p.data_dir)
    counts = stats.counts(conn)
    return {
        "now": now, "today": today, "usual": usual, "cmp": cmp, "low_pct": low_pct,
        "gap_alert": stats.gap_alert(today, gap_hours), "gap_hours": gap_hours,
        "drinks": drinks, "other_visits": other_visits,
        "now_left": round(100 * (now - t0) / length, 3),
        "meters": meters, "week": week,
        "week_avg_top": round(100 * (usual["count_full"] or 0) / week_max, 1),
        "recent": [{**s, "snapshot_url": views.media_url(s["snapshot"])}
                   for s in stats.recent_sessions(conn, 6, now, cat_id)],
        "has_events": counts["events"] > 0,
        "heartbeat": beat,
        "camera_stale": beat is not None and now - beat["ts"] > CAMERA_STALE_S,
        "queue": stats.queue(conn),
        "min_days": stats.MIN_BASELINE_DAYS,
        "cat_cards": cat_cards, "unknown": unknown, "cat_value": cat_value,
        "picked": picked["cat"] if picked else None,
    }


@router.get("/")
def home(p: Page = Depends(page), cat: str = ""):
    return p.render("home.html", **_home(p, cat))


@router.get("/home/live")
def home_live(p: Page = Depends(page), cat: str = ""):
    """The home page body alone; the page re-fetches it every minute, and at
    once when the server reports new data."""
    return p.render("_home_live.html", **_home(p, cat))


@router.get("/more")
def more(p: Page = Depends(page)):
    return p.render("more.html", counts=stats.counts(p.conn))


# --- sessions ----------------------------------------------------------------

@router.get("/sessions")
def sessions_page(p: Page = Depends(page), before: float | None = None, partial: int = 0,
                  cat: str = ""):
    cat_id, cat_value = p.household.cat_filter(cat)
    days, cursor = views.session_days(p.conn, before, cat_id=cat_id)
    template = "_session_days.html" if partial and deps.is_htmx(p.request) else "sessions.html"
    return p.render(template, days=days, cursor=cursor, today=stats.local_date(time.time()),
                    cat_value=cat_value, f_cat=cat_id)


@router.get("/sessions/by-event/{event_id}")
def session_detail(event_id: int, p: Page = Depends(page)):
    """Sessions are addressed by one of their events: session ids are reissued
    on every rebuild, event ids are not."""
    session = views.session_of_event(p.conn, event_id)
    if session is None:
        if views.event_detail(p.conn, event_id) is None:
            raise HTTPException(404, "That event does not exist.")
        return RedirectResponse(f"/events/{event_id}", 303)  # no longer a drink
    return p.render("session.html", s=session, today=stats.local_date(time.time()))


def _optional_cat(text: str) -> int | None:
    """A cat id from a form; empty means the person named no cat."""
    try:
        return int(text) if text.strip() else None
    except ValueError:
        raise HTTPException(400, "Bad cat.") from None


def _required_cat(text: str) -> int:
    cat_id = _optional_cat(text)
    if cat_id is None:
        raise HTTPException(400, "Say which cat.")
    return cat_id


def _event_ids(text: str) -> list[int]:
    try:
        ids = [int(part) for part in text.split(",") if part.strip()]
    except ValueError:
        raise HTTPException(400, "Bad event list.") from None
    if not ids or len(ids) > 200:
        raise HTTPException(400, "Bad event list.")
    return ids


@router.post("/sessions/review")
def session_review(p: Page = Depends(page), event_ids: str = Form(...), label: str = Form(...),
                   cat_id: str = Form("")):
    """Quick answer for a whole session: label "drinking" confirms it, any
    other label says the model was wrong. `cat_id` may name the cat with the
    same answer. Answers with the row to swap in."""
    ids = _event_ids(event_ids)
    try:
        labeling.save_review(p.conn, ids, label, p.user.user_id, _optional_cat(cat_id))
    except labeling.LabelError as e:
        raise HTTPException(400, str(e)) from None
    if not deps.is_htmx(p.request):
        return RedirectResponse(_back(p, "/sessions"), 303)
    session = views.session_of_event(p.conn, ids[0]) if label == "drinking" else None
    if session is not None:
        return p.render("_session_row.html", s=session)
    first = views.event_detail(p.conn, ids[0])
    return p.render("_session_gone.html", e=first, event_ids=event_ids, label=label)


@router.post("/sessions/cat")
def session_cat(p: Page = Depends(page), event_ids: str = Form(...), cat_id: str = Form(...)):
    """Says which cat a whole session was. Its events get the cat and nothing
    else about them changes (see labeling.set_cat)."""
    ids = _event_ids(event_ids)
    try:
        labeling.set_cat(p.conn, ids, _required_cat(cat_id), p.user.user_id)
    except labeling.LabelError as e:
        raise HTTPException(400, str(e)) from None
    if not deps.is_htmx(p.request):
        return RedirectResponse(_back(p, "/sessions"), 303)
    session = views.session_of_event(p.conn, ids[0])
    if session is None or {int(i) for i in session["event_ids"].split(",")} != set(ids):
        # The drink joined another drink of that cat next to it: more than this
        # one row changed, so the page is loaded again.
        return Response(status_code=204, headers={"HX-Refresh": "true"})
    return p.render("_session_row.html", s=session)


# --- events ------------------------------------------------------------------

@router.get("/events")
def events_page(p: Page = Depends(page), label: str = "", checked: str = "",
                before: float | None = None, partial: int = 0, cat: str = ""):
    if label not in ("", "pending", *LABELS):
        label = ""
    if checked not in ("", "yes", "no"):
        checked = ""
    cat_id, cat_value = p.household.cat_filter(cat)
    rows, cursor = views.event_rows(p.conn, label, checked, before, cat_id=cat_id)
    template = "_event_rows.html" if partial and deps.is_htmx(p.request) else "events.html"
    return p.render(template, events=rows, cursor=cursor, f_label=label, f_checked=checked,
                    cat_value=cat_value, f_cat=cat_id,
                    today=stats.local_date(time.time()), counts=stats.counts(p.conn))


def _event_or_404(p: Page, event_id: int) -> dict:
    event = views.event_detail(p.conn, event_id)
    if event is None:
        raise HTTPException(404, "That event does not exist.")
    return event


@router.get("/events/{event_id}")
def event_page(event_id: int, p: Page = Depends(page)):
    return p.render("event.html", e=_event_or_404(p, event_id),
                    today=stats.local_date(time.time()))


def _after_label(p: Page, event_id: int, view: str):
    if not deps.is_htmx(p.request):
        return RedirectResponse(_back(p, f"/events/{event_id}"), 303)
    event = _event_or_404(p, event_id)
    template = "_event_row.html" if view == "row" else "_event_card.html"
    return p.render(template, e=event, today=stats.local_date(time.time()))


@router.post("/events/{event_id}/label")
def event_label(event_id: int, p: Page = Depends(page), label: str = Form(...),
                view: str = Form("card"), cat_id: str = Form("")):
    """A correction or confirmation made next to the model's verdict."""
    try:
        labeling.save_review(p.conn, [event_id], label, p.user.user_id, _optional_cat(cat_id))
    except labeling.LabelError as e:
        raise HTTPException(400, str(e)) from None
    return _after_label(p, event_id, view)


@router.post("/events/{event_id}/cat")
def event_cat(event_id: int, p: Page = Depends(page), cat_id: str = Form(...),
              view: str = Form("card")):
    """Says which cat the event shows, and nothing else (see labeling.set_cat)."""
    _event_or_404(p, event_id)
    try:
        labeling.set_cat(p.conn, [event_id], _required_cat(cat_id), p.user.user_id)
    except labeling.LabelError as e:
        raise HTTPException(400, str(e)) from None
    return _after_label(p, event_id, view)


@router.post("/events/{event_id}/unlabel")
def event_unlabel(event_id: int, p: Page = Depends(page), view: str = Form("card")):
    _event_or_404(p, event_id)
    labeling.clear(p.conn, event_id)
    return _after_label(p, event_id, view)


# --- the blind label queue ---------------------------------------------------

def _label_card(p: Page, event_id: int | None, message: str | None = None,
                status_code: int = 200, full: bool = True):
    event = views.blind_event(p.conn, event_id) if event_id is not None else None
    if event_id is not None and event is None:           # a stale link: carry on with the queue
        event_id = views.next_unlabelled(p.conn)
        event = views.blind_event(p.conn, event_id) if event_id is not None else None
    refused = None
    if event is not None and event["pruned"]:
        refused = "The frames of that clip have been deleted to save space, so it cannot be labelled."
    elif event is not None and event["label_source"] == "review":
        refused = ("That event was already checked next to the model's answer, "
                   "so it cannot be labelled blind.")
    if refused:
        message = refused
        event_id = views.next_unlabelled(p.conn)
        event = views.blind_event(p.conn, event_id) if event_id is not None else None
    context = dict(e=event, message=message, counts=stats.counts(p.conn),
                   back_id=views.last_blind(p.conn, p.user.user_id),
                   today=stats.local_date(time.time()))
    return p.render("label.html" if full else "_label_card.html", status_code, **context)


@router.get("/label")
def label_page(p: Page = Depends(page), event: int | None = None, after: int | None = None):
    """The next event to label, shown without any model verdict.
    ?event= reopens one (only unlabelled or blind-labelled events);
    ?after= skips past one."""
    full = not deps.is_htmx(p.request)
    if event is not None:
        return _label_card(p, event, full=full)
    after_ts = None
    if after is not None:
        row = p.conn.execute("SELECT start_ts FROM events WHERE id = ?", (after,)).fetchone()
        after_ts = row[0] if row else None
    return _label_card(p, views.next_unlabelled(p.conn, after_ts), full=full)


def _optional_float(text: str) -> float | None:
    try:
        return float(text) if text.strip() else None
    except ValueError:
        raise HTTPException(400, "Bad time value.") from None


@router.post("/label/{event_id}")
def label_save(event_id: int, p: Page = Depends(page), label: str = Form(...),
               drink_start_s: str = Form(""), drink_end_s: str = Form("")):
    row = p.conn.execute("SELECT start_ts FROM events WHERE id = ?", (event_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "That event does not exist.")
    try:
        labeling.save_blind(p.conn, event_id, label, _optional_float(drink_start_s),
                            _optional_float(drink_end_s), p.user.user_id)
    except labeling.LabelError as e:
        if deps.is_htmx(p.request):
            return _label_card(p, event_id, message=str(e), status_code=200, full=False)
        raise HTTPException(400, str(e)) from None
    if not deps.is_htmx(p.request):
        return RedirectResponse("/label", 303)
    return _label_card(p, views.next_unlabelled(p.conn, row[0]), full=False)


# --- analytics ---------------------------------------------------------------

def _busiest_hours(hours: list[dict]) -> str | None:
    """The three-hour window with the most drinks, as words."""
    total = sum(h["count"] for h in hours)
    if not total:
        return None
    best = max(range(24), key=lambda h: sum(hours[(h + i) % 24]["count"] for i in range(3)))
    share = 100 * sum(hours[(best + i) % 24]["count"] for i in range(3)) / total
    return f"{best:02d}:00 to {(best + 3) % 24:02d}:00 ({share:.0f}% of drinks)"


@router.get("/analytics")
def analytics(p: Page = Depends(page), days: int = 30, cat: str = ""):
    days = days if days in RANGES else 30
    conn, now, hh = p.conn, time.time(), p.household
    cat_id, cat_value = hh.cat_filter(cat)
    span = stats.analytics_range(conn, days, now)
    if span is None:
        return p.render("analytics.html", empty=True, days=days, ranges=RANGES,
                        cat_value=cat_value, f_cat=cat_id)
    first, last = span
    gap = labeling.session_gap(conn)
    daily = stats.daily(conn, first, last, gap, cat_id)
    hours = stats.by_hour(conn, first, last, cat_id)
    durations = stats.duration_histogram(conn, first, last, cat_id)
    model = stats.model_metrics(conn, first, last)
    heat_first = max(first, last - timedelta(days=HEATMAP_MAX_DAYS - 1))
    heat = stats.heatmap(conn, heat_first, last, cat_id)
    steps = 5
    heat["rows"] = [
        {"date": d, "cells": [{"n": n, "step": 0 if not n else
                               max(1, -(-n * steps // max(heat["max"], 1)))} for n in row]}
        for d, row in zip(heat["days"], heat["counts"])]

    # Averages use whole days only: today is unfinished, and the day recording
    # began is partial too.
    first_ever = stats.first_event_day(conn)
    whole_days = {d["date"] for d in daily if d["date"] != last and d["date"] != first_ever} \
        or {d["date"] for d in daily}
    whole = [d for d in daily if d["date"] in whole_days]
    n_whole = len(whole)
    gaps = [d["longest_gap_s"] for d in daily if d["longest_gap_s"] is not None]
    summary = {
        "days": len(daily), "whole_days": n_whole,
        "drinks_per_day": sum(d["count"] for d in whole) / n_whole,
        "seconds_per_day": sum(d["drinking_s"] for d in whole) / n_whole,
        "total_drinks": sum(d["count"] for d in daily),
        "median_s": durations["median_s"],
        "longest_gap": stats.longest_gap(conn, first, last, cat_id),
        "typical_gap_s": stats.percentile(sorted(gaps), 50),
        "busiest": _busiest_hours(hours),
    }
    charts = {
        "daily": {
            "labels": [date_short(d["date"]) for d in daily],
            "count": [d["count"] for d in daily],
            "minutes": [round(d["drinking_s"] / 60, 2) for d in daily],
            "gap_hours": [None if d["longest_gap_s"] is None else round(d["longest_gap_s"] / 3600, 2)
                          for d in daily],
            "no_drink": [d["visits_no_drink"] for d in daily],
            "drank": [d["visits"] - d["visits_no_drink"] for d in daily],
        },
        "hours": {"labels": [f"{h:02d}" for h in range(24)],
                  "count": [h["count"] for h in hours]},
        "durations": {"labels": [b["label"] for b in durations["buckets"]],
                      "count": [b["count"] for b in durations["buckets"]]},
        "confidence": {
            "labels": [f"{b['lo']:.1f}-{b['hi']:.1f}" for b in model["bins"]],
            "agreed": [b["agreed"] for b in model["bins"]],
            "corrected": [b["corrected"] for b in model["bins"]],
            "unchecked": [b["unchecked"] for b in model["bins"]],
        },
    }

    # With several cats and no filter: who drank how much, as a table and as
    # the split of the two per-day charts.
    by_cat, cat_metrics = [], None
    if hh.show_cats:
        cat_metrics = stats.cat_metrics(conn, first, last)
    if hh.show_cats and cat_id is None:
        series = []
        for row in stats.by_cat(conn, first, last):
            who = stats.UNIDENTIFIED if row["cat_id"] is None else row["cat_id"]
            per_day = {d["date"]: d for d in stats.daily(conn, first, last, gap, who)}
            in_whole = [per_day[d] for d in whole_days]
            by_cat.append({
                **row, "value": "none" if row["cat_id"] is None else str(row["cat_id"]),
                "name": hh.cat_name(row["cat_id"]), "slot": hh.slot(row["cat_id"]),
                "drinks_per_day": sum(d["count"] for d in in_whole) / n_whole,
                "seconds_per_day": sum(d["drinking_s"] for d in in_whole) / n_whole,
                "share_pct": 100.0 * row["count"] / summary["total_drinks"]
                if summary["total_drinks"] else None})
            series.append({"name": by_cat[-1]["name"], "slot": by_cat[-1]["slot"],
                           "count": [per_day[d["date"]]["count"] for d in daily],
                           "minutes": [round(per_day[d["date"]]["drinking_s"] / 60, 2)
                                       for d in daily]})
        if len(series) > 1:
            charts["daily"]["by_cat"] = series
    return p.render("analytics.html", empty=False, days=days, ranges=RANGES, first=first,
                    last=last, summary=summary, charts=charts, heat=heat,
                    visits=stats.visit_share(conn, first, last, gap, cat_id), model=model,
                    labels=LABELS, today=last, cat_value=cat_value, f_cat=cat_id,
                    by_cat=by_cat, cat_metrics=cat_metrics)


# --- system ------------------------------------------------------------------

def _as_ts(value: str | None, fallback: float | None = None) -> float | None:
    """A status value as epoch seconds: a number, an ISO time, or else the
    time the row was written."""
    if value:
        try:
            number_ = float(value)
            if number_ > 1e9:
                return number_
        except ValueError:
            try:
                return datetime.fromisoformat(value).timestamp()
            except ValueError:
                pass
    return fallback


def _as_int(value: str | None) -> int | None:
    try:
        return int(float(value)) if value not in (None, "") else None
    except ValueError:
        return None


def _judge_module():
    """polo.judge, or None when it is missing or broken. It is written and
    owned by the pipeline; the site only reads its prompt ids."""
    try:
        from .. import judge
        return judge
    except Exception:
        return None


def judge_settings(conn) -> dict:
    """The model, prompt and thinking flag the worker will use, resolved the
    way polo.worker resolves them: settings table, then environment defaults,
    then the judge's own default prompt."""
    thinking = (db.get_setting(conn, "judge_thinking") or "").strip().lower()
    judge = _judge_module()
    return {
        "model": (db.get_setting(conn, "judge_model") or "").strip() or config.DEFAULT_MODEL,
        "prompt": (db.get_setting(conn, "judge_prompt") or "").strip() or config.DEFAULT_PROMPT
        or getattr(judge, "DEFAULT_PROMPT", ""),
        "thinking": thinking in ("1", "true", "yes", "on") if thinking
        else config.DEFAULT_THINKING,
    }


def _dir_for_disk(path: Path) -> Path:
    while not path.exists() and path != path.parent:
        path = path.parent
    return path


@router.get("/system")
def system(p: Page = Depends(page)):
    conn, now = p.conn, time.time()
    raw = db.get_status(conn)

    def value(key: str) -> str | None:
        return raw[key]["value"] if key in raw else None

    def updated(key: str) -> float | None:
        return raw[key]["updated_ts"] if key in raw else None

    ok_ts = _as_ts(value("ollama_last_ok"), updated("ollama_last_ok"))
    error_text = (value("ollama_last_error") or "").strip()
    error_ts = updated("ollama_last_error") if error_text else None
    worker_ts = _as_ts(value("worker_last_run"), updated("worker_last_run"))
    beat = views.heartbeat(p.data_dir)
    disk = shutil.disk_usage(_dir_for_disk(p.data_dir))
    db_path: Path = p.request.app.state.db_path
    known = {"worker_last_run", "ollama_last_ok", "ollama_last_error", "queue_pending",
             "queue_failed", "judge_last_latency_ms", "events_bytes",
             # Shown elsewhere: the live banner, the Model trial page.
             "live", "shadow_last_error"}
    return p.render(
        "system.html", now=now, heartbeat=beat,
        camera_stale=beat is not None and now - beat["ts"] > CAMERA_STALE_S,
        worker_ts=worker_ts,
        worker_stale=worker_ts is not None and now - worker_ts > WORKER_STALE_S,
        ollama_ok_ts=ok_ts, ollama_error=error_text, ollama_error_ts=error_ts,
        ollama_failing=bool(error_text) and (ok_ts is None or (error_ts or 0) > ok_ts),
        queue=stats.queue(conn), queue_reported=_as_int(value("queue_pending")),
        last_latency_ms=_as_int(value("judge_last_latency_ms")),
        latency=stats.latency(conn), events_bytes=_as_int(value("events_bytes")),
        disk=disk, disk_used_pct=round(100 * disk.used / disk.total, 1) if disk.total else 0,
        db_bytes=db_path.stat().st_size if db_path.exists() else None,
        counts=stats.counts(conn), judge=judge_settings(conn),
        ollama_url=p.request.app.state.ollama_url,
        other_status={k: v for k, v in raw.items() if k not in known},
        today=stats.local_date(now))


@router.get("/system/ollama")
def system_ollama(p: Page = Depends(page)):
    """Asks the PC's Ollama, right now, whether it is there. Loaded by the
    System page after it has rendered, so a PC that is off cannot stall it."""
    url = p.request.app.state.ollama_url
    wanted = judge_settings(p.conn)["model"]
    started = time.monotonic()
    try:
        reply = httpx.get(f"{url}/api/tags", timeout=3.0)
        reply.raise_for_status()
        models = sorted(m.get("name", "") for m in reply.json().get("models", []))
        result = {"ok": True, "models": models, "has_model": wanted in models,
                  "ms": int((time.monotonic() - started) * 1000)}
    except Exception as e:  # any network or parsing trouble means "not reachable"
        result = {"ok": False, "error": f"{type(e).__name__}: {e}"[:200]}
    return p.render("_ollama.html", o=result, wanted=wanted, ollama_url=url)


# --- settings ----------------------------------------------------------------

def _prompts() -> list[dict] | None:
    """The prompts polo.judge offers, as [{"id", "summary"}], or None when
    that module is not available; the form then takes free text."""
    judge = _judge_module()
    try:
        return [{"id": str(key), "summary": str(getattr(value, "summary", "") or "")}
                for key, value in judge.PROMPTS.items()] or None
    except Exception:
        return None


def _settings_form(p: Page, status_code: int = 200, **context):
    conn = p.conn
    judge = judge_settings(conn)
    only = p.household.cats[0] if len(p.household.cats) == 1 else None
    values = {
        # With one cat its name is a setting, as it always was. Several cats
        # are looked after on their own page.
        "cat_name": only["name"] if only else "",
        "judge_model": judge["model"], "judge_thinking": judge["thinking"],
        # "" keeps following the judge's default, whatever that becomes.
        "judge_prompt": (db.get_setting(conn, "judge_prompt") or "").strip(),
        "alert_low_pct": number(_setting_float(conn, "alert_low_pct", stats.DEFAULT_LOW_PCT)),
        "alert_gap_hours": number(_setting_float(conn, "alert_gap_hours",
                                                 stats.DEFAULT_GAP_ALERT_H)),
        "session_gap_s": number(labeling.session_gap(conn)),
    }
    values.update(context.pop("values", {}))
    return p.render("settings.html", status_code, v=values, prompts=_prompts(), only_cat=only,
                    default_prompt=getattr(_judge_module(), "DEFAULT_PROMPT", ""),
                    models=JUDGE_MODELS, saved=p.request.query_params.get("ok") == "1", **context)


@router.get("/settings")
def settings_page(p: Page = Depends(admin_page)):
    return _settings_form(p)


@router.post("/settings")
def settings_save(p: Page = Depends(admin_page), cat_name: str = Form(""),
                  judge_model: str = Form(""), judge_prompt: str = Form(""),
                  judge_thinking: str = Form(""), alert_low_pct: str = Form(""),
                  alert_gap_hours: str = Form(""), session_gap_s: str = Form("")):
    submitted = {"cat_name": cat_name, "judge_model": judge_model, "judge_prompt": judge_prompt,
                 "judge_thinking": bool(judge_thinking), "alert_low_pct": alert_low_pct,
                 "alert_gap_hours": alert_gap_hours, "session_gap_s": session_gap_s}
    errors = []
    active = p.household.cats
    only = active[0] if len(active) == 1 else None
    if only:
        try:
            cat_name = cats.clean_name(cat_name)
        except cats.CatError as e:
            errors.append(str(e))
    judge_model = judge_model.strip()
    if not judge_model or len(judge_model) > 80:
        errors.append("Choose the model that judges new events.")
    judge_prompt = judge_prompt.strip()
    prompts = _prompts()
    if len(judge_prompt) > 80 or (prompts and judge_prompt
                                  and judge_prompt not in [p["id"] for p in prompts]):
        errors.append("Choose one of the listed prompts.")

    def numeric(text: str, low: float, high: float, what: str) -> float | None:
        try:
            value = float(text)
            if low <= value <= high:
                return value
        except ValueError:
            pass
        errors.append(f"{what} should be a number from {number(low)} to {number(high)}.")
        return None

    low_pct = numeric(alert_low_pct, 5, 95, "The low-drinking threshold")
    gap_hours = numeric(alert_gap_hours, 0, 72, "The no-drink alert")
    gap_s = numeric(session_gap_s, 5, 600, "The session gap")
    if errors:
        return _settings_form(p, 400, errors=errors, values=submitted)

    conn = p.conn
    old_gap = labeling.session_gap(conn)
    if only:
        # The name lives in the cats table; the old cat_name setting is no
        # longer read or written.
        try:
            cats.update(conn, only["id"], name=cat_name)
        except cats.CatError as e:
            return _settings_form(p, 400, errors=[str(e)], values=submitted)
    wanted = {"judge_model": judge_model, "judge_prompt": judge_prompt,
              "judge_thinking": "1" if judge_thinking else "0",
              "alert_low_pct": number(low_pct), "alert_gap_hours": number(gap_hours),
              "session_gap_s": number(gap_s)}
    for key, new in wanted.items():
        if db.get_setting(conn, key) != new:      # write only what changed
            db.set_setting(conn, key, new)
    if gap_s != old_gap:
        labeling.rebuild(conn)
    return RedirectResponse("/settings?ok=1", 303)


# --- frames ------------------------------------------------------------------

@router.get("/media/{path:path}")
def media(path: str, p: Page = Depends(page)):
    """Serves a frame from DATA_DIR. Only images, only from the events and
    heartbeat folders, and only if the resolved file really is inside
    DATA_DIR (so neither ".." nor a symlink can reach anything else)."""
    root = p.data_dir.resolve()
    parts = PurePosixPath(path).parts
    if (len(parts) < 2 or parts[0] not in MEDIA_FOLDERS or ".." in parts
            or PurePosixPath(path).suffix.lower() not in IMAGE_SUFFIXES):
        raise HTTPException(404, "No such image.")
    try:
        target = (root / path).resolve()
        inside = target.is_relative_to((root / parts[0]).resolve()) and target.is_file()
    except (OSError, ValueError):
        inside = False
    if not inside or target.suffix.lower() not in IMAGE_SUFFIXES:
        raise HTTPException(404, "No such image.")
    # Frames never change once written, so the browser may keep them.
    return FileResponse(target, headers={"Cache-Control": "private, max-age=604800, immutable"})
