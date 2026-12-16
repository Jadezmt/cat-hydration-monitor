"""Alerts and how they are delivered: /alerts. Owned by the alerts feature.

Everyone signed in can read the alerts; only an admin can open or change the
delivery settings. The mail password goes into the `settings` table and never
comes back out to a page: the form shows that one is saved, and an empty
field keeps it.
"""

from __future__ import annotations

import re
import time
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, Form
from fastapi.responses import RedirectResponse

from .. import alerts, db, notify, stats
from . import deps
from .deps import Page, admin_page, page
from .formatting import number

router = APIRouter(dependencies=[Depends(deps.require_user)])

PER_PAGE = 40


def _delivery_summary(cfg: notify.Config) -> dict:
    return {
        "email": cfg.ready,
        "quiet": [notify.clock_text(m) for m in cfg.quiet] if cfg.quiet else None,
        "urgent_through": cfg.urgent_through,
    }


def _rules(conn, cfg: notify.Config) -> list[dict]:
    """The rules in plain words, with the thresholds as they are set now."""
    t = alerts.thresholds(conn)
    hold = int(alerts.LOW_HOLD_S // 60)
    out = [{
        "name": "Drinking much less than usual",
        "text": f"Today's drinks and drinking time are both below {number(t['low_pct'])}% of "
                "what is usual by the same time of day, over the last 7 days, and have been "
                f"for {hold} minutes. At most once a day for each cat.",
    }]
    if t["gap_hours"] > 0:
        out.append({
            "name": "A long time without a drink",
            "text": f"No drink for more than {number(t['gap_hours'])} hours while the camera "
                    "was watching. Sent once, and again at twice and at three times that long. "
                    "A gap that is only the night does not count.",
        })
    else:
        out.append({"name": "A long time without a drink", "text": "Switched off.", "off": True})
    out.append({
        "name": "A camera has gone quiet",
        "text": f"A camera has not checked in for {number(t['camera_quiet_min'])} minutes. "
                "Once for each outage." if t["camera_quiet_min"] > 0 else "Switched off.",
        "off": t["camera_quiet_min"] <= 0,
    })
    out.append({
        "name": "Events are not being judged",
        "text": f"The model on the PC has been unusable for {number(t['judge_stopped_min'])} "
                "minutes while events wait. Once for each outage."
                if t["judge_stopped_min"] > 0 else "Switched off.",
        "off": t["judge_stopped_min"] <= 0,
    })
    out.append({
        "name": "The weekly report",
        "text": "A short summary of the week with a link to the full report, on Monday morning."
                if t["weekly_report"] else "Switched off.",
        "off": not t["weekly_report"],
    })
    return out


@router.get("/alerts")
def alerts_page(p: Page = Depends(page), before: float | None = None):
    """The alerts, newest first. Showing an alert marks it seen, which is the
    one write this page makes, and only when something was unseen."""
    conn, now = p.conn, time.time()
    rows, cursor = alerts.listing(conn, now, PER_PAGE, before)
    unseen = [a["id"] for a in rows if a["seen_ts"] is None]
    alerts.mark_seen(conn, unseen, now)
    today = stats.local_date(now)
    days: list[dict] = []
    for a in rows:
        d = stats.local_date(a["created_ts"])
        if not days or days[-1]["date"] != d:
            days.append({"date": d, "alerts": []})
        days[-1]["alerts"].append(a)
    cfg = notify.load(conn)
    return p.render("alerts.html", days=days, cursor=cursor, paged=before is not None,
                    n_new=len(unseen), delivery=_delivery_summary(cfg), rules=_rules(conn, cfg),
                    now=now, today=today)


@router.get("/alerts/unseen")
def alerts_unseen(p: Page = Depends(page)):
    """The count beside the bell in the header; every page asks for it once."""
    return p.render("alerts_badge.html", n=alerts.unseen_count(p.conn))


# --- delivery settings (admin) -------------------------------------------------

def _form_values(p: Page, cfg: notify.Config) -> dict:
    t = alerts.thresholds(p.conn)
    quiet = cfg.quiet or notify.parse_quiet(notify.DEFAULT_QUIET_HOURS)
    return {
        "email_host": cfg.email_host, "email_port": str(cfg.email_port),
        "email_user": cfg.email_user, "email_from": cfg.email_from, "email_to": cfg.email_to,
        "quiet_on": cfg.quiet is not None,
        "quiet_start": notify.clock_text(quiet[0]), "quiet_end": notify.clock_text(quiet[1]),
        "quiet_urgent": cfg.urgent_through,
        # Until an address is saved, offer the one this admin is using right now.
        "site_url": cfg.site_url or str(p.request.base_url).rstrip("/"),
        "camera_quiet_min": number(t["camera_quiet_min"]),
        "judge_stopped_min": number(t["judge_stopped_min"]),
        "weekly_report": t["weekly_report"],
    }


def _settings_form(p: Page, status_code: int = 200, values: dict | None = None, **context):
    cfg = notify.load(p.conn)
    v = _form_values(p, cfg)
    v.update(values or {})
    t = alerts.thresholds(p.conn)
    return p.render(
        "alerts_settings.html", status_code, v=v,
        password_set=bool(cfg.email_password), email_on=cfg.ready,
        saved=p.request.query_params.get("ok") == "1",
        low_pct=number(t["low_pct"]), gap_hours=number(t["gap_hours"]),
        urgent_hours=number(t["gap_hours"] * alerts.URGENT_GAP_LEVEL), **context)


@router.get("/alerts/settings")
def alerts_settings(p: Page = Depends(admin_page)):
    return _settings_form(p)


def _clean(text: str, limit: int = 200) -> str:
    return " ".join(text.split())[:limit]


@router.post("/alerts/settings")
def alerts_settings_save(
        p: Page = Depends(admin_page),
        email_host: str = Form(""), email_port: str = Form("587"), email_user: str = Form(""),
        email_password: str = Form(""), email_password_remove: str = Form(""),
        email_from: str = Form(""), email_to: str = Form(""),
        quiet_on: str = Form(""), quiet_start: str = Form(""), quiet_end: str = Form(""),
        quiet_urgent: str = Form(""), site_url: str = Form(""),
        camera_quiet_min: str = Form(""), judge_stopped_min: str = Form(""),
        weekly_report: str = Form("")):
    conn = p.conn
    old = notify.load(conn)
    errors: list[str] = []
    # What goes back into the form if something is wrong. Never the password:
    # it has to be typed again.
    shown = {
        "email_host": email_host, "email_port": email_port,
        "email_user": email_user, "email_from": email_from, "email_to": email_to,
        "quiet_on": bool(quiet_on), "quiet_start": quiet_start, "quiet_end": quiet_end,
        "quiet_urgent": bool(quiet_urgent), "site_url": site_url,
        "camera_quiet_min": camera_quiet_min, "judge_stopped_min": judge_stopped_min,
        "weekly_report": bool(weekly_report),
    }

    host = _clean(email_host, 120)
    if host and not re.fullmatch(r"[A-Za-z0-9.-]+", host):
        errors.append("The mail server is a name like smtp.example.com, without http:// or a port.")
    try:
        port = int(email_port or 587)
    except ValueError:
        port = 0
    if not 1 <= port <= 65535:
        errors.append("The mail server's port is a number, usually 587.")
    user = email_user.strip()[:200]
    password = email_password if email_password else old.email_password
    if email_password_remove:
        password = ""
    if len(password) > 300:
        errors.append("That password is too long.")
    sender, to = _clean(email_from), _clean(email_to, 400)
    for what, value in (("sender", sender), ("recipient", to)):
        if value and not all(re.fullmatch(r"[^@\s,<>]+@[^@\s,<>]+\.[^@\s,<>]+", a.strip())
                             for a in value.split(",")):
            errors.append(f"The {what} should be an email address"
                          + (" (several: separate them with commas)." if what == "recipient"
                             else "."))
    if host and not to:
        errors.append("Say which address the mails should go to.")
    if host and not sender and "@" not in user:
        errors.append("Say which address the mails come from.")

    quiet = ""
    if quiet_on:
        a, b = notify.parse_clock(quiet_start), notify.parse_clock(quiet_end)
        if a is None or b is None or a == b:
            errors.append("Quiet hours need a start and an end time that differ.")
        else:
            quiet = f"{notify.clock_text(a)}-{notify.clock_text(b)}"

    site = site_url.strip().rstrip("/")[:200]
    if site:
        parts = urlsplit(site)
        if parts.scheme not in ("http", "https") or not parts.netloc or " " in site:
            errors.append("The site's address should look like http://192.168.6.132:8000.")

    def minutes(text: str, what: str) -> float | None:
        try:
            value = float(text)
            if 0 <= value <= 1440:
                return value
        except ValueError:
            pass
        errors.append(f"{what} should be a number of minutes from 0 to 1440.")
        return None

    camera_min = minutes(camera_quiet_min, "The camera warning")
    judge_min = minutes(judge_stopped_min, "The model warning")
    if errors:
        return _settings_form(p, 400, values=shown, errors=errors)

    wanted = {
        "notify_email_host": host, "notify_email_port": str(port),
        "notify_email_user": user, "notify_email_password": password,
        "notify_email_from": sender, "notify_email_to": to,
        "notify_quiet_hours": quiet, "notify_quiet_urgent": "1" if quiet_urgent else "0",
        "notify_site_url": site,
    }
    notify.save(conn, wanted)
    for key, new in (("alert_camera_quiet_min", number(camera_min)),
                     ("alert_judge_stopped_min", number(judge_min)),
                     ("alert_weekly_report", "1" if weekly_report else "0")):
        if db.get_setting(conn, key) != new:      # write only what changed
            db.set_setting(conn, key, new)
    # Email that has just been switched on does not get the old alerts.
    if notify.load(conn).ready and not old.ready:
        notify.save(conn, {"notify_since_ts": f"{time.time():.0f}"})
    return RedirectResponse("/alerts/settings?ok=1", 303)


@router.post("/alerts/settings/test")
def alerts_settings_test(p: Page = Depends(admin_page)):
    """Mails a test message with the saved settings, now, and says how it went."""
    sent, error = alerts.send_test(p.conn, time.time())
    cfg = notify.load(p.conn)
    return _settings_form(p, test={"ready": cfg.ready, "sent": sent, "error": error,
                                   "to": cfg.email_to})
