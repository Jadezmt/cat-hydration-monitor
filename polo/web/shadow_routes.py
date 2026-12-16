"""Comparing a candidate model configuration with production: /shadow. Owned
by the shadow feature.

Anyone signed in can read the comparison. Choosing the candidate, starting
and stopping the trial, asking for a backfill and promoting are admin only.
Promotion takes two steps: GET /shadow/promote shows what would change and
the numbers behind it, and the POST is accepted only with the confirmation
box ticked and for exactly the candidate that page showed.
"""

from __future__ import annotations

import math
import time
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, Form
from fastapi.responses import RedirectResponse

from .. import judge, shadow, stats
from ..core import LABELS
from . import deps, routes
from .deps import Page, admin_page, page

router = APIRouter(dependencies=[Depends(deps.require_user)])

BACKFILL_DAYS = (1, 3, 7, 14, 30)
MAX_BACKFILL_DAYS = 30
NOTICES = {
    "candidate": "Candidate saved. Start the trial when you are ready.",
    "started": "The trial is running. The candidate judges one event at a time, "
               "after production has finished its own.",
    "stopped": "The trial is stopped. Its results are kept.",
    "backfill": "Older events were added to the trial.",
    "promoted": "Done. The candidate now judges new events.",
}


def _context(p: Page, blind_only: bool = False) -> dict:
    conn, now = p.conn, time.time()
    cfg = shadow.config(conn)
    production = routes.judge_settings(conn)
    candidate = cfg.candidate
    same = candidate is not None and (candidate.model, candidate.prompt_id, candidate.thinking) \
        == (production["model"], production["prompt"], production["thinking"])
    started = math.isfinite(cfg.since_ts)
    error = conn.execute("SELECT value, updated_ts FROM status WHERE key = ?",
                         (shadow.STATUS_ERROR,)).fetchone()
    return {
        "cfg": cfg, "candidate": candidate, "production": production, "same": same,
        "cmp": shadow.compare(conn, candidate, blind_only) if candidate else None,
        "progress": shadow.progress(conn, candidate, cfg.since_ts)
        if candidate and started else None,
        "since_ts": cfg.since_ts if started else None,
        "server_error": error if error and error["value"] else None,
        "promotions": shadow.promotions(conn)[:3],
        "prompts": [{"id": s.id, "summary": s.summary} for s in judge.PROMPTS.values()],
        "models": getattr(routes, "JUDGE_MODELS", []), "labels": LABELS, "day_options": BACKFILL_DAYS,
        "blind": blind_only, "now": now, "today": stats.local_date(now),
        "notice": NOTICES.get(p.request.query_params.get("ok", "")),
    }


def _done(what: str) -> RedirectResponse:
    return RedirectResponse("/shadow?" + urlencode({"ok": what}), 303)


def _days(text: str, least: int) -> int | None:
    try:
        days = int(text)
    except ValueError:
        return None
    return days if least <= days <= MAX_BACKFILL_DAYS else None


@router.get("/shadow")
def shadow_page(p: Page = Depends(page), labels: str = ""):
    return p.render("shadow.html", **_context(p, labels == "blind"))


@router.get("/shadow/results")
def shadow_results(p: Page = Depends(page), labels: str = ""):
    """The comparison alone; the page fetches it again when the stream says
    the trial has a new result."""
    return p.render("shadow_results.html", **_context(p, labels == "blind"))


@router.post("/shadow/candidate")
def shadow_candidate(p: Page = Depends(admin_page), model: str = Form(""),
                     prompt: str = Form(""), thinking: str = Form("")):
    model, prompt = model.strip(), prompt.strip()
    errors = []
    if not model or len(model) > 80:
        errors.append("Give the name of a model installed in Ollama on the PC.")
    if prompt not in judge.PROMPTS:
        errors.append("Choose one of the listed prompts.")
    candidate = shadow.Candidate(model, prompt, bool(thinking))
    production = routes.judge_settings(p.conn)
    if not errors and (model, prompt, bool(thinking)) == (
            production["model"], production["prompt"], production["thinking"]):
        errors.append("That is exactly what is in use now, so there would be nothing to compare.")
    if errors:
        context = _context(p)
        context.update(errors=errors, form={"model": model, "prompt": prompt,
                                            "thinking": bool(thinking)})
        return p.render("shadow.html", 400, **context)
    shadow.set_candidate(p.conn, candidate)
    return _done("candidate")


@router.post("/shadow/start")
def shadow_start(p: Page = Depends(admin_page), days: str = Form("0")):
    context = _context(p)
    back = _days(days, 0)
    errors = []
    if context["candidate"] is None:
        errors.append("Choose a candidate first.")
    elif context["same"]:
        errors.append("The candidate is what is in use now. Choose a different one to compare.")
    if back is None:
        errors.append(f"Older events can be included for 0 to {MAX_BACKFILL_DAYS} days back.")
    if errors:
        return p.render("shadow.html", 400, **{**context, "errors": errors})
    shadow.start(p.conn, back)
    return _done("started")


@router.post("/shadow/stop")
def shadow_stop(p: Page = Depends(admin_page)):
    shadow.stop(p.conn)
    return _done("stopped")


@router.post("/shadow/backfill")
def shadow_backfill(p: Page = Depends(admin_page), days: str = Form("")):
    context = _context(p)
    back = _days(days, 1)
    errors = []
    if context["candidate"] is None or context["since_ts"] is None:
        errors.append("Start the trial first.")
    if back is None:
        errors.append(f"Choose 1 to {MAX_BACKFILL_DAYS} days.")
    if errors:
        return p.render("shadow.html", 400, **{**context, "errors": errors})
    shadow.backfill(p.conn, back)
    return _done("backfill")


def _promote_blockers(context: dict) -> list[str]:
    if context["candidate"] is None:
        return ["There is no candidate to switch to."]
    if context["same"]:
        return ["The candidate is already what is in use."]
    if not context["cmp"]["n"]:
        return ["The candidate has not judged any event that production has judged too. "
                "Run the trial first: switching now would be a guess."]
    return []


@router.get("/shadow/promote")
def shadow_promote_page(p: Page = Depends(admin_page)):
    context = _context(p)
    blockers = _promote_blockers(context)
    return p.render("shadow_promote.html", 409 if blockers else 200,
                    **{**context, "blockers": blockers})


@router.post("/shadow/promote")
def shadow_promote(p: Page = Depends(admin_page), confirm: str = Form(""),
                   model: str = Form(""), prompt: str = Form(""), thinking: str = Form("")):
    context = _context(p)
    blockers = _promote_blockers(context)
    if blockers:
        return p.render("shadow_promote.html", 409, **{**context, "blockers": blockers})
    candidate: shadow.Candidate = context["candidate"]
    errors = []
    if (model, prompt, thinking == "1") != (candidate.model, candidate.prompt_id,
                                           candidate.thinking):
        errors.append("The candidate was changed after this page was opened. "
                      "Look at the numbers below again: they are the new candidate's.")
    elif confirm != "yes":
        errors.append("Tick the box to confirm the switch.")
    if errors:
        return p.render("shadow_promote.html", 400,
                        **{**context, "blockers": [], "errors": errors})
    shadow.promote(p.conn, candidate, context["production"], p.user.username,
                   {"n": context["cmp"]["n"], "agree_pct": context["cmp"]["agree_pct"]})
    return _done("promoted")
