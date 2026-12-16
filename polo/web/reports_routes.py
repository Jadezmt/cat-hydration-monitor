"""The weekly report: /reports. Owned by the reports feature.

/reports lists the weeks that have data; /reports/2026-W50 is one week, laid
out so that it can be printed on a page or two and handed to a vet. The
charts are plain HTML and CSS (no script, no canvas), so they print exactly
as they look and still read with scripts off.
"""

from __future__ import annotations

import time
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException

from .. import reports, stats
from . import deps
from .deps import Page, page
from .formatting import duration, number, plural

router = APIRouter(dependencies=[Depends(deps.require_user)])


def _bars(values: list[float | None], names: list[str], texts: list[str], titles: list[str],
          states: list[str] | None = None, ref: float | None = None, ref_text: str = "",
          label_all: bool = True) -> dict:
    """A column chart as numbers the template turns into boxes: one column
    per value, heights as a share of the tallest (or of `ref`, a reference
    line, if that is higher). A value of None draws no bar."""
    top = max([v or 0 for v in values] + [ref or 0]) or 1
    peak = max((v or 0 for v in values), default=0)
    cols = []
    for i, v in enumerate(values):
        cols.append({
            "name": names[i], "title": titles[i], "state": states[i] if states else "full",
            "share": None if v is None else round(v / top, 4),
            "text": texts[i] if v is not None and (label_all or (v == peak and v > 0)) else "",
        })
    return {"cols": cols, "ref": round(ref / top, 4) if ref else None, "ref_text": ref_text}


def _cat_charts(cat: dict) -> dict:
    days = cat["days"]
    names = [d["date"].strftime("%a") for d in days]
    states = [d["status"] for d in days]
    shown = [d["status"] in ("full", "partial") for d in days]

    def day_title(d: dict, what: str) -> str:
        if d["status"] == "future":
            return f"{d['date']:%A}: still to come"
        if d["status"] == "none":
            return f"{d['date']:%A}: {d['why']}"
        return f"{d['date']:%A}: {what}" + (f" ({d['why']})" if d["why"] else "")

    prev = cat["prev"]
    return {
        "count": _bars(
            [d["count"] if ok else None for d, ok in zip(days, shown)], names,
            [str(d["count"]) for d in days],
            [day_title(d, plural(d["count"], "drink")) for d in days], states,
            ref=prev and prev["per_day_count"],
            ref_text=f"Week before: {number(prev['per_day_count'])} a day on average"
            if prev else ""),
        "minutes": _bars(
            [d["drinking_s"] / 60 if ok else None for d, ok in zip(days, shown)], names,
            [number(d["drinking_s"] / 60) for d in days],
            [day_title(d, duration(d["drinking_s"]) + " of drinking") for d in days], states,
            ref=prev and prev["per_day_s"] / 60,
            ref_text=f"Week before: {number(prev['per_day_s'] / 60)} min a day on average"
            if prev else ""),
        "hours": _bars(
            list(cat["hours"]), [f"{h:02d}" if h % 6 == 0 else "" for h in range(24)],
            [str(n) for n in cat["hours"]],
            [f"{h:02d}:00 to {(h + 1) % 24:02d}:00: {plural(n, 'drink')}"
             for h, n in enumerate(cat["hours"])], label_all=False),
    }


def _stamp(ts: float) -> str:
    """A time that still reads right on paper next week: Wed 9 Dec, 09:46."""
    t = datetime.fromtimestamp(ts)
    return f"{t:%a} {t.day} {t:%b}, {t:%H:%M}"


@router.get("/reports")
def reports_list(p: Page = Depends(page)):
    now = time.time()
    return p.render("reports.html", weeks=reports.weeks(p.conn, now),
                    today=stats.local_date(now))


@router.get("/reports/{week}")
def report_page(week: str, p: Page = Depends(page)):
    monday = reports.parse_week(week)
    if monday is None:
        raise HTTPException(404, "There is no such week. A week is written like 2026-W50.")
    now = time.time()
    if not reports.has_data(p.conn, monday):
        raise HTTPException(404, "Nothing was recorded in that week.")
    report = reports.build(p.conn, p.data_dir, monday, now)
    for cat in report["cats"]:
        cat["charts"] = _cat_charts(cat)
        if cat["longest_gap"]:
            cat["longest_gap"]["from_text"] = _stamp(cat["longest_gap"]["from_ts"])
            cat["longest_gap"]["to_text"] = _stamp(cat["longest_gap"]["to_ts"])
        for a in cat["alerts"]:
            a["when_text"] = _stamp(a["created_ts"])
    for a in report["system_alerts"]:
        a["when_text"] = _stamp(a["created_ts"])
    made = datetime.fromtimestamp(now)
    report["made_text"] = f"{made.day} {made:%B %Y}, {made:%H:%M}"
    return p.render("report.html", r=report, today=stats.local_date(now), now=now,
                    period=reports.period_text(report["first"], report["last"]))
