"""How times, durations and labels are worded on the pages (Jinja filters)."""

from __future__ import annotations

import time
from datetime import date, datetime, timedelta
from urllib.parse import quote

LABEL_NAMES = {
    "drinking": "Drinking",
    "sniffing": "At the bowl, not drinking",
    "other": "Something else",
    "no_cat": "Nothing there",
}
LABEL_SHORT = {"drinking": "Drinking", "sniffing": "Sniffing", "other": "Other",
               "no_cat": "No cat"}
LABEL_HINTS = {
    "drinking": "The cat drinks from the bowl.",
    "sniffing": "The cat is at the bowl but does not drink.",
    "other": "A person, or the cat just passing by.",
    "no_cat": "An empty scene: a light change or nothing at all.",
}


def media_url(rel_path: str | None) -> str | None:
    """The address of an image under DATA_DIR (a frame, a cat's photo)."""
    return "/media/" + quote(rel_path) if rel_path else None


def duration(seconds: float | None, compact: bool = False) -> str:
    """42 s / 1 min 20 s / 2 h 5 min. Compact: 42s / 1m 20s / 2h 5m."""
    if seconds is None:
        return "-"
    s = int(round(max(seconds, 0)))
    units = ("h", "m", "s") if compact else (" h", " min", " s")
    sep = "" if compact else " "
    if s < 60:
        return f"{s}{units[2]}"
    if s < 3600:
        m, r = divmod(s, 60)
        return f"{m}{units[1]}" + (f"{sep or ' '}{r}{units[2]}" if r else "")
    h, r = divmod(s, 3600)
    m = r // 60
    return f"{h}{units[0]}" + (f"{sep or ' '}{m}{units[1]}" if m else "")


def ago(seconds: float | None) -> str:
    """How long ago, coarse enough to stay true for a minute."""
    if seconds is None:
        return "never"
    s = max(seconds, 0)
    if s < 60:
        return "just now"
    if s < 3600:
        return f"{int(s // 60)} min ago"
    if s < 48 * 3600:
        h, m = int(s // 3600), int(s % 3600 // 60)
        return f"{h} h {m} min ago" if h < 6 and m else f"{h} h ago"
    return f"{int(s // 86400)} days ago"


def age(ts: float | None, now: float | None = None) -> str:
    if ts is None:
        return "never"
    return ago((time.time() if now is None else now) - ts)


def clock(ts: float | None, seconds: bool = False) -> str:
    if ts is None:
        return "-"
    return datetime.fromtimestamp(ts).strftime("%H:%M:%S" if seconds else "%H:%M")


def day_name(d: date | float, today: date | None = None, long: bool = False) -> str:
    """Today / Yesterday / Sat 5 Dec (or Saturday 5 December)."""
    if not isinstance(d, date):
        d = datetime.fromtimestamp(d).date()
    today = today or date.today()
    if d == today:
        return "Today"
    if d == today - timedelta(days=1):
        return "Yesterday"
    text = f"{d:%A} {d.day} {d:%B}" if long else f"{d:%a} {d.day} {d:%b}"
    return text if d.year == today.year else f"{text} {d.year}"


def date_short(d: date | float) -> str:
    if not isinstance(d, date):
        d = datetime.fromtimestamp(d).date()
    return f"{d.day} {d:%b}"


def moment(ts: float | None, today: date | None = None) -> str:
    """19:42 for today, otherwise 'Sat 5 Dec, 19:42'."""
    if ts is None:
        return "-"
    t = datetime.fromtimestamp(ts)
    name = day_name(t.date(), today)
    return f"{t:%H:%M}" if name == "Today" else f"{name}, {t:%H:%M}"


def number(value: float | None, digits: int = 1) -> str:
    """9 for 9.0, 9.4 for 9.42."""
    if value is None:
        return "-"
    text = f"{value:.{digits}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def percent(value: float | None) -> str:
    return "-" if value is None else f"{value:.0f}%"


def filesize(n: float | None) -> str:
    if n is None:
        return "-"
    for unit in ("bytes", "KB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if unit in ("bytes", "KB") else f"{n:.1f} {unit}"
        n /= 1000
    return ""


def plural(n: float, one: str, many: str | None = None) -> str:
    return f"{number(n)} {one if n == 1 else (many or one + 's')}"


def install(env) -> None:
    env.filters.update(duration=duration, ago=ago, age=age, clock=clock, day_name=day_name,
                       date_short=date_short, moment=moment, number=number, percent=percent,
                       filesize=filesize, label_name=lambda v: LABEL_NAMES.get(v, v or "-"),
                       label_short=lambda v: LABEL_SHORT.get(v, v or "-"))
    env.globals.update(plural=plural, LABEL_SHORT=LABEL_SHORT, LABEL_NAMES=LABEL_NAMES,
                       LABEL_HINTS=LABEL_HINTS)
