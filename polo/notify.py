"""Sending a message out of the house, by email.

Owned by the alerts feature. polo.alerts decides what is sent and when; this
module only knows how: the delivery settings, the SMTP conversation, and the
quiet hours.

Email is optional and configured on the site (Alerts, Delivery settings).
Its settings live in the `settings` table:

    notify_email_host, notify_email_port           the SMTP server (587 = STARTTLS, 465 = TLS)
    notify_email_user, notify_email_password       its login; no user = no login
    notify_email_from, notify_email_to             sender; recipients, comma-separated
    notify_quiet_hours                             "22:00-07:00" (the default); "" = none
    notify_quiet_urgent                            "1" (default): urgent alerts ignore quiet hours
    notify_site_url                                the site's address, for the link in a message
    notify_since_ts                                alerts raised before this stay on the site

The password is a secret. Nothing here puts it in an error text, a log line
or a return value: errors are worded by this module rather than copied from
an exception, and `scrub` is applied on top. The connection is always
encrypted before the password is sent; a server that offers no STARTTLS gets
nothing.

Every step of the SMTP conversation has a short timeout, so a dead network
costs the worker a few seconds and not its loop.
"""

from __future__ import annotations

import re
import smtplib
import socket
import sqlite3
import ssl
from dataclasses import dataclass
from datetime import datetime, timedelta
from email.message import EmailMessage
from email.utils import formatdate, getaddresses, make_msgid

from . import db

SMTP_TIMEOUT_S = 8.0
DEFAULT_QUIET_HOURS = "22:00-07:00"
MAX_ERROR = 200
# What alerts.channels holds for an alert that went out.
CHANNEL = "email"

KEYS = ("notify_email_host", "notify_email_port", "notify_email_user", "notify_email_password",
        "notify_email_from", "notify_email_to", "notify_quiet_hours", "notify_quiet_urgent",
        "notify_site_url", "notify_since_ts")


class NotifyError(Exception):
    """A message could not be sent. The text is safe to store and to show."""


# --- settings ----------------------------------------------------------------

def parse_clock(text: str) -> int | None:
    """"07:30" as minutes after midnight; None if it is not a time."""
    m = re.fullmatch(r"\s*(\d{1,2}):(\d{2})\s*", text or "")
    if not m or int(m.group(1)) > 23 or int(m.group(2)) > 59:
        return None
    return int(m.group(1)) * 60 + int(m.group(2))


def parse_quiet(text: str | None) -> tuple[int, int] | None:
    """"22:00-07:00" as (start, end) in minutes after midnight. None (no quiet
    hours) for an empty or unreadable value, or when both times are equal."""
    start, _, end = (text or "").partition("-")
    a, b = parse_clock(start), parse_clock(end)
    if a is None or b is None or a == b:
        return None
    return a, b


def clock_text(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


@dataclass(frozen=True)
class Config:
    email_host: str = ""
    email_port: int = 587
    email_user: str = ""
    email_password: str = ""
    email_from: str = ""
    email_to: str = ""
    quiet: tuple[int, int] | None = parse_quiet(DEFAULT_QUIET_HOURS)
    urgent_through: bool = True
    site_url: str = ""
    since_ts: float = 0.0

    @property
    def sender(self) -> str:
        return self.email_from or (self.email_user if "@" in self.email_user else "")

    @property
    def ready(self) -> bool:
        """Is email set up completely enough to try?"""
        return bool(self.email_host and self.email_to and self.sender)

    def __repr__(self) -> str:  # a Config in a traceback or a log must not show the password
        return f"Config(ready={self.ready})"


def load(conn: sqlite3.Connection) -> Config:
    marks = ",".join("?" * len(KEYS))
    raw = {r["key"]: r["value"] for r in conn.execute(
        f"SELECT key, value FROM settings WHERE key IN ({marks})", KEYS)}

    def text(key: str) -> str:
        return (raw.get(key) or "").strip()

    try:
        port = int(text("notify_email_port") or 587)
    except ValueError:
        port = 587
    try:
        since = float(text("notify_since_ts") or 0)
    except ValueError:
        since = 0.0
    return Config(
        email_host=text("notify_email_host"), email_port=port,
        email_user=text("notify_email_user"),
        email_password=raw.get("notify_email_password") or "",   # a password may end in a space
        email_from=text("notify_email_from"), email_to=text("notify_email_to"),
        quiet=parse_quiet(raw.get("notify_quiet_hours", DEFAULT_QUIET_HOURS)),
        urgent_through=text("notify_quiet_urgent") != "0",
        site_url=text("notify_site_url").rstrip("/"), since_ts=since)


def save(conn: sqlite3.Connection, values: dict[str, str]) -> list[str]:
    """Writes the settings in `values` that differ from what is stored.
    Returns the keys that changed."""
    changed = []
    for key, new in values.items():
        if key not in KEYS:
            raise KeyError(key)
        if db.get_setting(conn, key) != new:
            db.set_setting(conn, key, new)
            changed.append(key)
    return changed


def scrub(text: str, cfg: Config) -> str:
    """`text` without the password, on one line, cut to a storable length."""
    if cfg.email_password:
        text = text.replace(cfg.email_password, "•••")
    return " ".join(text.split())[:MAX_ERROR]


# --- quiet hours -------------------------------------------------------------

def _minute_of_day(ts: float) -> int:
    t = datetime.fromtimestamp(ts)
    return t.hour * 60 + t.minute


def in_span(span: tuple[int, int] | None, ts: float) -> bool:
    """Is local time `ts` inside the daily span (start, end)? The span may
    cross midnight."""
    if span is None:
        return False
    start, end = span
    m = _minute_of_day(ts)
    return start <= m < end if start < end else (m >= start or m < end)


def span_end(span: tuple[int, int], ts: float) -> float:
    """The next time the span's end comes round after `ts`."""
    t = datetime.fromtimestamp(ts)
    end = t.replace(hour=span[1] // 60, minute=span[1] % 60, second=0, microsecond=0)
    if end.timestamp() <= ts:
        end += timedelta(days=1)
    return end.timestamp()


# --- sending -----------------------------------------------------------------

def _smtp(host: str, port: int):
    """An open connection to the mail server. Port 465 speaks TLS from the
    first byte; every other port starts in the clear and must upgrade.
    Tests replace this function; nothing else in the app opens a connection
    to the outside world."""
    if port == 465:
        return smtplib.SMTP_SSL(host, port, timeout=SMTP_TIMEOUT_S,
                                context=ssl.create_default_context())
    return smtplib.SMTP(host, port, timeout=SMTP_TIMEOUT_S)


def _one_line(text: str) -> str:
    return " ".join(text.split())


def send_email(cfg: Config, subject: str, text: str) -> None:
    """Sends one plain-text mail. Raises NotifyError."""
    recipients = [addr for _, addr in getaddresses([cfg.email_to]) if addr]
    if not recipients:
        raise NotifyError("no recipient address is set")
    msg = EmailMessage()
    msg["Subject"] = _one_line(subject)[:200]
    msg["From"] = cfg.sender
    msg["To"] = ", ".join(recipients)
    msg["Date"] = formatdate(localtime=True)
    msg["Message-ID"] = make_msgid(domain="polo-water.local")
    msg.set_content(text)
    where = f"{cfg.email_host}:{cfg.email_port}"
    try:
        client = _smtp(cfg.email_host, cfg.email_port)
    except (socket.timeout, TimeoutError, smtplib.SMTPServerDisconnected):
        # smtplib reports a greeting that never came as a disconnect.
        raise NotifyError(f"the mail server {where} did not answer in time") from None
    except ssl.SSLError:
        raise NotifyError(f"no secure connection to {where}: port 465 expects TLS, "
                          "587 STARTTLS") from None
    except (OSError, smtplib.SMTPException) as e:
        raise NotifyError(f"could not reach the mail server {where} ({type(e).__name__})") from None
    try:
        with client:
            if cfg.email_port != 465:
                client.ehlo()
                if not client.has_extn("starttls"):
                    raise NotifyError("the mail server does not offer STARTTLS, "
                                      "so nothing was sent over the open connection")
                client.starttls(context=ssl.create_default_context())
                client.ehlo()
            if cfg.email_user:
                client.login(cfg.email_user, cfg.email_password)
            refused = client.send_message(msg, from_addr=cfg.sender, to_addrs=recipients)
            if refused:
                raise NotifyError("the mail server refused "
                                  + ", ".join(sorted(str(a) for a in refused)))
    except NotifyError:
        raise
    except smtplib.SMTPAuthenticationError:
        raise NotifyError("the mail server refused the user name or password") from None
    except smtplib.SMTPRecipientsRefused:
        raise NotifyError("the mail server refused the recipient address") from None
    except smtplib.SMTPSenderRefused:
        raise NotifyError("the mail server refused the sender address") from None
    except smtplib.SMTPResponseException as e:
        said = e.smtp_error.decode("utf-8", "replace") if isinstance(e.smtp_error, bytes) \
            else str(e.smtp_error)
        raise NotifyError(scrub(f"the mail server answered {e.smtp_code}: {said}", cfg)) from None
    except (socket.timeout, TimeoutError, smtplib.SMTPServerDisconnected):
        raise NotifyError(f"the mail server {where} stopped answering") from None
    except ssl.SSLError:
        raise NotifyError(f"the secure connection to {where} failed") from None
    except (OSError, smtplib.SMTPException) as e:
        raise NotifyError(f"sending through {where} failed ({type(e).__name__})") from None


def compose(title: str, body: str, link: str = "", raised_ts: float | None = None,
            now: float | None = None) -> tuple[str, str]:
    """(mail subject, mail text). A message that goes out well after its
    alert was raised (quiet hours, a retry) says when that was."""
    parts = [_one_line(title), body.strip()]
    if raised_ts is not None and now is not None and now - raised_ts > 20 * 60:
        t = datetime.fromtimestamp(raised_ts)
        parts.append(f"Raised {t:%a} {t.day} {t:%b}, {t:%H:%M}.")
    if link:
        parts.append(link)
    return f"Polo Water: {_one_line(title)}", "\n\n".join(p for p in parts if p)


def send(cfg: Config, title: str, body: str, link: str = "", raised_ts: float | None = None,
         now: float | None = None) -> str | None:
    """Mails one message. Returns None if it went out, else why not (a text
    that is safe to store and show). Never raises."""
    if not cfg.ready:
        return "email is not set up"
    subject, text = compose(title, body, link, raised_ts, now)
    try:
        send_email(cfg, subject, text)
    except NotifyError as e:
        return scrub(str(e), cfg)
    except Exception as e:  # a bug here must not take the caller down
        return scrub(f"sending failed ({type(e).__name__})", cfg)
    return None
