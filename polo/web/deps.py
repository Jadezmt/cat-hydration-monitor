"""What every route shares: the database connection, the signed-in user, the
CSRF check and template rendering.

Access control lives in one place, `require_user`. Every router except the
sign-in pages is created with it as a dependency, and a test walks the route
table to prove nothing is reachable without it.
"""

from __future__ import annotations

import hmac
import queue
import secrets
import sqlite3
from pathlib import Path
from typing import Iterator
from urllib.parse import urlsplit

from fastapi import Depends, HTTPException, Request
from fastapi.templating import Jinja2Templates

from .. import auth, db
from . import formatting

HERE = Path(__file__).parent
STATIC_DIR = HERE / "static"

SESSION_COOKIE = "polo_session"
PRE_COOKIE = "polo_pre"       # CSRF token for the forms shown before sign-in
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}

templates = Jinja2Templates(directory=HERE / "templates")
templates.env.trim_blocks = True
templates.env.lstrip_blocks = True
formatting.install(templates.env)


def static_url(name: str) -> str:
    """/static/<name>?v=<mtime>, so browsers can cache static files for a
    long time and still pick up a new version after a deploy."""
    try:
        version = int((STATIC_DIR / name).stat().st_mtime)
    except OSError:
        version = 0
    return f"/static/{name}?v={version}"


templates.env.globals["static_url"] = static_url


class NotSignedIn(Exception):
    """No valid session. Handled in app.py: redirect to /login or 401."""


class SetupNeeded(Exception):
    """No users exist yet. Handled in app.py: redirect to /setup."""


class Pool:
    """Keeps SQLite connections open between requests.

    Opening one per request would create and delete the WAL's -shm file each
    time when the website is the only process using the database: a write to
    the SD card for every page view.
    """

    def __init__(self, path: Path):
        self.path = path
        self._free: queue.LifoQueue[sqlite3.Connection] = queue.LifoQueue()

    def acquire(self) -> sqlite3.Connection:
        try:
            return self._free.get_nowait()
        except queue.Empty:
            return db.connect(self.path)

    def release(self, conn: sqlite3.Connection) -> None:
        if conn.in_transaction:
            conn.rollback()
        self._free.put(conn)

    def close(self) -> None:
        while True:
            try:
                self._free.get_nowait().close()
            except queue.Empty:
                return


def get_conn(request: Request) -> Iterator[sqlite3.Connection]:
    pool: Pool = request.app.state.pool
    conn = pool.acquire()
    try:
        yield conn
    finally:
        pool.release(conn)


# BEHIND A PROXY
#
# On the home LAN the site is reached directly, over plain HTTP. From outside
# it is reached through `tailscale serve`, which ends HTTPS on the Pi and
# passes the request to 127.0.0.1 with X-Forwarded-For and X-Forwarded-Proto.
# uvicorn applies those two headers itself, and only when the connection comes
# from 127.0.0.1 (its --forwarded-allow-ips default), so a device on the LAN
# cannot claim another address or claim HTTPS. By the time a request reaches
# this code, its client address and its scheme are the real ones either way.

def client_ip(request: Request) -> str | None:
    return request.client.host if request.client else None


def is_https(request: Request) -> bool:
    """Whether the browser reached the site over HTTPS. Cookies set on such a
    request are marked Secure, so the browser never sends them over plain HTTP."""
    return request.url.scheme == "https"


def same_origin(request: Request) -> bool:
    """False when a browser says the request came from another site. Requests
    without an Origin header (older browsers, scripts) pass; the CSRF token
    still has to match."""
    origin = request.headers.get("origin")
    if not origin:
        return True
    return origin != "null" and urlsplit(origin).netloc == request.headers.get("host", "")


async def submitted_csrf(request: Request) -> str | None:
    """The CSRF token sent with a state-changing request: the X-CSRF-Token
    header (HTMX) or the csrf_token form field (plain forms)."""
    if request.method in SAFE_METHODS:
        return None
    token = request.headers.get("x-csrf-token")
    if not token:
        kind = request.headers.get("content-type", "")
        if kind.startswith(("application/x-www-form-urlencoded", "multipart/form-data")):
            value = (await request.form()).get("csrf_token")
            token = value if isinstance(value, str) else None
    return token


def tokens_match(a: str | None, b: str | None) -> bool:
    return bool(a) and bool(b) and hmac.compare_digest(a.encode(), b.encode())


def require_user(request: Request, conn: sqlite3.Connection = Depends(get_conn),
                 submitted: str | None = Depends(submitted_csrf)) -> auth.AuthSession:
    """The signed-in user, or no entry. Also enforces the CSRF token on every
    request that is not a plain read."""
    if auth.user_count(conn) == 0:
        raise SetupNeeded()
    session = auth.session_for_token(conn, request.cookies.get(SESSION_COOKIE))
    if session is None:
        raise NotSignedIn()
    if request.method not in SAFE_METHODS:
        if not same_origin(request) or not tokens_match(submitted, session.csrf_token):
            raise HTTPException(403, "This form has expired. Reload the page and try again.")
    request.state.user = session
    return session


def require_admin(user: auth.AuthSession = Depends(require_user)) -> auth.AuthSession:
    if not user.is_admin:
        raise HTTPException(403, "Only an admin can open this page.")
    return user


def pre_csrf_token(request: Request) -> str:
    """The token for a form shown before sign-in (login, setup): the browser
    gets it in a cookie and in the form, and must send back both."""
    return request.cookies.get(PRE_COOKIE) or secrets.token_urlsafe(24)


def pre_csrf_ok(request: Request, form_token: str | None) -> bool:
    return same_origin(request) and tokens_match(request.cookies.get(PRE_COOKIE), form_token)


def is_htmx(request: Request) -> bool:
    return request.headers.get("hx-request") == "true"


# Colours that tell cats apart on charts: the first slots of the site's
# categorical palette, given in the order the cats were added and never
# reused. A seventh cat is drawn in the neutral colour.
CAT_COLOURS = 6


class Household:
    """The cats and the cameras, as the templates need them. Read once per
    request (two small queries) and passed to every template as `hh`.

    Two switches decide what the pages show:
      multi      two or more active cats: the home page shows each cat, and a
                 person can say which cat an event shows.
      show_cats  two or more cats ever (one may have left the household):
                 drinks and events say whose they are, and lists and
                 analytics can be filtered by cat.
    With a single cat both are off and the site is the one-cat site.
    """

    def __init__(self, conn: sqlite3.Connection):
        self.all_cats = [dict(r) for r in conn.execute(
            "SELECT id, name, description, photo, active FROM cats ORDER BY id")]
        for slot, cat in enumerate(self.all_cats, start=1):
            cat["slot"] = slot if slot <= CAT_COLOURS else 0
            cat["photo_url"] = formatting.media_url(cat["photo"])
        self.cats = [c for c in self.all_cats if c["active"]]
        self.by_id = {c["id"]: c for c in self.all_cats}
        self.multi = len(self.cats) >= 2
        self.show_cats = len(self.all_cats) >= 2
        devices = conn.execute("SELECT id, name, bowl FROM devices ORDER BY id").fetchall()
        self.devices = {d["id"]: (f"{d['name']} · {d['bowl']}" if d["bowl"] else d["name"])
                        for d in devices}
        self.multi_device = len(devices) >= 2

    @property
    def title(self) -> str:
        """The cat's name with one cat; the cats' names with a few."""
        names = [c["name"] for c in self.cats]
        if not names:
            return "Your cat"
        if len(names) > 3:
            return "The cats"
        return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]

    def cat(self, cat_id: int | None) -> dict | None:
        return self.by_id.get(cat_id)

    def cat_name(self, cat_id: int | None, unknown: str = "Not identified") -> str:
        cat = self.by_id.get(cat_id)
        return cat["name"] if cat else unknown

    def slot(self, cat_id: int | None) -> int:
        """The cat's colour slot, 1 to CAT_COLOURS; 0 = the neutral colour."""
        cat = self.by_id.get(cat_id)
        return cat["slot"] if cat else 0

    def device(self, device_id: int | None) -> str:
        return self.devices.get(device_id) or f"Camera {device_id}"

    def cat_filter(self, value: str | None) -> tuple[int | None, str]:
        """Reads a ?cat= value: (the cat_id for polo.stats, the value to put
        back into links). "" or anything unknown means every cat; "none" the
        drinks of a cat nobody could name."""
        from .. import stats
        if not self.show_cats or not value:
            return None, ""
        if value == "none":
            return stats.UNIDENTIFIED, "none"
        try:
            cat_id = int(value)
        except ValueError:
            return None, ""
        return (cat_id, str(cat_id)) if cat_id in self.by_id else (None, "")


class Page:
    """A request from a signed-in user, with what its template needs."""

    def __init__(self, request: Request, conn: sqlite3.Connection, user: auth.AuthSession):
        self.request = request
        self.conn = conn
        self.user = user
        self.data_dir: Path = request.app.state.data_dir
        self._household: Household | None = None

    @property
    def household(self) -> Household:
        if self._household is None:
            self._household = Household(self.conn)
        return self._household

    def forget_household(self) -> None:
        """After a change to the cats, so the page drawn next shows it."""
        self._household = None

    @property
    def cat(self) -> str:
        """Who the site is about, for titles and sentences: the cat's name, or
        the cats' names ("Polo and Mochi") when there are several."""
        return self.household.title

    def render(self, name: str, status_code: int = 200, **context):
        context.update(user=self.user, csrf=self.user.csrf_token, cat=self.cat,
                       path=self.request.url.path)
        # Not forced on a feature's template that passes its own `hh`.
        context.setdefault("hh", self.household)
        return templates.TemplateResponse(self.request, name, context, status_code=status_code)


def page(request: Request, conn: sqlite3.Connection = Depends(get_conn),
         user: auth.AuthSession = Depends(require_user)) -> Page:
    return Page(request, conn, user)


def admin_page(request: Request, conn: sqlite3.Connection = Depends(get_conn),
               user: auth.AuthSession = Depends(require_admin)) -> Page:
    return Page(request, conn, user)
