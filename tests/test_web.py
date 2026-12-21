"""Tests for the website: who can reach what, CSRF, the setup flow, the frame
route, and the two ways of labelling (blind and review)."""

import json
import os
import re
import time

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from PIL import Image
from starlette.routing import Mount
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from polo import auth, db
from polo.web import (alerts_routes, auth_routes, cats_routes, deps, devices_routes, health_routes,
                      live_routes,
                      reports_routes, shadow_routes)
from polo.web import api as device_api
from polo.web import routes as page_routes
from polo.web.app import create_app

ADMIN = ("jade", "correct horse battery")
PUBLIC_PATHS = {"/login", "/setup"}
SECRET_NOTE = "ZEBRA-NOTE-the cat laps at the water"
SECRET_MODEL = "secret-model:9b"


class Site:
    def __init__(self, tmp_path):
        self.data = tmp_path / "data"
        self.data.mkdir()
        self.db_path = self.data / "polo.db"
        self.app = create_app(db_path=self.db_path, data_dir=self.data,
                              ollama_url="http://127.0.0.1:9")   # nothing listens there
        self.conn = db.connect(self.db_path)

    def client(self) -> TestClient:
        return TestClient(self.app, follow_redirects=False)

    def add_user(self, name, password, admin=False) -> int:
        return auth.create_user(self.conn, name, password, is_admin=admin)

    def add_event(self, start_ts, length=20.0, label="drinking", note=SECRET_NOTE,
                  span=(None, None), files=False) -> int:
        frames = [{"file": f"f_{i:04d}.jpg", "t": i * 0.5} for i in range(int(length * 2) + 1)]
        path = f"events/2026-12-01/{int(start_ts)}"
        with self.conn:
            event_id = self.conn.execute(
                "INSERT INTO events(path, started_at, ended_at, start_ts, end_ts, n_frames, "
                "frames, ingested_at) VALUES(?,?,?,?,?,?,?,?)",
                (path, "", "", start_ts, start_ts + length, len(frames), json.dumps(frames),
                 start_ts)).lastrowid
            if label:
                self.conn.execute(
                    "INSERT INTO judgments(event_id, run, model, prompt_id, thinking, label, "
                    "confidence, note, drink_start_s, drink_end_s, latency_ms, created_ts) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                    (event_id, "production", SECRET_MODEL, "zq-prompt", 0, label, 0.87, note, *span,
                     1500, start_ts + 30))
        if files:
            folder = self.data / path
            folder.mkdir(parents=True)
            for f in frames[:3]:
                Image.new("RGB", (8, 6), (90, 120, 150)).save(folder / f["file"], "JPEG")
        return event_id

    def label_row(self, event_id):
        return self.conn.execute("SELECT * FROM labels WHERE event_id = ?", (event_id,)).fetchone()

    def sessions(self):
        return self.conn.execute("SELECT * FROM sessions ORDER BY start_ts").fetchall()


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "SCRYPT_N", 2 ** 8)   # fast hashing; see tests/test_auth.py
    monkeypatch.setattr(auth, "_dummy", None)
    s = Site(tmp_path)
    yield s
    s.conn.close()
    s.app.state.pool.close()


def form_token(html: str) -> str:
    return re.search(r'name="csrf_token" value="([^"]+)"', html).group(1)


def sign_in(client: TestClient, name=ADMIN[0], password=ADMIN[1]):
    page = client.get("/login")
    return client.post("/login", data={"username": name, "password": password,
                                       "csrf_token": form_token(page.text)})


@pytest.fixture
def admin(site):
    """A signed-in admin client, with .csrf holding its session's token."""
    site.add_user(*ADMIN, admin=True)
    client = site.client()
    assert sign_in(client).status_code == 303
    client.csrf = form_token(client.get("/account").text)
    return client


# Routers whose every route needs a signed-in user.
FEATURE_ROUTERS = (devices_routes.router, cats_routes.router, alerts_routes.router,
                   reports_routes.router, live_routes.router, shadow_routes.router)
ROUTERS = (auth_routes.public, auth_routes.private, page_routes.router) + FEATURE_ROUTERS
# The cameras' API is the one router that is not behind a sign-in: every route
# of it must check a device token instead (tests/test_api.py).
DEVICE_API = device_api.router
# The health check answers anyone, and so may say nothing about the household.
HEALTH = health_routes.router


def api_routes() -> list[APIRoute]:
    """Every route the site defines. Read from the routers themselves, because
    how an app lists included routers differs between FastAPI versions."""
    return [r for router in ROUTERS for r in router.routes if isinstance(r, APIRoute)]


def protected_routes(app=None):
    for route in api_routes():
        if route.path not in PUBLIC_PATHS:
            path = route.path.replace("{path:path}", "events/2026-12-01/1/f_0000.jpg")
            path = re.sub(r"\{[a-z_]+\}", "1", path)  # any id
            assert "{" not in path, f"test does not know how to fill {route.path}"
            for method in sorted(route.methods - {"HEAD", "OPTIONS"}):
                yield method, path


# --- who can reach what ------------------------------------------------------

def test_only_the_sign_in_pages_and_static_files_are_public(site):
    """Guards the allow-list itself: a new route that forgets require_user
    fails the next test; a new public route has to be added here on purpose."""
    known = ({r.path for r in api_routes()} | {r.path for r in DEVICE_API.routes}
             | {r.path for r in HEALTH.routes})
    assert {r.path for r in HEALTH.routes} == {"/healthz"}
    assert {r.path for r in auth_routes.public.routes} == PUBLIC_PATHS
    for entry in site.app.routes:       # the app serves our three routers, /static, nothing else
        if isinstance(entry, Mount):
            assert entry.path == "/static"
        elif isinstance(entry, APIRoute):
            assert entry.path in known
        else:
            assert getattr(entry, "original_router", None) in ROUTERS + (DEVICE_API, HEALTH), entry
    for router in (auth_routes.private, page_routes.router) + FEATURE_ROUTERS:
        assert any(d.dependency is deps.require_user for d in router.dependencies)
    assert len(list(protected_routes())) >= 25


def test_the_camera_api_is_under_its_own_prefix_and_never_uses_the_sign_in(site):
    """Device routes are authenticated by token. One that also accepted a
    browser session would need CSRF protection, which the API does not have."""
    for route in DEVICE_API.routes:
        assert route.path.startswith("/api/v1/"), route.path
    assert not any(d.dependency is deps.require_user for d in DEVICE_API.dependencies)


def test_every_route_refuses_anonymous_access(site):
    site.add_user(*ADMIN, admin=True)
    site.add_event(1_800_000_000.0, files=True)
    anonymous = site.client()
    for method, path in protected_routes(site.app):
        plain = anonymous.request(method, path)
        assert plain.status_code == 401, f"{method} {path} answered {plain.status_code}"
        assert "Sign in first." == plain.text
        htmx = anonymous.request(method, path, headers={"HX-Request": "true"})
        assert htmx.status_code == 401 and htmx.headers["hx-redirect"] == "/login"
        if method == "GET":
            browser = anonymous.get(path, headers={"accept": "text/html"})
            assert browser.status_code == 303, path
            assert browser.headers["location"].startswith("/login")
    # A made-up or expired cookie is no better than none.
    anonymous.cookies.set(deps.SESSION_COOKIE, "not-a-real-token")
    assert anonymous.get("/").status_code == 401
    assert anonymous.get("/media/events/2026-12-01/1800000000/f_0000.jpg").status_code == 401


def test_health_check_answers_anyone_and_tells_nothing_about_the_household(site):
    site.add_user(*ADMIN, admin=True)
    site.add_event(1_800_000_000.0)
    db.set_setting(site.conn, "judge_model", SECRET_MODEL)
    db.set_status(site.conn, "worker_last_run", "2026-12-01T10:00:00+00:00")
    reply = site.client().get("/healthz")
    assert reply.status_code == 200
    body = reply.json()
    assert set(body) == {"status", "release", "schema", "schema_expected", "worker_last_run_age_s"}
    assert body["status"] == "ok" and body["schema"] == len(db.MIGRATIONS) == body["schema_expected"]
    assert body["worker_last_run_age_s"] > 0
    for private in (SECRET_NOTE, SECRET_MODEL, ADMIN[0], "events/"):
        assert private not in reply.text
    assert reply.headers["cache-control"] == "no-store"
    # Before the worker has ever run there is simply no age.
    with site.conn:
        site.conn.execute("DELETE FROM status")
    assert site.client().get("/healthz").json()["worker_last_run_age_s"] is None


def test_health_check_fails_when_the_code_expects_a_newer_schema(site, monkeypatch):
    """What a deploy sees when the migration did not run: not "ok", so the
    release is rolled back instead of serving pages that will break."""
    assert site.client().get("/healthz").status_code == 200
    monkeypatch.setattr(db, "MIGRATIONS", db.MIGRATIONS + ["SELECT 1;"])
    # Connections the site already holds were migrated by the old list.
    reply = site.client().get("/healthz")
    assert reply.status_code == 503
    assert reply.json()["status"] == "schema"
    assert reply.json()["schema"] == reply.json()["schema_expected"] - 1


def test_expired_and_revoked_sessions_are_refused(site, admin):
    assert admin.get("/").status_code == 200
    with site.conn:
        site.conn.execute("UPDATE auth_sessions SET expires_ts = ?", (time.time() - 1,))
    assert admin.get("/").status_code == 401
    with site.conn:
        site.conn.execute("UPDATE auth_sessions SET expires_ts = ?", (time.time() + 60,))
    assert admin.get("/").status_code == 200
    auth.revoke_all(site.conn, 1)
    assert admin.get("/").status_code == 401


def test_no_api_docs(site, admin):
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert admin.get(path).status_code == 404


def test_static_files_are_served_and_vendored(site):
    client = site.client()
    assert client.get("/static/app.css").status_code == 200
    assert "htmx" in client.get("/static/vendor/htmx.min.js").text[:200]
    assert "Chart.js" in client.get("/static/vendor/chart.umd.js").text[:200]
    assert client.get("/static/../app.py").status_code in (400, 404)


# --- first run ---------------------------------------------------------------

def test_setup_is_the_only_thing_reachable_on_an_empty_site(site):
    client = site.client()
    for method, path in protected_routes(site.app):
        r = client.request(method, path, headers={"accept": "text/html"})
        assert r.status_code == 303 and r.headers["location"] == "/setup", (method, path)
    assert client.get("/login").headers["location"] == "/setup"
    assert client.post("/login", data={"username": "a", "password": "b"}).headers["location"] \
        == "/setup"
    assert client.get("/", headers={"HX-Request": "true"}).headers["hx-redirect"] == "/setup"


def test_setup_creates_the_admin_once(site):
    client = site.client()
    page = client.get("/setup")
    assert page.status_code == 200 and "Create the first account" in page.text
    token = form_token(page.text)
    good = {"username": "jade", "password": "correct horse battery",
            "confirm": "correct horse battery"}

    # Without the token from the form, nothing happens.
    assert client.post("/setup", data=good).status_code == 403
    assert client.post("/setup", data={**good, "csrf_token": "guess"}).status_code == 403
    assert auth.user_count(site.conn) == 0
    # Form mistakes are explained and nothing is created.
    r = client.post("/setup", data={**good, "confirm": "different", "csrf_token": token})
    assert r.status_code == 400 and "not the same" in r.text
    r = client.post("/setup", data={"username": "jade", "password": "short", "confirm": "short",
                                    "csrf_token": token})
    assert r.status_code == 400 and auth.user_count(site.conn) == 0

    done = client.post("/setup", data={**good, "csrf_token": token})
    assert done.status_code == 303 and done.headers["location"] == "/"
    user = site.conn.execute("SELECT username, is_admin FROM users").fetchone()
    assert tuple(user) == ("jade", 1)
    assert client.get("/").status_code == 200          # and it signed the new admin in

    # The door is now shut: setup redirects away and cannot make a second admin.
    stranger = site.client()
    assert stranger.get("/setup").headers["location"] == "/login"
    token = form_token(stranger.get("/login").text)
    again = stranger.post("/setup", data={"username": "mallory", "password": "long password 1",
                                          "confirm": "long password 1", "csrf_token": token})
    assert again.status_code == 303 and auth.user_count(site.conn) == 1


# --- signing in --------------------------------------------------------------

def test_login_over_plain_http_sets_an_httponly_lax_cookie_without_secure(site):
    site.add_user(*ADMIN, admin=True)
    client = site.client()
    r = sign_in(client)
    assert r.status_code == 303 and r.headers["location"] == "/"
    cookie = next(h for h in r.headers.get_list("set-cookie")
                  if h.startswith(deps.SESSION_COOKIE + "="))
    flags = cookie.lower()
    assert "httponly" in flags and "samesite=lax" in flags and "secure" not in flags
    assert "max-age=%d" % auth.SESSION_LIFETIME_S in flags
    token = client.cookies.get(deps.SESSION_COOKIE)
    stored = [r[0] for r in site.conn.execute("SELECT token_hash FROM auth_sessions")]
    assert stored == [auth.hash_token(token)] and token not in stored


def test_login_needs_the_form_token(site):
    site.add_user(*ADMIN, admin=True)
    client = site.client()
    client.get("/login")
    r = client.post("/login", data={"username": ADMIN[0], "password": ADMIN[1]})
    assert r.status_code == 403 and deps.SESSION_COOKIE not in client.cookies
    assert site.conn.execute("SELECT COUNT(*) FROM auth_sessions").fetchone()[0] == 0


# --- reached over HTTPS, through a proxy on the same machine -------------------
#
# `tailscale serve` ends HTTPS on the Pi and passes each request to 127.0.0.1
# with X-Forwarded-For and X-Forwarded-Proto, keeping the Host header. uvicorn
# applies the two headers with ProxyHeadersMiddleware when the connection comes
# from 127.0.0.1 or ::1 (its default), so these tests wrap the app the same way.

OUTSIDE = "polo.example.ts.net"
FORWARDED = {"x-forwarded-proto": "https", "x-forwarded-for": "100.64.0.7"}


def behind_uvicorn(site, from_addr: str) -> TestClient:
    """A client whose requests reach the app the way uvicorn hands them over,
    arriving from `from_addr`. Cookies are passed by hand in these tests: the
    client itself speaks plain HTTP, as the proxy does, and would hold back a
    Secure cookie."""
    app = ProxyHeadersMiddleware(site.app, trusted_hosts="127.0.0.1,::1")
    return TestClient(app, base_url=f"http://{OUTSIDE}", client=(from_addr, 40000),
                      follow_redirects=False, cookies=None)


def cookie(response, name: str) -> str:
    return next(h for h in response.headers.get_list("set-cookie") if h.startswith(name + "="))


def cookie_value(response, name: str) -> str:
    return cookie(response, name).split(";")[0].split("=", 1)[1]


def test_over_https_through_the_local_proxy_cookies_are_secure(site):
    site.add_user(*ADMIN, admin=True)
    proxy = behind_uvicorn(site, "127.0.0.1")
    page = proxy.get("/login", headers=FORWARDED)
    assert page.headers["strict-transport-security"] == "max-age=31536000"
    assert "secure" in cookie(page, deps.PRE_COOKIE).lower()
    proxy.cookies.clear()
    r = proxy.post("/login", headers={
        **FORWARDED, "origin": f"https://{OUTSIDE}",
        "cookie": f"{deps.PRE_COOKIE}={cookie_value(page, deps.PRE_COOKIE)}"},
        data={"username": ADMIN[0], "password": ADMIN[1], "csrf_token": form_token(page.text)})
    assert r.status_code == 303 and r.headers["location"] == "/"
    flags = cookie(r, deps.SESSION_COOKIE).lower()
    assert "secure" in flags and "httponly" in flags and "samesite=lax" in flags
    # The session works on the next request, and the address on record is the
    # device's own, not the proxy's.
    proxy.cookies.clear()
    home = proxy.get("/", headers={
        **FORWARDED, "cookie": f"{deps.SESSION_COOKIE}={cookie_value(r, deps.SESSION_COOKIE)}"})
    assert home.status_code == 200
    assert [row[0] for row in site.conn.execute("SELECT ip FROM login_attempts")] == ["100.64.0.7"]


def test_through_the_proxy_a_lockout_follows_the_device_not_the_proxy(site, monkeypatch):
    monkeypatch.setattr(auth, "MAX_FAILS_PER_USER", 1000)    # leave only the per-address limit
    site.add_user(*ADMIN, admin=True)
    proxy = behind_uvicorn(site, "127.0.0.1")

    def attempt(device: str, name: str):
        proxy.cookies.clear()
        headers = {"x-forwarded-proto": "https", "x-forwarded-for": device}
        page = proxy.get("/login", headers=headers)
        proxy.cookies.clear()
        return proxy.post("/login", headers={
            **headers, "cookie": f"{deps.PRE_COOKIE}={cookie_value(page, deps.PRE_COOKIE)}"},
            data={"username": name, "password": "wrong", "csrf_token": form_token(page.text)})

    for i in range(auth.MAX_FAILS_PER_IP):
        assert attempt("100.64.0.7", f"name{i}").status_code == 401
    assert attempt("100.64.0.7", "another").status_code == 429     # that device now waits
    assert attempt("100.64.0.8", "another").status_code == 401     # a second device does not


def test_a_device_on_the_lan_cannot_claim_https_or_another_address(site):
    site.add_user(*ADMIN, admin=True)
    lan = behind_uvicorn(site, "192.168.6.50")
    page = lan.get("/login", headers=FORWARDED)
    assert "strict-transport-security" not in page.headers
    assert "secure" not in cookie(page, deps.PRE_COOKIE).lower()
    lan.cookies.clear()
    r = lan.post("/login", headers={
        **FORWARDED, "cookie": f"{deps.PRE_COOKIE}={cookie_value(page, deps.PRE_COOKIE)}"},
        data={"username": ADMIN[0], "password": ADMIN[1], "csrf_token": form_token(page.text)})
    assert r.status_code == 303 and "secure" not in cookie(r, deps.SESSION_COOKIE).lower()
    assert [row[0] for row in site.conn.execute("SELECT ip FROM login_attempts")] == ["192.168.6.50"]


def test_unknown_user_and_wrong_password_get_the_same_answer(site):
    site.add_user(*ADMIN, admin=True)
    client = site.client()
    wrong = sign_in(client, ADMIN[0], "not the password")
    unknown = sign_in(client, "nobody", "not the password")
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.text.replace(ADMIN[0], "NAME") == unknown.text.replace("nobody", "NAME")
    assert "do not match" in wrong.text


def test_login_rate_limit(site):
    site.add_user(*ADMIN, admin=True)
    client = site.client()
    for _ in range(auth.MAX_FAILS_PER_USER):
        assert sign_in(client, ADMIN[0], "wrong").status_code == 401
    locked = sign_in(client, *ADMIN)              # even the right password now waits
    assert locked.status_code == 429 and "Too many attempts" in locked.text
    assert deps.SESSION_COOKIE not in client.cookies
    # The same happens for a name that does not exist.
    for _ in range(auth.MAX_FAILS_PER_USER):
        assert sign_in(client, "ghost", "wrong").status_code == 401
    assert sign_in(client, "ghost", "wrong").status_code == 429


def test_next_only_goes_to_local_pages(site):
    site.add_user(*ADMIN, admin=True)
    for target, expected in (("/analytics?days=7", "/analytics?days=7"),
                             ("https://evil.example/", "/"), ("//evil.example/", "/")):
        client = site.client()
        page = client.get("/login", params={"next": target})
        r = client.post("/login", data={"username": ADMIN[0], "password": ADMIN[1],
                                        "next": target, "csrf_token": form_token(page.text)})
        assert r.headers["location"] == expected


def test_sign_out_and_sign_out_everywhere(site, admin):
    phone = site.client()
    sign_in(phone)
    phone.csrf = form_token(phone.get("/account").text)
    assert admin.post("/logout").status_code == 403            # needs its CSRF token
    assert admin.post("/logout", data={"csrf_token": admin.csrf}).headers["location"] == "/login"
    assert admin.get("/").status_code == 401
    assert phone.get("/").status_code == 200                   # other devices unaffected

    laptop = site.client()
    sign_in(laptop)
    r = phone.post("/logout-all", data={"csrf_token": phone.csrf})
    assert r.status_code == 303
    assert phone.get("/").status_code == 401 and laptop.get("/").status_code == 401
    assert site.conn.execute("SELECT COUNT(*) FROM auth_sessions").fetchone()[0] == 0


# --- CSRF ----------------------------------------------------------------------

def test_every_state_change_needs_the_csrf_token(site, admin):
    site.add_event(1_800_000_000.0)
    posts = [(m, p) for m, p in protected_routes(site.app) if m != "GET"]
    assert len(posts) >= 10
    for method, path in posts:
        for headers, data in (({}, {}), ({"X-CSRF-Token": "wrong"}, {}),
                              ({}, {"csrf_token": "wrong"}), ({"HX-Request": "true"}, {})):
            r = admin.request(method, path, headers=headers, data=data)
            assert r.status_code == 403, f"{method} {path} accepted a request without the token"
    assert admin.get("/").status_code == 200               # nothing above signed us out
    assert site.label_row(1) is None


def test_csrf_token_is_accepted_from_header_or_form_but_not_cross_site(site, admin):
    event = site.add_event(1_800_000_000.0)
    ok = admin.post(f"/events/{event}/label", data={"label": "other"},
                    headers={"X-CSRF-Token": admin.csrf, "HX-Request": "true"})
    assert ok.status_code == 200 and site.label_row(event)["label"] == "other"
    ok = admin.post(f"/events/{event}/label", data={"label": "sniffing", "csrf_token": admin.csrf})
    assert ok.status_code == 303 and site.label_row(event)["label"] == "sniffing"
    # Right token, but the browser says another site sent the form.
    r = admin.post(f"/events/{event}/label", data={"label": "no_cat", "csrf_token": admin.csrf},
                   headers={"Origin": "http://evil.example"})
    assert r.status_code == 403 and site.label_row(event)["label"] == "sniffing"
    r = admin.post(f"/events/{event}/label", data={"label": "no_cat", "csrf_token": admin.csrf},
                   headers={"Origin": "http://testserver"})
    assert r.status_code == 303
    # One person's token does not work in another person's session.
    site.add_user("sam", "another long password")
    sam = site.client()
    sign_in(sam, "sam", "another long password")
    assert sam.post(f"/events/{event}/label",
                    data={"label": "other", "csrf_token": admin.csrf}).status_code == 403


def test_pages_carry_the_token_for_forms_and_for_htmx(site, admin):
    html = admin.get("/").text
    assert f"hx-headers='{{\"X-CSRF-Token\": \"{admin.csrf}\"}}'" in html
    assert f'name="csrf_token" value="{admin.csrf}"' in html


# --- account and users ---------------------------------------------------------

def test_change_password(site, admin):
    other = site.client()
    sign_in(other)
    new = "an even better password"
    r = admin.post("/account/password", data={"current": "wrong", "password": new,
                                              "confirm": new, "csrf_token": admin.csrf})
    assert r.status_code == 400 and "current password is not right" in r.text
    r = admin.post("/account/password", data={"current": ADMIN[1], "password": new,
                                              "confirm": "typo", "csrf_token": admin.csrf})
    assert r.status_code == 400
    r = admin.post("/account/password", data={"current": ADMIN[1], "password": new,
                                              "confirm": new, "csrf_token": admin.csrf})
    assert r.status_code == 303
    assert admin.get("/").status_code == 200        # this browser stays signed in
    assert other.get("/").status_code == 401        # the others do not
    assert sign_in(site.client(), ADMIN[0], ADMIN[1]).status_code == 401
    assert sign_in(site.client(), ADMIN[0], new).status_code == 303


def test_guessing_the_current_password_is_rate_limited(site, admin):
    data = {"current": "wrong", "password": "x" * 12, "confirm": "x" * 12, "csrf_token": admin.csrf}
    codes = [admin.post("/account/password", data=data).status_code for _ in range(7)]
    assert codes == [400] * auth.MAX_FAILS_PER_USER + [429, 429]


def test_admin_manages_users(site, admin):
    r = admin.post("/admin/users", data={"username": "sam", "password": "sam's password",
                                         "csrf_token": admin.csrf})
    assert r.status_code == 303
    sam_id = site.conn.execute("SELECT id FROM users WHERE username = 'sam'").fetchone()[0]
    assert "sam" in admin.get("/admin/users").text
    r = admin.post("/admin/users", data={"username": "sam", "password": "another password",
                                         "csrf_token": admin.csrf})
    assert r.status_code == 400 and "already taken" in r.text

    sam = site.client()
    assert sign_in(sam, "sam", "sam's password").status_code == 303
    sam.csrf = form_token(sam.get("/account").text)
    # A normal user sees the product but not the admin pages.
    assert sam.get("/").status_code == 200
    for path in ("/settings", "/admin/users"):
        assert sam.get(path).status_code == 403
    for path in ("/settings", "/admin/users", "/admin/users/1/delete", "/admin/users/1/password"):
        assert sam.post(path, data={"csrf_token": sam.csrf, "password": "hijacked password",
                                    "username": "eve"}).status_code == 403
    assert auth.user_count(site.conn) == 2

    # Reset: the old password stops working and sam is signed out everywhere.
    r = admin.post(f"/admin/users/{sam_id}/password",
                   data={"password": "reset password 1", "csrf_token": admin.csrf})
    assert r.status_code == 303 and sam.get("/").status_code == 401
    assert sign_in(site.client(), "sam", "sam's password").status_code == 401
    assert sign_in(sam, "sam", "reset password 1").status_code == 303

    # Remove: gone, and signed out. The admin cannot remove themselves.
    assert admin.post("/admin/users/1/delete", data={"csrf_token": admin.csrf}).status_code == 400
    assert admin.post(f"/admin/users/{sam_id}/delete",
                      data={"csrf_token": admin.csrf}).status_code == 303
    assert sam.get("/").status_code == 401 and auth.user_count(site.conn) == 1


# --- frames ----------------------------------------------------------------------

def test_media_serves_frames_to_signed_in_people_only(site, admin):
    site.add_event(1_800_000_000.0, files=True)
    url = "/media/events/2026-12-01/1800000000/f_0000.jpg"
    r = admin.get(url)
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert "private" in r.headers["cache-control"]
    assert site.client().get(url).status_code == 401


def test_media_cannot_be_tricked_out_of_the_data_folder(site, admin, tmp_path):
    site.add_event(1_800_000_000.0, files=True)
    outside = tmp_path / "secret.jpg"
    Image.new("RGB", (4, 4)).save(outside, "JPEG")
    (site.data / "notes.jpg").write_bytes(outside.read_bytes())
    event_dir = site.data / "events/2026-12-01/1800000000"
    (event_dir / "event.json").write_text("{}")
    os.symlink(outside, event_dir / "link.jpg")                 # a symlink leading out
    os.symlink(site.db_path, event_dir / "db.jpg")              # ...or to the database
    assert admin.get("/media/events/2026-12-01/1800000000/f_0000.jpg").status_code == 200
    attempts = [
        "/media/polo.db",                                       # the database sits in DATA_DIR
        "/media/notes.jpg",                                     # an image, but not in a frame folder
        "/media/events/2026-12-01/1800000000/event.json",       # not an image
        "/media/events/2026-12-01/1800000000/link.jpg",
        "/media/events/2026-12-01/1800000000/db.jpg",
        "/media/events/../polo.db",
        "/media/events/%2e%2e/polo.db",
        "/media/events/%2e%2e/%2e%2e/secret.jpg",
        "/media/events/..%2f..%2fsecret.jpg",
        "/media/events/2026-12-01/%2e%2e/%2e%2e/%2e%2e/secret.jpg",
        f"/media/{outside}",                                    # absolute path
        f"/media/events/{outside}",
        "/media//etc/passwd",
        "/media/events/2026-12-01/1800000000/f_0000.jpg%00.png",
        "/media/events/2026-12-01/1800000000",                  # a folder
        "/media/events/nothing-here.jpg",
        "/media/..%5c..%5csecret.jpg",
    ]
    for url in attempts:
        r = admin.get(url)
        assert r.status_code in (400, 404), f"{url} answered {r.status_code}"
        assert not r.content.startswith(b"\xff\xd8") and b"SQLite" not in r.content, url


# --- labelling -------------------------------------------------------------------

T0 = 1_800_000_000.0


def htmx(client):
    return {"X-CSRF-Token": client.csrf, "HX-Request": "true"}


def test_blind_label_is_saved_as_blind_with_its_span_and_sessions_follow(site, admin):
    event = site.add_event(T0, length=30, label="other")        # the model missed this drink
    later = site.add_event(T0 + 500, label=None)
    assert site.sessions() == []
    r = admin.post(f"/label/{event}", headers=htmx(admin),
                   data={"label": "drinking", "drink_start_s": "4.5", "drink_end_s": "21"})
    assert r.status_code == 200
    row = site.label_row(event)
    assert (row["label"], row["source"], row["drink_start_s"], row["drink_end_s"]) \
        == ("drinking", "blind", 4.5, 21.0)
    assert row["user_id"] == 1
    # Sessions were rebuilt: the drink exists and has the marked length.
    (session,) = site.sessions()
    assert session["start_ts"] == T0 + 4.5 and session["duration_s"] == 16.5
    # The answer carries the next event to label.
    assert f'action="/label/{later}"' in r.text

    r = admin.post(f"/label/{later}", data={"label": "no_cat", "csrf_token": admin.csrf})
    assert r.status_code == 303 and r.headers["location"] == "/label"
    row = site.label_row(later)
    assert (row["label"], row["source"], row["drink_start_s"]) == ("no_cat", "blind", None)
    assert "Everything is labelled" in admin.get("/label").text


def test_blind_label_validates_the_span(site, admin):
    event = site.add_event(T0, length=30, label=None)
    for start, end in (("10", ""), ("", "10"), ("20", "10"), ("-1", "5"), ("0", "31"),
                       ("abc", "5")):
        r = admin.post(f"/label/{event}", data={"label": "drinking", "drink_start_s": start,
                                                "drink_end_s": end, "csrf_token": admin.csrf})
        assert r.status_code == 400, (start, end)
    assert admin.post(f"/label/{event}", data={"label": "purring",
                                               "csrf_token": admin.csrf}).status_code == 400
    assert site.label_row(event) is None
    # Drinking without marks is allowed: only the label is known.
    admin.post(f"/label/{event}", data={"label": "drinking", "csrf_token": admin.csrf})
    row = site.label_row(event)
    assert (row["label"], row["drink_start_s"], row["drink_end_s"]) == ("drinking", None, None)
    # A span sent with another label is ignored.
    admin.post(f"/label/{event}", data={"label": "sniffing", "drink_start_s": "1",
                                        "drink_end_s": "2", "csrf_token": admin.csrf})
    row = site.label_row(event)
    assert (row["label"], row["source"], row["drink_start_s"]) == ("sniffing", "blind", None)


def test_label_page_never_shows_what_the_model_said(site, admin):
    """The blind queue is the ground truth for the model comparison: neither
    the page nor the fragments it swaps in may carry the verdict."""
    first = site.add_event(T0, label="sniffing", note=SECRET_NOTE)
    second = site.add_event(T0 + 100, label="drinking", note=SECRET_NOTE, span=(3.25, 9.75))
    site.add_event(T0 + 200, label="no_cat", note=SECRET_NOTE)
    pages = [
        admin.get("/label").text,
        admin.get("/label", headers={"HX-Request": "true"}).text,
        admin.get(f"/label?after={first}", headers={"HX-Request": "true"}).text,
        admin.get(f"/label?event={second}").text,
        admin.post(f"/label/{first}", headers=htmx(admin), data={"label": "other"}).text,
        admin.get(f"/label?event={first}").text,              # "Back" to the one just labelled
    ]
    for html in pages:
        assert "label-card" in html
        assert SECRET_NOTE not in html and "ZEBRA" not in html
        assert SECRET_MODEL not in html
        for leak in ("87%", "0.87", "% sure", "is-model", "model said", "the model's answer",
                     "Model was", "3.25", "9.75", "Waiting for the model", "zq-prompt"):
            assert leak not in html, leak
    # The same events do show the verdict where that is the point.
    shown = admin.get(f"/events/{second}").text
    assert SECRET_NOTE in shown and "87% sure" in shown and "zq-prompt" in shown


def test_review_correction_is_saved_as_review_and_sessions_follow(site, admin):
    event = site.add_event(T0, length=30, label="drinking", span=(5.0, 17.0))
    assert admin.get("/sessions").status_code == 200
    from polo.web import labeling
    labeling.rebuild(site.conn)
    assert len(site.sessions()) == 1
    r = admin.post(f"/events/{event}/label", headers=htmx(admin),
                   data={"label": "sniffing", "view": "row"})
    assert r.status_code == 200 and "Model was wrong" in r.text
    row = site.label_row(event)
    assert (row["label"], row["source"], row["user_id"]) == ("sniffing", "review", 1)
    assert site.sessions() == []                               # no longer a drink

    # Confirming the model's "drinking" keeps the model's span, so the
    # session's length does not jump when the owner taps "correct".
    r = admin.post(f"/events/{event}/label", headers=htmx(admin), data={"label": "drinking"})
    row = site.label_row(event)
    assert (row["label"], row["source"], row["drink_start_s"], row["drink_end_s"]) \
        == ("drinking", "review", 5.0, 17.0)
    (session,) = site.sessions()
    assert session["duration_s"] == 12.0 and "Model was right" in r.text

    # Removing the answer hands the event back to the model.
    r = admin.post(f"/events/{event}/unlabel", headers=htmx(admin))
    assert r.status_code == 200 and site.label_row(event) is None and len(site.sessions()) == 1


def test_review_keeps_a_matching_blind_label_blind(site, admin):
    event = site.add_event(T0, length=30, label="drinking", span=(5.0, 17.0))
    admin.post(f"/label/{event}", headers=htmx(admin),
               data={"label": "drinking", "drink_start_s": "6", "drink_end_s": "20"})
    before = dict(site.label_row(event))
    assert before["source"] == "blind"
    # Same value on a review page: nothing changes, not even the span or the time.
    for url, data in ((f"/events/{event}/label", {"label": "drinking"}),
                      ("/sessions/review", {"label": "drinking", "event_ids": str(event)})):
        assert admin.post(url, headers=htmx(admin), data=data).status_code == 200
        assert dict(site.label_row(event)) == before
    # A different value is a real correction made with the verdict in view.
    admin.post(f"/events/{event}/label", headers=htmx(admin), data={"label": "other"})
    row = site.label_row(event)
    assert (row["label"], row["source"], row["drink_start_s"]) == ("other", "review", None)
    # ...and from then on it cannot be passed off as blind again.
    r = admin.post(f"/label/{event}", data={"label": "drinking", "csrf_token": admin.csrf})
    assert r.status_code == 400
    assert site.label_row(event)["source"] == "review"
    assert "cannot be labelled blind" in admin.get(f"/label?event={event}").text


def test_session_quick_review(site, admin):
    a = site.add_event(T0, length=20, label="drinking")
    b = site.add_event(T0 + 40, length=20, label="drinking")        # same session (20 s pause)
    c = site.add_event(T0 + 900, length=20, label="drinking")
    from polo.web import labeling
    labeling.rebuild(site.conn)
    assert [s["n_events"] for s in site.sessions()] == [2, 1]
    page = admin.get("/sessions").text
    assert f'value="{a},{b}"' in page and "not checked" in page

    r = admin.post("/sessions/review", headers=htmx(admin),
                   data={"event_ids": f"{a},{b}", "label": "drinking"})
    assert r.status_code == 200 and "Confirmed by a person" in r.text
    assert [site.label_row(e)["source"] for e in (a, b)] == ["review", "review"]
    assert len(site.sessions()) == 2

    r = admin.post("/sessions/review", headers=htmx(admin),
                   data={"event_ids": str(c), "label": "no_cat"})
    assert r.status_code == 200 and "no longer counted as a drink" in r.text
    assert site.label_row(c)["label"] == "no_cat" and len(site.sessions()) == 1
    assert admin.get(f"/sessions/by-event/{c}").headers["location"] == f"/events/{c}"
    assert admin.get(f"/sessions/by-event/{b}").status_code == 200

    for bad in ("", "1;drop", "999"):
        assert admin.post("/sessions/review", headers=htmx(admin),
                          data={"event_ids": bad, "label": "drinking"}).status_code in (400, 422)


def test_events_whose_frames_were_deleted(site, admin):
    """Retention keeps an event's row but empties `frames` ('[]', n_frames kept)."""
    gone = site.add_event(T0, length=20, label="drinking")
    kept = site.add_event(T0 + 100, length=20, label=None)
    labelled = site.add_event(T0 + 200, length=20, label=None)
    admin.post(f"/label/{labelled}", headers=htmx(admin), data={"label": "other"})
    with site.conn:
        site.conn.execute("UPDATE events SET frames = '[]' WHERE id IN (?, ?)", (gone, labelled))

    # The event page says what happened instead of showing an empty player.
    page = admin.get(f"/events/{gone}").text
    assert "41 frames of this clip were deleted" in page and "data-player" not in page
    assert admin.get("/events").status_code == 200
    # It can still be corrected next to the verdict...
    assert admin.post(f"/events/{gone}/unlabel", headers=htmx(admin)).status_code == 200
    # ...but not labelled blind: there is nothing to look at.
    queue = admin.get("/label").text
    assert f'action="/label/{kept}"' in queue and "1 left to label" in queue
    r = admin.post(f"/label/{gone}", data={"label": "drinking", "csrf_token": admin.csrf})
    assert r.status_code == 400 and site.label_row(gone) is None
    reopened = admin.get(f"/label?event={gone}").text
    assert "have been deleted" in reopened and f'action="/label/{kept}"' in reopened
    # "Back" to a blind label whose frames are gone moves on as well; the label stays.
    back = admin.get(f"/label?event={labelled}").text
    assert "have been deleted" in back and f'action="/label/{kept}"' in back
    assert site.label_row(labelled)["source"] == "blind"
    admin.post(f"/label/{kept}", headers=htmx(admin), data={"label": "no_cat"})
    assert "Everything is labelled" in admin.get("/label").text


def test_events_filters(site, admin):
    drink = site.add_event(T0, label="drinking")
    sniff = site.add_event(T0 + 100, label="sniffing")
    waiting = site.add_event(T0 + 200, label=None)
    admin.post(f"/events/{sniff}/label", headers=htmx(admin), data={"label": "sniffing"})

    def shown(query):
        html = admin.get("/events" + query).text
        return {e for e in (drink, sniff, waiting) if f'id="event-{e}"' in html}

    assert shown("") == {drink, sniff, waiting}
    assert shown("?label=drinking") == {drink}
    assert shown("?label=pending") == {waiting}
    assert shown("?checked=yes") == {sniff}
    assert shown("?checked=no") == {drink, waiting}
    assert shown("?label=sniffing&checked=no") == set()
    assert shown("?label=nonsense&checked=maybe") == {drink, sniff, waiting}


# --- pages -----------------------------------------------------------------------

GET_PAGES = ["/", "/home/live", "/more", "/sessions", "/events", "/label", "/analytics",
             "/analytics?days=7", "/system", "/system/ollama", "/settings", "/account",
             "/admin/users", "/cats"]


def test_every_page_renders_with_an_empty_database(site, admin):
    for path in GET_PAGES:
        r = admin.get(path, headers={"accept": "text/html"})
        assert r.status_code == 200, f"{path}: {r.status_code}"
    assert "Waiting for Polo" in admin.get("/").text
    assert "No drinks recorded yet" in admin.get("/sessions").text
    assert "Nothing to label yet" in admin.get("/label").text
    assert "No data yet" in admin.get("/analytics").text
    assert "not reported yet" in admin.get("/system").text
    assert "Not reachable" in admin.get("/system/ollama").text


def test_every_page_renders_with_data(site, admin):
    now = time.time()
    for day in range(6, -1, -1):
        for i, hour in enumerate((1, 2, 3)):
            start = now - day * 86400 - hour * 3600
            site.add_event(start, label=("drinking", "sniffing", "other")[i], files=(day == 0))
    site.add_event(now - 300, label=None)
    from polo.web import labeling
    labeling.rebuild(site.conn)
    db.set_status(site.conn, "worker_last_run", str(now - 30))
    db.set_status(site.conn, "ollama_last_error", "ConnectError: refused")
    db.set_status(site.conn, "queue_pending", "1")
    db.set_status(site.conn, "something_new", "hello")
    beat = site.data / "heartbeat" / time.strftime("%Y-%m-%d", time.localtime(now - 120))
    beat.mkdir(parents=True)
    Image.new("RGB", (8, 6)).save(beat / (time.strftime("%H%M%S", time.localtime(now - 120)) + ".jpg"))
    for path in GET_PAGES + ["/events/1", "/sessions/by-event/1", "/events?label=pending"]:
        r = admin.get(path, headers={"accept": "text/html"})
        assert r.status_code == 200, f"{path}: {r.status_code}"
    home = admin.get("/").text
    assert "drinks today" in home or "drink today" in home
    system = admin.get("/system").text
    assert "/media/heartbeat/" in system and "ConnectError: refused" in system
    assert "something_new" in system
    assert admin.get("/events/999").status_code == 404
    assert admin.get("/sessions/by-event/999").status_code == 404


def test_pages_load_nothing_from_other_sites(site, admin):
    site.add_event(time.time() - 600)
    for path in GET_PAGES + ["/events/1"]:
        html = admin.get(path).text
        assert not re.search(r'(src|href|action)=["\'](https?:)?//', html), path
    html = site.client().get("/login").text
    assert not re.search(r'(src|href|action)=["\'](https?:)?//', html)
    r = admin.get("/")
    csp = r.headers["content-security-policy"]
    assert "default-src 'self'" in csp and "script-src 'self'" in csp
    assert r.headers["cache-control"] == "no-store"
    assert r.headers["x-frame-options"] == "DENY"


def test_reading_pages_does_not_write_to_the_database(site, admin):
    """The Pi runs from an SD card: looking at pages must not cost writes."""
    site.add_event(time.time() - 600, files=True)
    admin.get("/")
    watcher = db.connect(site.db_path)
    before = watcher.execute("PRAGMA data_version").fetchone()[0]
    for _ in range(3):
        for path in GET_PAGES + ["/events/1"]:
            assert admin.get(path).status_code == 200
    assert watcher.execute("PRAGMA data_version").fetchone()[0] == before
    # last_seen_ts is refreshed once it is a few minutes old, and then left alone.
    with site.conn:
        site.conn.execute("UPDATE auth_sessions SET last_seen_ts = last_seen_ts - ?",
                          (auth.TOUCH_EVERY_S + 1,))
    before = watcher.execute("PRAGMA data_version").fetchone()[0]
    admin.get("/")
    touched = watcher.execute("PRAGMA data_version").fetchone()[0]
    assert touched != before
    admin.get("/")
    admin.get("/sessions")
    assert watcher.execute("PRAGMA data_version").fetchone()[0] == touched
    watcher.close()


def test_settings(site, admin):
    a = site.add_event(T0, length=20, label="drinking")
    site.add_event(T0 + 50, length=20, label="drinking")      # 30 s after the first ends
    from polo.web import labeling
    labeling.rebuild(site.conn)
    assert len(site.sessions()) == 1
    good = {"cat_name": "  Miso ", "judge_model": "qwen3.5:2b", "judge_prompt": "",
            "judge_thinking": "1", "alert_low_pct": "40", "alert_gap_hours": "0",
            "session_gap_s": "10", "csrf_token": admin.csrf}
    r = admin.post("/settings", data=good)
    assert r.status_code == 303
    get = lambda key: db.get_setting(site.conn, key)
    # The cat's name is kept in the cats table now (see tests/test_cats.py).
    assert site.conn.execute("SELECT name FROM cats WHERE id = 1").fetchone()[0] == "Miso"
    assert (get("judge_model"), get("judge_thinking")) == ("qwen3.5:2b", "1")
    assert (get("alert_low_pct"), get("alert_gap_hours"), get("session_gap_s")) == ("40", "0", "10")
    assert len(site.sessions()) == 2                          # recounted with the new gap
    assert "Miso" in admin.get("/").text or "Miso" in admin.get("/sessions").text
    for field, value in (("alert_low_pct", "150"), ("session_gap_s", "abc"), ("cat_name", ""),
                         ("alert_gap_hours", "-3"), ("judge_model", "")):
        r = admin.post("/settings", data={**good, field: value})
        assert r.status_code == 400, field
    assert get("session_gap_s") == "10"
    assert a == 1


def test_settings_offers_the_judges_prompts(site, admin):
    judge = pytest.importorskip("polo.judge")
    prompt_id = next(iter(judge.PROMPTS))
    html = admin.get("/settings").text
    assert f'<option value="{prompt_id}"' in html and "<select" in html
    good = {"cat_name": "Polo", "judge_model": "qwen3.5:4b", "judge_thinking": "",
            "alert_low_pct": "50", "alert_gap_hours": "18", "session_gap_s": "60",
            "csrf_token": admin.csrf}
    assert admin.post("/settings", data={**good, "judge_prompt": "made-up"}).status_code == 400
    assert admin.post("/settings", data={**good, "judge_prompt": prompt_id}).status_code == 303
    assert db.get_setting(site.conn, "judge_prompt") == prompt_id
    assert db.get_setting(site.conn, "judge_thinking") == "0"
    assert f"prompt {prompt_id}" in admin.get("/system").text


def test_system_reads_the_workers_status_formats(site, admin):
    """polo.worker writes ISO times, "" for "no error", and plain integers."""
    from datetime import datetime
    now = time.time()
    iso = lambda ts: datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds")
    site.add_event(now - 900, label=None)
    site.add_event(now - 800, label=None)
    site.add_event(now - 700, label=None)
    for key, value in (("worker_last_run", iso(now - 20)), ("ollama_last_ok", iso(now - 3 * 3600)),
                       ("ollama_last_error", ""), ("queue_pending", "1"), ("queue_failed", "2"),
                       ("judge_last_latency_ms", "2500"), ("events_bytes", "1500000000"),
                       ("retention_last_run", "2026-12-07")):
        db.set_status(site.conn, key, value)
    html = admin.get("/system").text
    assert "Worker running" in html and "3 h ago" in html
    assert "Last error" not in html and "last attempt to reach the model failed" not in html
    assert "2.5 s" in html and "1.5 GB" in html
    # Three events have no verdict; the worker gave up on two, so one is waiting.
    assert "<b>1 event</b>" in html and "Given up on" in html and "2 events after repeated" in html
    assert "Worker's own count" not in html
    home = admin.get("/").text
    assert "1 event waiting" in home
    assert "retention_last_run" in html and "2026-12-07" in html
    db.set_status(site.conn, "ollama_last_error", "network: ConnectError: refused")
    db.set_status(site.conn, "worker_last_run", iso(now - 3600))
    html = admin.get("/system").text
    assert "network: ConnectError: refused" in html and "Worker quiet" in html
    assert "last attempt to reach the model failed" in html
    db.set_status(site.conn, "worker_last_run", "not a time")     # nonsense must not break the page
    db.set_status(site.conn, "queue_pending", "many")
    assert admin.get("/system").status_code == 200


# --- demo data ---------------------------------------------------------------------

def test_seed_fills_a_site_that_every_page_can_show(tmp_path, monkeypatch):
    from polo import seed
    monkeypatch.setattr(auth, "SCRYPT_N", 2 ** 8)
    data = tmp_path / "demo"
    quiet = lambda *a: None
    summary = seed.seed(data, data / "polo.db", days=2, admin=ADMIN, log=quiet)
    assert summary["events"] > 10 and summary["sessions"] > 2
    # It wrote inside its folder and nowhere else.
    assert {p.name for p in tmp_path.iterdir()} == {"demo"}
    assert {p.name for p in data.iterdir()} >= {"events", "heartbeat", "polo.db", seed.MARKER}

    conn = db.connect(data / "polo.db")
    event = conn.execute("SELECT path, frames, n_frames FROM events ORDER BY id LIMIT 1").fetchone()
    frames = json.loads(event["frames"])
    assert len(frames) == event["n_frames"] and frames[1]["t"] == 0.5
    assert all((data / event["path"] / f["file"]).is_file() for f in frames)
    assert conn.execute("SELECT COUNT(*) FROM judgments WHERE error IS NULL").fetchone()[0] > 10
    assert conn.execute("SELECT COUNT(*) FROM events e WHERE NOT EXISTS (SELECT 1 FROM "
                        "judgments j WHERE j.event_id = e.id AND j.error IS NULL)").fetchone()[0] == 3

    # A second run refuses; --force replaces demo data but never unmarked data.
    with pytest.raises(SystemExit, match="already holds"):
        seed.seed(data, data / "polo.db", days=1, log=quiet)
    assert conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == summary["events"]
    (data / seed.MARKER).unlink()
    with pytest.raises(SystemExit, match="looks like real data"):
        seed.seed(data, data / "polo.db", days=1, force=True, log=quiet)
    assert conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == summary["events"]
    (data / seed.MARKER).write_text("")
    # Two days, not one: just after midnight a single day holds no events yet, and the
    # pages below need at least one.
    again = seed.seed(data, data / "polo.db", days=2, force=True, log=quiet)
    assert conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == again["events"] > 0
    assert conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 1    # accounts are kept
    conn.close()

    app = create_app(db_path=data / "polo.db", data_dir=data, ollama_url="http://127.0.0.1:9")
    client = TestClient(app, follow_redirects=False)
    assert sign_in(client).status_code == 303
    for path in GET_PAGES + ["/events/1", "/events?label=pending"]:
        assert client.get(path, headers={"accept": "text/html"}).status_code == 200, path
    snapshot = re.search(r'src="(/media/events/[^"]+)"', client.get("/events").text).group(1)
    assert client.get(snapshot).headers["content-type"] == "image/jpeg"
    app.state.pool.close()


def test_seed_command_refuses_to_guess_where_to_write(monkeypatch, capsys):
    from polo import seed
    monkeypatch.delenv("POLO_DATA_DIR", raising=False)
    monkeypatch.delenv("POLO_DB", raising=False)
    assert seed.main([]) == 2
    assert "Refusing to guess" in capsys.readouterr().err
