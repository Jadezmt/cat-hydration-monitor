"""Setup, sign-in, sign-out, the account page and user administration."""

from __future__ import annotations

import sqlite3
import time

from fastapi import APIRouter, Depends, Form, HTTPException, Request
from fastapi.responses import RedirectResponse

from .. import auth
from . import deps
from .deps import Page, admin_page, get_conn, page, templates

# Reachable without a session. Everything here must check the pre-login CSRF
# token itself.
public = APIRouter()
# Needs a session (and, through require_user, a CSRF token on every POST).
private = APIRouter(dependencies=[Depends(deps.require_user)])

NOTICES = {
    "password": "Your password was changed. Other devices were signed out.",
    "added": "The account was created.",
    "removed": "The account was removed.",
    "reset": "The password was reset and that user was signed out everywhere.",
}


def _safe_next(target: str | None) -> str:
    """Only local paths, so the login form cannot bounce people to another site."""
    if target and target.startswith("/") and not target.startswith(("//", "/\\")) \
            and "\n" not in target and "\r" not in target:
        return target
    return "/"


def _start_session(request: Request, response, token: str) -> None:
    response.set_cookie(deps.SESSION_COOKIE, token, max_age=auth.SESSION_LIFETIME_S,
                        httponly=True, samesite="lax", path="/", secure=deps.is_https(request))
    response.delete_cookie(deps.PRE_COOKIE, path="/")


def _public_form(request: Request, name: str, status_code: int = 200, **context):
    token = deps.pre_csrf_token(request)
    response = templates.TemplateResponse(request, name, {**context, "csrf": token},
                                          status_code=status_code)
    response.set_cookie(deps.PRE_COOKIE, token, httponly=True, samesite="lax", path="/",
                        max_age=3600, secure=deps.is_https(request))
    return response


# --- first run ---------------------------------------------------------------

@public.get("/setup")
def setup_form(request: Request, conn: sqlite3.Connection = Depends(get_conn)):
    if auth.user_count(conn):
        return RedirectResponse("/login", 303)
    return _public_form(request, "setup.html")


@public.post("/setup")
def setup(request: Request, conn: sqlite3.Connection = Depends(get_conn),
          username: str = Form(""), password: str = Form(""), confirm: str = Form(""),
          csrf_token: str = Form("")):
    if auth.user_count(conn):
        return RedirectResponse("/login", 303)
    if not deps.pre_csrf_ok(request, csrf_token):
        return _public_form(request, "setup.html", 403, username=username,
                            error="This form has expired. Please try again.")
    try:
        if password != confirm:
            raise auth.AuthError("The two passwords are not the same.")
        user_id = auth.create_first_admin(conn, username, password)
    except auth.AuthError as e:
        return _public_form(request, "setup.html", 400, username=username, error=str(e))
    token = auth.create_session(conn, user_id, deps.client_ip(request),
                                request.headers.get("user-agent"))
    response = RedirectResponse("/", 303)
    _start_session(request, response, token)
    return response


# --- sign in and out ---------------------------------------------------------

@public.get("/login")
def login_form(request: Request, conn: sqlite3.Connection = Depends(get_conn), next: str = "/"):
    if auth.user_count(conn) == 0:
        return RedirectResponse("/setup", 303)
    if auth.session_for_token(conn, request.cookies.get(deps.SESSION_COOKIE)):
        return RedirectResponse(_safe_next(next), 303)
    return _public_form(request, "login.html", next=_safe_next(next))


@public.post("/login")
def login(request: Request, conn: sqlite3.Connection = Depends(get_conn),
          username: str = Form(""), password: str = Form(""), next: str = Form("/"),
          csrf_token: str = Form("")):
    if auth.user_count(conn) == 0:
        return RedirectResponse("/setup", 303)
    next = _safe_next(next)
    if not deps.pre_csrf_ok(request, csrf_token):
        return _public_form(request, "login.html", 403, username=username, next=next,
                            error="This form has expired. Please try again.")
    result = auth.login(conn, username, password, deps.client_ip(request),
                        request.headers.get("user-agent"))
    if result.ok:
        response = RedirectResponse(next, 303)
        _start_session(request, response, result.token)
        return response
    if result.reason == "locked":
        minutes = max(int(result.retry_after_s // 60) + 1, 1)
        return _public_form(
            request, "login.html", 429, username=username, next=next,
            error=f"Too many attempts. Try again in {minutes} "
                  f"minute{'s' if minutes != 1 else ''}.")
    # The same words whether the user is unknown or the password is wrong.
    return _public_form(request, "login.html", 401, username=username, next=next,
                        error="That username and password do not match.")


def _signed_out() -> RedirectResponse:
    response = RedirectResponse("/login", 303)
    response.delete_cookie(deps.SESSION_COOKIE, path="/")
    return response


@private.post("/logout")
def logout(p: Page = Depends(page)):
    auth.revoke_session(p.conn, p.user.token_hash)
    return _signed_out()


@private.post("/logout-all")
def logout_all(p: Page = Depends(page)):
    auth.revoke_all(p.conn, p.user.user_id)
    return _signed_out()


# --- account -----------------------------------------------------------------

def _device(user_agent: str | None) -> str:
    ua = user_agent or ""
    system = next((name for key, name in (
        ("iPhone", "iPhone"), ("iPad", "iPad"), ("Android", "Android"), ("Mac OS X", "Mac"),
        ("Windows", "Windows PC"), ("Linux", "Linux")) if key in ua), "Unknown device")
    browser = next((name for key, name in (
        ("Edg/", "Edge"), ("Firefox/", "Firefox"), ("Chrome/", "Chrome"),
        ("Safari/", "Safari")) if key in ua), "")
    return f"{browser} on {system}" if browser else system


def _account(p: Page, status_code: int = 200, **context):
    devices = [{"name": _device(s["user_agent"]), "ip": s["ip"], "last_seen_ts": s["last_seen_ts"],
                "created_ts": s["created_ts"], "current": s["token_hash"] == p.user.token_hash}
               for s in auth.list_sessions(p.conn, p.user.user_id)]
    return p.render("account.html", status_code, devices=devices, now=time.time(),
                    notice=NOTICES.get(p.request.query_params.get("ok", "")), **context)


@private.get("/account")
def account(p: Page = Depends(page)):
    return _account(p)


@private.post("/account/password")
def change_password(p: Page = Depends(page), current: str = Form(""), password: str = Form(""),
                    confirm: str = Form("")):
    ip = deps.client_ip(p.request)
    # The current-password check shares the login rate limit, so a borrowed
    # session cannot be used to guess the password without bound.
    if auth.lock_remaining(p.conn, p.user.username, ip) > 0:
        return _account(p, 429, error="Too many attempts. Try again in a few minutes.")
    user = auth.get_user(p.conn, p.user.user_id)
    if not auth.verify_password(current, user["password_hash"]):
        with p.conn:
            p.conn.execute("INSERT INTO login_attempts(username, ip, ts, success) VALUES(?,?,?,0)",
                           (p.user.username, ip, time.time()))
        return _account(p, 400, error="Your current password is not right.")
    try:
        if password != confirm:
            raise auth.AuthError("The two new passwords are not the same.")
        auth.set_password(p.conn, p.user.user_id, password, keep_token_hash=p.user.token_hash)
    except auth.AuthError as e:
        return _account(p, 400, error=str(e))
    return RedirectResponse("/account?ok=password", 303)


# --- user administration -----------------------------------------------------

def _users(p: Page, status_code: int = 200, **context):
    return p.render("users.html", status_code, users=auth.list_users(p.conn), now=time.time(),
                    notice=NOTICES.get(p.request.query_params.get("ok", "")), **context)


@private.get("/admin/users")
def users(p: Page = Depends(admin_page)):
    return _users(p)


@private.post("/admin/users")
def add_user(p: Page = Depends(admin_page), username: str = Form(""), password: str = Form(""),
             is_admin: str = Form("")):
    try:
        auth.create_user(p.conn, username, password, is_admin=bool(is_admin))
    except auth.AuthError as e:
        return _users(p, 400, error=str(e), new_username=username)
    return RedirectResponse("/admin/users?ok=added", 303)


@private.post("/admin/users/{user_id}/delete")
def remove_user(user_id: int, p: Page = Depends(admin_page)):
    try:
        auth.delete_user(p.conn, user_id, acting_user_id=p.user.user_id)
    except auth.AuthError as e:
        return _users(p, 400, error=str(e))
    return RedirectResponse("/admin/users?ok=removed", 303)


@private.post("/admin/users/{user_id}/password")
def reset_password(user_id: int, p: Page = Depends(admin_page), password: str = Form("")):
    if auth.get_user(p.conn, user_id) is None:
        raise HTTPException(404, "That user no longer exists.")
    try:
        # Resetting your own password here keeps this browser signed in.
        keep = p.user.token_hash if user_id == p.user.user_id else None
        auth.set_password(p.conn, user_id, password, keep_token_hash=keep)
    except auth.AuthError as e:
        return _users(p, 400, error=str(e))
    return RedirectResponse("/admin/users?ok=reset", 303)
