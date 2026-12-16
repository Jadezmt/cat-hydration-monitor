"""Accounts, passwords, login sessions and login rate limiting.

Everything here takes a database connection and knows nothing about HTTP, so
it can be tested on its own. The website (polo/web) turns these into cookies
and pages.

Writes are kept rare on purpose (the Pi runs from an SD card): reading a
session writes nothing unless its "last seen" time is more than
TOUCH_EVERY_S old, and old rows are pruned only when somebody signs in.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets
import sqlite3
import time
from dataclasses import dataclass

# scrypt cost. N=2^14, r=8 needs 16 MB and roughly 0.1-0.2 s on a Pi 4.
SCRYPT_N = 2 ** 14
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_DKLEN = 32
SALT_BYTES = 16

MIN_PASSWORD = 8
MAX_PASSWORD = 256          # bounds the work an anonymous request can ask for
USERNAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{1,31}$")

SESSION_LIFETIME_S = 30 * 24 * 3600   # fixed: a session ends 30 days after sign-in
TOUCH_EVERY_S = 5 * 60                # how often last_seen_ts may be written

# Login rate limit: failures inside WINDOW_S, counted per username and per IP.
WINDOW_S = 15 * 60
MAX_FAILS_PER_USER = 5
MAX_FAILS_PER_IP = 20
ATTEMPTS_KEPT_S = 24 * 3600


class AuthError(ValueError):
    """A message that is safe to show to the person filling in the form."""


@dataclass(frozen=True)
class AuthSession:
    """A signed-in browser: the session row joined with its user."""

    token_hash: str
    user_id: int
    username: str
    is_admin: bool
    csrf_token: str
    created_ts: float
    expires_ts: float


@dataclass(frozen=True)
class LoginResult:
    ok: bool
    token: str | None = None      # the cookie value, only when ok
    reason: str = "ok"            # ok | invalid | locked
    retry_after_s: float = 0.0    # only when locked


# --- passwords ---------------------------------------------------------------

def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _scrypt(password: str, salt: bytes, n: int, r: int, p: int, dklen: int) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=dklen,
                          maxmem=64 * 1024 * 1024)


def hash_password(password: str) -> str:
    """Returns "scrypt$N$r$p$salt$hash" with a fresh random salt."""
    salt = secrets.token_bytes(SALT_BYTES)
    digest = _scrypt(password, salt, SCRYPT_N, SCRYPT_R, SCRYPT_P, SCRYPT_DKLEN)
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${_b64(salt)}${_b64(digest)}"


def verify_password(password: str, stored: str) -> bool:
    """Constant-time check of a password against a stored hash."""
    try:
        scheme, n, r, p, salt_b64, digest_b64 = stored.split("$")
        if scheme != "scrypt" or len(password) > MAX_PASSWORD:
            return False
        salt = base64.b64decode(salt_b64)
        expected = base64.b64decode(digest_b64)
        actual = _scrypt(password, salt, int(n), int(r), int(p), len(expected))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(actual, expected)


_dummy: str | None = None


def _dummy_hash() -> str:
    """A hash nobody's password matches, so that a login for an unknown user
    costs the same scrypt work as one for a real user."""
    global _dummy
    if _dummy is None:
        _dummy = hash_password(secrets.token_urlsafe(24))
    return _dummy


def check_username(username: str) -> str:
    username = (username or "").strip()
    if not USERNAME_RE.match(username):
        raise AuthError("Usernames are 2 to 32 letters, digits, dots, dashes or underscores.")
    return username


def check_password(password: str) -> str:
    if len(password or "") < MIN_PASSWORD:
        raise AuthError(f"Use a password of at least {MIN_PASSWORD} characters.")
    if len(password) > MAX_PASSWORD:
        raise AuthError(f"Passwords can be at most {MAX_PASSWORD} characters.")
    return password


# --- users -------------------------------------------------------------------

def user_count(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]


def list_users(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute(
        """SELECT u.id, u.username, u.is_admin, u.created_ts, u.last_login_ts,
                  (SELECT COUNT(*) FROM auth_sessions s
                   WHERE s.user_id = u.id AND s.expires_ts > ?) AS n_sessions
           FROM users u ORDER BY u.username COLLATE NOCASE""", (time.time(),)).fetchall()


def get_user(conn: sqlite3.Connection, user_id: int) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()


def create_user(conn: sqlite3.Connection, username: str, password: str,
                is_admin: bool = False) -> int:
    username = check_username(username)
    password_hash = hash_password(check_password(password))
    try:
        with conn:
            cur = conn.execute(
                "INSERT INTO users(username, password_hash, is_admin, created_ts) VALUES(?,?,?,?)",
                (username, password_hash, int(is_admin), time.time()))
    except sqlite3.IntegrityError:
        raise AuthError("That username is already taken.") from None
    return cur.lastrowid


def create_first_admin(conn: sqlite3.Connection, username: str, password: str) -> int:
    """Creates the admin account, but only while there are no users at all.

    The check and the insert share one write transaction, so two setup forms
    submitted at the same moment cannot both win.
    """
    username = check_username(username)
    password_hash = hash_password(check_password(password))
    conn.execute("BEGIN IMMEDIATE")
    try:
        if conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]:
            raise AuthError("This site has already been set up.")
        cur = conn.execute(
            "INSERT INTO users(username, password_hash, is_admin, created_ts) VALUES(?,?,1,?)",
            (username, password_hash, time.time()))
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    return cur.lastrowid


def set_password(conn: sqlite3.Connection, user_id: int, password: str,
                 keep_token_hash: str | None = None) -> None:
    """Changes a password and signs the user out everywhere, except for the
    one session named by keep_token_hash (the browser making the change)."""
    password_hash = hash_password(check_password(password))
    with conn:
        conn.execute("UPDATE users SET password_hash = ? WHERE id = ?", (password_hash, user_id))
        conn.execute("DELETE FROM auth_sessions WHERE user_id = ? AND token_hash IS NOT ?",
                     (user_id, keep_token_hash))


def delete_user(conn: sqlite3.Connection, user_id: int, acting_user_id: int) -> None:
    if user_id == acting_user_id:
        raise AuthError("You cannot remove your own account.")
    user = get_user(conn, user_id)
    if user is None:
        raise AuthError("That user no longer exists.")
    if user["is_admin"] and conn.execute(
            "SELECT COUNT(*) FROM users WHERE is_admin = 1").fetchone()[0] <= 1:
        raise AuthError("The last admin cannot be removed.")
    with conn:
        conn.execute("DELETE FROM users WHERE id = ?", (user_id,))  # sessions cascade


# --- sessions ----------------------------------------------------------------

def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_session(conn: sqlite3.Connection, user_id: int, ip: str | None = None,
                   user_agent: str | None = None, now: float | None = None) -> str:
    """Stores a new session and returns the token to put in the cookie.
    Only the token's SHA-256 is stored, so a copy of the database cannot be
    replayed as a login."""
    now = time.time() if now is None else now
    token = secrets.token_urlsafe(32)
    with conn:
        conn.execute(
            "INSERT INTO auth_sessions(token_hash, user_id, csrf_token, created_ts, expires_ts, "
            "last_seen_ts, user_agent, ip) VALUES(?,?,?,?,?,?,?,?)",
            (hash_token(token), user_id, secrets.token_urlsafe(32), now,
             now + SESSION_LIFETIME_S, now, (user_agent or "")[:200], ip))
    return token


def session_for_token(conn: sqlite3.Connection, token: str | None,
                      now: float | None = None) -> AuthSession | None:
    """The live session for a cookie value, or None.

    Read-only except that last_seen_ts is refreshed when it is more than
    TOUCH_EVERY_S old."""
    if not token:
        return None
    now = time.time() if now is None else now
    row = conn.execute(
        """SELECT s.token_hash, s.user_id, s.csrf_token, s.created_ts, s.expires_ts,
                  s.last_seen_ts, u.username, u.is_admin
           FROM auth_sessions s JOIN users u ON u.id = s.user_id
           WHERE s.token_hash = ?""", (hash_token(token),)).fetchone()
    if row is None or row["expires_ts"] <= now:
        return None
    if now - row["last_seen_ts"] >= TOUCH_EVERY_S:
        with conn:
            conn.execute("UPDATE auth_sessions SET last_seen_ts = ? WHERE token_hash = ?",
                         (now, row["token_hash"]))
    return AuthSession(token_hash=row["token_hash"], user_id=row["user_id"],
                       username=row["username"], is_admin=bool(row["is_admin"]),
                       csrf_token=row["csrf_token"], created_ts=row["created_ts"],
                       expires_ts=row["expires_ts"])


def revoke_session(conn: sqlite3.Connection, token_hash: str) -> None:
    with conn:
        conn.execute("DELETE FROM auth_sessions WHERE token_hash = ?", (token_hash,))


def revoke_all(conn: sqlite3.Connection, user_id: int) -> int:
    """Signs the user out everywhere. Returns how many sessions ended."""
    with conn:
        return conn.execute("DELETE FROM auth_sessions WHERE user_id = ?", (user_id,)).rowcount


def list_sessions(conn: sqlite3.Connection, user_id: int,
                  now: float | None = None) -> list[sqlite3.Row]:
    now = time.time() if now is None else now
    return conn.execute(
        "SELECT token_hash, created_ts, last_seen_ts, expires_ts, user_agent, ip "
        "FROM auth_sessions WHERE user_id = ? AND expires_ts > ? ORDER BY last_seen_ts DESC",
        (user_id, now)).fetchall()


def prune(conn: sqlite3.Connection, now: float | None = None) -> None:
    """Drops expired sessions and old login attempts. Called on sign-in, which
    is rare, rather than on a timer or on every request."""
    now = time.time() if now is None else now
    with conn:
        conn.execute("DELETE FROM auth_sessions WHERE expires_ts <= ?", (now,))
        conn.execute("DELETE FROM login_attempts WHERE ts < ?", (now - ATTEMPTS_KEPT_S,))


# --- login -------------------------------------------------------------------

def lock_remaining(conn: sqlite3.Connection, username: str, ip: str | None,
                   now: float | None = None) -> float:
    """Seconds until this username / address may try again; 0 when not locked.

    The username is counted whether or not such a user exists, so the lock
    reveals nothing about which names are real."""
    now = time.time() if now is None else now
    since = now - WINDOW_S
    last_ok = conn.execute(
        "SELECT MAX(ts) FROM login_attempts WHERE username = ? COLLATE NOCASE AND success = 1",
        (username,)).fetchone()[0]
    fails = [r[0] for r in conn.execute(
        "SELECT ts FROM login_attempts WHERE username = ? COLLATE NOCASE AND success = 0 "
        "AND ts > ? ORDER BY ts DESC LIMIT ?",
        (username, max(since, last_ok or 0.0), MAX_FAILS_PER_USER))]
    wait = 0.0
    if len(fails) >= MAX_FAILS_PER_USER:
        wait = fails[-1] + WINDOW_S - now
    if ip:
        ip_fails = [r[0] for r in conn.execute(
            "SELECT ts FROM login_attempts WHERE ip = ? AND success = 0 AND ts > ? "
            "ORDER BY ts DESC LIMIT ?", (ip, since, MAX_FAILS_PER_IP))]
        if len(ip_fails) >= MAX_FAILS_PER_IP:
            wait = max(wait, ip_fails[-1] + WINDOW_S - now)
    return max(wait, 0.0)


def login(conn: sqlite3.Connection, username: str, password: str, ip: str | None = None,
          user_agent: str | None = None, now: float | None = None) -> LoginResult:
    """Checks a username and password and, when they match, opens a session.

    An unknown user and a wrong password are indistinguishable: same result,
    same scrypt work. While locked, attempts are refused without being
    recorded, so hammering the form neither extends the lock nor keeps
    writing to the SD card.
    """
    now = time.time() if now is None else now
    username = (username or "").strip()[:64]
    password = password or ""
    wait = lock_remaining(conn, username, ip, now)
    if wait > 0:
        return LoginResult(False, reason="locked", retry_after_s=wait)

    user = conn.execute("SELECT id, password_hash FROM users WHERE username = ?",
                        (username,)).fetchone()
    matches = verify_password(password, user["password_hash"] if user else _dummy_hash())
    ok = bool(user) and matches
    with conn:
        conn.execute("INSERT INTO login_attempts(username, ip, ts, success) VALUES(?,?,?,?)",
                     (username, ip, now, int(ok)))
        if ok:
            conn.execute("UPDATE users SET last_login_ts = ? WHERE id = ?", (now, user["id"]))
    if not ok:
        return LoginResult(False, reason="invalid")
    prune(conn, now)
    return LoginResult(True, token=create_session(conn, user["id"], ip, user_agent, now))
