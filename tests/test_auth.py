"""Tests for polo.auth: password hashing, sessions, and the login rate limit."""

import sqlite3

import pytest

from polo import auth, db

NOW = 1_800_000_000.0


@pytest.fixture(autouse=True)
def cheap_scrypt(monkeypatch):
    # The real cost (N=2^14) is checked once below; everything else uses a
    # small N so the suite stays fast. verify_password reads N from the hash.
    monkeypatch.setattr(auth, "SCRYPT_N", 2 ** 8)
    monkeypatch.setattr(auth, "_dummy", None)


@pytest.fixture
def conn():
    c = db.connect(":memory:")
    yield c
    c.close()


@pytest.fixture
def user(conn):
    return auth.create_user(conn, "jade", "correct horse", is_admin=True)


# --- passwords ---------------------------------------------------------------

def test_hash_roundtrip_and_format():
    stored = auth.hash_password("correct horse")
    scheme, n, r, p, salt, digest = stored.split("$")
    assert (scheme, int(r), int(p)) == ("scrypt", 8, 1)
    assert "correct horse" not in stored
    assert auth.verify_password("correct horse", stored)
    assert not auth.verify_password("correct horsf", stored)
    assert not auth.verify_password("", stored)


def test_production_cost_is_used_by_default(monkeypatch):
    monkeypatch.undo()
    assert auth.hash_password("x" * 8).startswith("scrypt$16384$8$1$")


def test_each_hash_has_its_own_salt():
    a, b = auth.hash_password("same password"), auth.hash_password("same password")
    assert a != b
    assert a.split("$")[4] != b.split("$")[4]
    assert auth.verify_password("same password", a) and auth.verify_password("same password", b)


def test_comparison_is_constant_time(monkeypatch):
    calls = []
    real = auth.hmac.compare_digest
    monkeypatch.setattr(auth.hmac, "compare_digest", lambda a, b: calls.append(1) or real(a, b))
    stored = auth.hash_password("correct horse")
    auth.verify_password("wrong", stored)
    assert calls, "verify_password must compare with hmac.compare_digest"


@pytest.mark.parametrize("stored", ["", "plain", "scrypt$1$2", "md5$1$1$1$AAAA$AAAA",
                                    "scrypt$x$8$1$AAAA$AAAA", "scrypt$256$8$1$!!$!!"])
def test_malformed_hash_never_verifies(stored):
    assert not auth.verify_password("anything", stored)


def test_overlong_password_is_rejected_without_hashing():
    stored = auth.hash_password("short enough")
    assert not auth.verify_password("x" * (auth.MAX_PASSWORD + 1), stored)
    with pytest.raises(auth.AuthError):
        auth.check_password("x" * (auth.MAX_PASSWORD + 1))


# --- users -------------------------------------------------------------------

def test_user_rules(conn, user):
    with pytest.raises(auth.AuthError):
        auth.create_user(conn, "JADE", "another password")     # names ignore case
    with pytest.raises(auth.AuthError):
        auth.create_user(conn, "sam", "short")
    with pytest.raises(auth.AuthError):
        auth.create_user(conn, "bad name!", "long enough password")
    stored = conn.execute("SELECT password_hash FROM users WHERE id = ?", (user,)).fetchone()[0]
    assert stored.startswith("scrypt$") and "correct horse" not in stored


def test_first_admin_only_on_an_empty_site(conn):
    first = auth.create_first_admin(conn, "jade", "correct horse")
    assert auth.get_user(conn, first)["is_admin"] == 1
    with pytest.raises(auth.AuthError):
        auth.create_first_admin(conn, "mallory", "another password")
    assert auth.user_count(conn) == 1


def test_delete_user_guards(conn, user):
    other = auth.create_user(conn, "sam", "long enough password")
    with pytest.raises(auth.AuthError):
        auth.delete_user(conn, user, acting_user_id=user)       # not yourself
    second_admin = auth.create_user(conn, "kim", "long enough password", is_admin=True)
    auth.delete_user(conn, second_admin, acting_user_id=user)
    token = auth.create_session(conn, other)
    auth.delete_user(conn, other, acting_user_id=user)
    assert auth.session_for_token(conn, token) is None          # sessions go with the user
    conn.execute("UPDATE users SET is_admin = 0 WHERE id = ?", (user,))
    lone = auth.create_user(conn, "root", "long enough password", is_admin=True)
    with pytest.raises(auth.AuthError):
        auth.delete_user(conn, lone, acting_user_id=user)       # not the last admin


# --- sessions ----------------------------------------------------------------

def test_session_roundtrip_stores_only_a_hash(conn, user):
    token = auth.create_session(conn, user, ip="10.0.0.2", user_agent="pytest", now=NOW)
    row = conn.execute("SELECT * FROM auth_sessions").fetchone()
    assert token not in tuple(str(v) for v in row)
    assert row["token_hash"] == auth.hash_token(token)
    session = auth.session_for_token(conn, token, now=NOW + 10)
    assert (session.user_id, session.username, session.is_admin) == (user, "jade", True)
    assert session.csrf_token and session.csrf_token != token
    assert auth.session_for_token(conn, token + "x", now=NOW) is None
    assert auth.session_for_token(conn, "", now=NOW) is None
    assert auth.session_for_token(conn, None, now=NOW) is None


def test_session_expires(conn, user):
    token = auth.create_session(conn, user, now=NOW)
    assert auth.session_for_token(conn, token, now=NOW + auth.SESSION_LIFETIME_S - 1)
    assert auth.session_for_token(conn, token, now=NOW + auth.SESSION_LIFETIME_S) is None


def test_revoke_one_and_all(conn, user):
    a = auth.create_session(conn, user, now=NOW)
    b = auth.create_session(conn, user, now=NOW)
    auth.revoke_session(conn, auth.hash_token(a))
    assert auth.session_for_token(conn, a, now=NOW) is None
    assert auth.session_for_token(conn, b, now=NOW) is not None
    c = auth.create_session(conn, user, now=NOW)
    assert auth.revoke_all(conn, user) == 2
    assert auth.session_for_token(conn, b, now=NOW) is None
    assert auth.session_for_token(conn, c, now=NOW) is None


def test_password_change_signs_out_other_devices(conn, user):
    here = auth.create_session(conn, user, now=NOW)
    there = auth.create_session(conn, user, now=NOW)
    auth.set_password(conn, user, "a brand new password", keep_token_hash=auth.hash_token(here))
    assert auth.session_for_token(conn, here, now=NOW) is not None
    assert auth.session_for_token(conn, there, now=NOW) is None
    assert auth.login(conn, "jade", "correct horse", now=NOW).reason == "invalid"
    assert auth.login(conn, "jade", "a brand new password", now=NOW).ok
    auth.set_password(conn, user, "yet another password")         # an admin reset: everyone out
    assert conn.execute("SELECT COUNT(*) FROM auth_sessions").fetchone()[0] == 0


def test_last_seen_is_written_at_most_every_few_minutes(conn, user):
    token = auth.create_session(conn, user, now=NOW)

    def last_seen():
        return conn.execute("SELECT last_seen_ts FROM auth_sessions").fetchone()[0]

    before = conn.total_changes
    for dt in (1, 60, auth.TOUCH_EVERY_S - 1):
        auth.session_for_token(conn, token, now=NOW + dt)
    assert conn.total_changes == before, "reading a fresh session must not write"
    assert last_seen() == NOW
    auth.session_for_token(conn, token, now=NOW + auth.TOUCH_EVERY_S)
    assert last_seen() == NOW + auth.TOUCH_EVERY_S
    assert conn.total_changes == before + 1


def test_prune_drops_expired_sessions_and_old_attempts(conn, user):
    old = auth.create_session(conn, user, now=NOW - auth.SESSION_LIFETIME_S - 5)
    live = auth.create_session(conn, user, now=NOW)
    conn.execute("INSERT INTO login_attempts(username, ip, ts, success) VALUES('a', NULL, ?, 0)",
                 (NOW - auth.ATTEMPTS_KEPT_S - 1,))
    conn.execute("INSERT INTO login_attempts(username, ip, ts, success) VALUES('a', NULL, ?, 0)",
                 (NOW - 10,))
    auth.prune(conn, now=NOW)
    hashes = {r[0] for r in conn.execute("SELECT token_hash FROM auth_sessions")}
    assert hashes == {auth.hash_token(live)} and auth.hash_token(old) not in hashes
    assert conn.execute("SELECT COUNT(*) FROM login_attempts").fetchone()[0] == 1


# --- login and its rate limit ------------------------------------------------

def test_login_success_and_failure(conn, user):
    good = auth.login(conn, "jade", "correct horse", ip="10.0.0.2", now=NOW)
    assert good.ok and auth.session_for_token(conn, good.token, now=NOW).user_id == user
    assert auth.get_user(conn, user)["last_login_ts"] == NOW
    assert auth.login(conn, "Jade", "correct horse", now=NOW).ok      # names ignore case


def test_unknown_user_and_wrong_password_look_the_same(conn, user, monkeypatch):
    work = []
    real = auth._scrypt
    monkeypatch.setattr(auth, "_scrypt", lambda *a: work.append(a[2:]) or real(*a))
    wrong = auth.login(conn, "jade", "wrong password", now=NOW)
    unknown = auth.login(conn, "nobody", "wrong password", now=NOW)
    assert wrong == unknown == auth.LoginResult(False, None, "invalid", 0.0)
    # Both paths did the same scrypt work (the dummy hash is built once, first).
    assert work[0] == work[-1] and len(work) == 3
    rows = conn.execute("SELECT username, success FROM login_attempts ORDER BY id").fetchall()
    assert [tuple(r) for r in rows] == [("jade", 0), ("nobody", 0)]


@pytest.mark.parametrize("name", ["jade", "nobody"])
def test_lock_after_repeated_failures_for_real_and_unknown_names_alike(conn, user, name):
    for i in range(auth.MAX_FAILS_PER_USER):
        assert auth.login(conn, name, "wrong", now=NOW + i).reason == "invalid"
    locked = auth.login(conn, name, "correct horse", now=NOW + 10)
    assert locked.reason == "locked" and not locked.ok
    assert locked.retry_after_s == pytest.approx(auth.WINDOW_S - 10)
    # Refused attempts are not recorded: no extra writes, no ever-growing lock.
    for i in range(20):
        auth.login(conn, name, "wrong", now=NOW + 20 + i)
    assert conn.execute("SELECT COUNT(*) FROM login_attempts").fetchone()[0] \
        == auth.MAX_FAILS_PER_USER
    # Once the oldest failure leaves the window the name can try again.
    after = auth.login(conn, name, "correct horse", now=NOW + auth.WINDOW_S + 1)
    assert after.reason == ("ok" if name == "jade" else "invalid")


def test_success_clears_the_count(conn, user):
    for i in range(auth.MAX_FAILS_PER_USER - 1):
        auth.login(conn, "jade", "wrong", now=NOW + i)
    assert auth.login(conn, "jade", "correct horse", now=NOW + 10).ok
    for i in range(auth.MAX_FAILS_PER_USER - 1):
        assert auth.login(conn, "jade", "wrong", now=NOW + 20 + i).reason == "invalid"
    assert auth.login(conn, "jade", "correct horse", now=NOW + 40).ok


def test_one_address_cannot_try_many_names(conn, user):
    for i in range(auth.MAX_FAILS_PER_IP):
        assert auth.login(conn, f"name{i}", "wrong", ip="10.0.0.9", now=NOW + i).reason == "invalid"
    assert auth.login(conn, "jade", "correct horse", ip="10.0.0.9", now=NOW + 30).reason == "locked"
    assert auth.login(conn, "jade", "correct horse", ip="10.0.0.3", now=NOW + 30).ok


def test_schema_has_what_auth_needs():
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    db.migrate(c)
    columns = {r["name"] for r in c.execute("PRAGMA table_info(auth_sessions)")}
    assert {"token_hash", "csrf_token", "expires_ts", "last_seen_ts"} <= columns
