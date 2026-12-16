"""Tests for polo.notify: the delivery settings, quiet hours, and sending
mail. Nothing here touches the network: the SMTP connection is replaced by a
fake, and a test that forgets to do so fails."""

import smtplib
from datetime import datetime

import pytest

from polo import db, notify

PASSWORD = "hunter2-app-password"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a test tried to reach the network")
    monkeypatch.setattr(notify, "_smtp", refuse)


@pytest.fixture
def conn(tmp_path):
    c = db.connect(tmp_path / "polo.db")
    yield c
    c.close()


def config(**changes) -> notify.Config:
    base = dict(email_host="smtp.example.com", email_port=587, email_user="polo@example.com", email_password=PASSWORD,
                email_to="owner@example.com, vet@example.com")
    base.update(changes)
    return notify.Config(**base)


class FakeSMTP:
    """Stands in for smtplib.SMTP; records what was done, in order."""

    def __init__(self, starttls=True, login_error=None, send_error=None):
        self.offers_starttls = starttls
        self.login_error = login_error
        self.send_error = send_error
        self.log = []
        self.messages = []

    def __call__(self, host, port):          # used as notify._smtp
        self.log.append(("connect", host, port))
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.log.append(("quit",))

    def ehlo(self):
        self.log.append(("ehlo",))

    def has_extn(self, name):
        return name == "starttls" and self.offers_starttls

    def starttls(self, context=None):
        assert context is not None
        self.log.append(("starttls",))

    def login(self, user, password):
        self.log.append(("login", user, password))
        if self.login_error:
            raise self.login_error

    def send_message(self, msg, from_addr=None, to_addrs=None):
        self.log.append(("send", from_addr, tuple(to_addrs)))
        if self.send_error:
            raise self.send_error
        self.messages.append(msg)
        return {}

    def steps(self):
        return [entry[0] for entry in self.log]


# --- settings ----------------------------------------------------------------

def test_by_default_nothing_is_set_up_and_the_night_is_quiet(conn):
    cfg = notify.load(conn)
    assert not cfg.ready
    assert cfg.quiet == (22 * 60, 7 * 60)
    assert cfg.urgent_through is True
    assert notify.send(cfg, "T", "B") == "email is not set up"


def test_load_reads_the_settings_and_email_needs_all_of_them(conn):
    notify.save(conn, {"notify_email_host": "smtp.example.com"})
    assert not notify.load(conn).ready                   # no recipient yet
    notify.save(conn, {"notify_email_to": "owner@example.com", "notify_email_user": "polo"})
    assert not notify.load(conn).ready                   # no sender: the user is not an address
    notify.save(conn, {"notify_email_user": "polo@example.com", "notify_quiet_hours": "",
                       "notify_site_url": "http://pi.local:8000/", "notify_email_port": "465",
                       "notify_email_password": PASSWORD + " "})
    cfg = notify.load(conn)
    assert cfg.ready and cfg.sender == "polo@example.com" and cfg.email_port == 465
    assert cfg.email_password == PASSWORD + " "          # kept exactly as typed
    assert cfg.quiet is None
    assert cfg.site_url == "http://pi.local:8000"
    notify.save(conn, {"notify_email_from": "bowl@example.com"})
    assert notify.load(conn).sender == "bowl@example.com"


def test_save_writes_only_what_changed(conn):
    assert notify.save(conn, {"notify_email_to": "a@example.com"}) == ["notify_email_to"]
    before = conn.total_changes
    assert notify.save(conn, {"notify_email_to": "a@example.com"}) == []
    assert conn.total_changes == before
    with pytest.raises(KeyError):
        notify.save(conn, {"judge_model": "x"})


def test_the_password_is_not_in_repr_and_is_scrubbed_from_texts():
    cfg = config()
    assert PASSWORD not in repr(cfg)
    assert notify.scrub(f"535 bad\npassword {PASSWORD}", cfg) == "535 bad password •••"
    assert len(notify.scrub("x" * 1000, cfg)) == notify.MAX_ERROR


@pytest.mark.parametrize("text, expected", [
    ("22:00-07:00", (1320, 420)), ("7:30-9:05", (450, 545)), ("", None), ("22:00", None),
    ("22:00-22:00", None), ("25:00-07:00", None), ("nonsense", None), (None, None)])
def test_parse_quiet(text, expected):
    assert notify.parse_quiet(text) == expected


def test_quiet_span_across_midnight():
    span = (22 * 60, 7 * 60)
    at = lambda h, m=0: datetime(2026, 12, 9, h, m).timestamp()
    assert notify.in_span(span, at(23)) and notify.in_span(span, at(3)) and notify.in_span(span, at(6, 59))
    assert not notify.in_span(span, at(7)) and not notify.in_span(span, at(21, 59))
    assert not notify.in_span(None, at(3))
    assert notify.in_span((9 * 60, 17 * 60), at(12)) and not notify.in_span((9 * 60, 17 * 60), at(8))
    assert notify.span_end(span, at(23)) == datetime(2026, 12, 10, 7).timestamp()
    assert notify.span_end(span, at(3)) == at(7)


# --- sending -----------------------------------------------------------------

def test_the_real_connection_uses_a_short_timeout():
    assert notify.SMTP_TIMEOUT_S <= 10


def test_email_upgrades_to_tls_before_logging_in(monkeypatch):
    smtp = FakeSMTP()
    monkeypatch.setattr(notify, "_smtp", smtp)
    notify.send_email(config(), "Polo Water: hello\nBcc: evil@example.com", "the text")
    assert smtp.steps() == ["connect", "ehlo", "starttls", "ehlo", "login", "send", "quit"]
    assert smtp.log[0] == ("connect", "smtp.example.com", 587)
    assert smtp.log[4] == ("login", "polo@example.com", PASSWORD)
    assert smtp.log[5] == ("send", "polo@example.com", ("owner@example.com", "vet@example.com"))
    msg, = smtp.messages
    assert msg["To"] == "owner@example.com, vet@example.com"
    assert msg["From"] == "polo@example.com"
    assert msg["Subject"] == "Polo Water: hello Bcc: evil@example.com"   # one line: no new header
    assert msg["Bcc"] is None
    assert msg.get_content().strip() == "the text"


def test_email_without_starttls_sends_nothing(monkeypatch):
    smtp = FakeSMTP(starttls=False)
    monkeypatch.setattr(notify, "_smtp", smtp)
    with pytest.raises(notify.NotifyError, match="STARTTLS"):
        notify.send_email(config(), "s", "t")
    assert "login" not in smtp.steps() and "send" not in smtp.steps()


def test_email_on_port_465_is_tls_from_the_start(monkeypatch):
    smtp = FakeSMTP()
    monkeypatch.setattr(notify, "_smtp", smtp)
    notify.send_email(config(email_port=465), "s", "t")
    assert smtp.steps() == ["connect", "login", "send", "quit"]


def test_email_without_a_user_does_not_log_in(monkeypatch):
    smtp = FakeSMTP()
    monkeypatch.setattr(notify, "_smtp", smtp)
    notify.send_email(config(email_user="", email_from="polo@example.com"), "s", "t")
    assert "login" not in smtp.steps() and "send" in smtp.steps()


@pytest.mark.parametrize("fake, expect", [
    (FakeSMTP(login_error=smtplib.SMTPAuthenticationError(535, b"bad " + PASSWORD.encode())),
     "user name or password"),
    (FakeSMTP(send_error=smtplib.SMTPRecipientsRefused({"owner@example.com": (550, b"no")})),
     "recipient"),
    (FakeSMTP(send_error=smtplib.SMTPDataError(554, b"rejected as spam")), "554"),
    (FakeSMTP(send_error=TimeoutError()), "stopped answering"),
    (FakeSMTP(send_error=smtplib.SMTPServerDisconnected("Connection unexpectedly closed")),
     "stopped answering"),
])
def test_email_failures_are_explained_without_the_password(monkeypatch, fake, expect):
    monkeypatch.setattr(notify, "_smtp", fake)
    with pytest.raises(notify.NotifyError) as e:
        notify.send_email(config(), "s", "t")
    assert expect in str(e.value) and PASSWORD not in str(e.value)


@pytest.mark.parametrize("error, expect", [
    (TimeoutError(), "did not answer in time"),
    (smtplib.SMTPServerDisconnected("Connection unexpectedly closed: timed out"),
     "did not answer in time"),
    (ConnectionRefusedError(), "could not reach")])
def test_email_server_that_cannot_be_reached(monkeypatch, error, expect):
    def fail(host, port):
        raise error
    monkeypatch.setattr(notify, "_smtp", fail)
    with pytest.raises(notify.NotifyError, match=expect):
        notify.send_email(config(), "s", "t")


def test_send_returns_none_or_the_reason_and_never_raises(monkeypatch):
    smtp = FakeSMTP()
    monkeypatch.setattr(notify, "_smtp", smtp)
    assert notify.send(config(), "Title", "Body", "http://pi/alerts") is None
    text = smtp.messages[0].get_content()
    assert "Title" in text and "Body" in text and text.strip().endswith("http://pi/alerts")
    assert smtp.messages[0]["Subject"] == "Polo Water: Title"

    def broken(host, port):
        raise RuntimeError(f"bug with {PASSWORD}")
    monkeypatch.setattr(notify, "_smtp", broken)
    why = notify.send(config(), "Title", "Body")
    assert "RuntimeError" in why and PASSWORD not in why

    monkeypatch.setattr(notify, "_smtp", FakeSMTP(send_error=smtplib.SMTPDataError(
        554, b"rejected: " + PASSWORD.encode())))
    why = notify.send(config(), "Title", "Body")
    assert "554" in why and PASSWORD not in why


def test_a_late_message_says_when_the_alert_was_raised():
    raised = datetime(2026, 12, 9, 2, 10).timestamp()
    _, soon = notify.compose("T", "B", "", raised, raised + 60)
    _, late = notify.compose("T", "B", "http://pi/", raised, raised + 5 * 3600)
    assert "Raised" not in soon
    assert "Raised Wed 9 Dec, 02:10." in late and late.endswith("http://pi/")
