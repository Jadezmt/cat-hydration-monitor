"""pi/release.py: putting a release live, and taking a bad one back.

The worker and the website are played by two small scripts that live in the
release folder, so that swapping the folder changes what runs, as it does on
the Pi. Each release says in behaviour.json how it behaves.
"""

import fcntl
import json
import os
import signal
import socket
import sqlite3
import subprocess
import sys
import textwrap
import time
import types
import urllib.request
import uuid
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pi"))
import release as rel  # noqa: E402

WEB = textwrap.dedent('''
    import json, os, sqlite3, sys
    from http.server import BaseHTTPRequestHandler, HTTPServer
    here = os.path.dirname(os.path.abspath(__file__))
    how = json.load(open(os.path.join(here, "behaviour.json")))
    if how.get("web") == "crash":
        sys.exit(3)
    name = open(os.path.join(here, "RELEASE")).read().strip()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/login":
                return self.reply(200, b"sign in")
            if self.path != "/healthz" or how.get("web") == "old":
                return self.reply(404, b"")
            db = sqlite3.connect(os.path.join(os.environ["POLO_DATA_DIR"], "polo.db"))
            schema = db.execute("PRAGMA user_version").fetchone()[0]
            db.close()
            status = "ok" if schema == how["schema"] and how.get("web") != "sick" else "schema"
            body = {"status": status, "release": how.get("says", name), "schema": schema}
            self.reply(200 if status == "ok" else 503, json.dumps(body).encode())

        def reply(self, code, body):
            self.send_response(code)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    HTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
''')

WORKER = textwrap.dedent('''
    import json, os, sys, time
    here = os.path.dirname(os.path.abspath(__file__))
    how = json.load(open(os.path.join(here, "behaviour.json")))
    if how.get("worker") == "crash":
        sys.exit(4)
    if how.get("worker") == "dies":
        time.sleep(0.25)
        sys.exit(5)
    while True:
        time.sleep(1)
''')

MIGRATE = textwrap.dedent('''
    import json, os, sqlite3, sys
    here = os.path.dirname(os.path.abspath(__file__))
    how = json.load(open(os.path.join(here, "behaviour.json")))
    db = sqlite3.connect(os.path.join(os.environ["POLO_DATA_DIR"], "polo.db"))
    have = db.execute("PRAGMA user_version").fetchone()[0]
    for v in range(have + 1, how["schema"] + 1):
        db.execute(f"CREATE TABLE made_by_v{v}(x)")
        db.execute(f"PRAGMA user_version = {v}")
        db.commit()
        if how.get("migrate") == "fail":
            sys.exit("migration blew up half way")
    print(db.execute("PRAGMA user_version").fetchone()[0])
''')


class Pi:
    """A pretend Pi: the three folders, a port, and what is running."""

    def __init__(self, tmp_path):
        self.root, self.data, self.backups = tmp_path / "polo-water", tmp_path / "data", tmp_path / "bk"
        self.root.mkdir()
        self.data.mkdir()
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.tag = "polotest-" + uuid.uuid4().hex[:12]
        self.said: list[str] = []
        self.services = [
            rel.Service("worker", [sys.executable, "polo/worker.py", self.tag + "-worker"],
                        tmp_path / "worker.lock", self.tag + "-worker"),
            rel.Service("website", [sys.executable, "polo/web.py", str(self.port), self.tag + "-web"],
                        tmp_path / "web.lock", self.tag + "-web"),
        ]

    def tool(self, **kw) -> rel.Release:
        return rel.Release(
            rel.Layout(self.root, self.data, self.backups), self.services,
            f"http://127.0.0.1:{self.port}/healthz", migrate=[sys.executable, "polo/migrate.py"],
            say=self.said.append, health_patience_s=kw.pop("patience", 6.0), settle_s=0.6, **kw)

    def stage(self, schema=1, **how) -> None:
        folder = self.root / "polo.next"
        folder.mkdir()
        (folder / "web.py").write_text(WEB)
        (folder / "worker.py").write_text(WORKER)
        (folder / "migrate.py").write_text(MIGRATE)
        (folder / "behaviour.json").write_text(json.dumps({"schema": schema, **how}))

    def deploy(self, name, schema=1, **how) -> int:
        self.stage(schema, **how)
        return self.tool().activate(name)

    def health(self) -> dict:
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/healthz", timeout=5) as r:
            return json.loads(r.read())

    def pids(self, which) -> list[int]:
        return rel._pids(f"{self.tag}-{which}")

    def lock_is_held(self, which) -> bool:
        fd = os.open(self.services[0 if which == "worker" else 1].lock, os.O_RDWR | os.O_CREAT)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return False
        except OSError:
            return True
        finally:
            os.close(fd)

    def schema(self) -> int:
        return rel.schema_of(self.data / "polo.db")

    def tables(self) -> set[str]:
        db = sqlite3.connect(self.data / "polo.db")
        try:
            return {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        finally:
            db.close()

    def live(self) -> str:
        return rel.release_of(self.root / "polo")

    def kill_all(self) -> None:
        for which in ("worker", "web"):
            for pid in self.pids(which):
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


@pytest.fixture
def pi(tmp_path):
    p = Pi(tmp_path)
    yield p
    p.kill_all()


def test_first_release_on_an_empty_pi(pi):
    assert pi.deploy("r1") == rel.ACTIVATED
    assert pi.live() == "r1" and pi.health()["release"] == "r1"
    assert pi.pids("worker") and pi.pids("web")
    assert pi.schema() == 1
    assert not pi.backups.exists()          # there was no database to copy yet
    assert "release r1 is live and healthy" in pi.said


def test_upgrade_keeps_the_old_release_and_a_copy_of_the_database(pi):
    assert pi.deploy("r1") == rel.ACTIVATED
    old = pi.pids("worker") + pi.pids("web")
    assert pi.deploy("r2", schema=2) == rel.ACTIVATED
    assert pi.live() == "r2" and rel.release_of(pi.root / "polo.prev") == "r1"
    assert not (pi.root / "polo.next").exists()
    assert pi.health() == {"status": "ok", "release": "r2", "schema": 2}
    assert not any(rel._alive(p) for p in old)
    assert len(pi.pids("worker")) == 1 and len(pi.pids("web")) == 1
    (backup, meta), = pi.tool().backups()
    assert backup.name.endswith("-r2")
    assert meta["schema"] == 1 and meta["from_release"] == "r1" and meta["for_release"] == "r2"
    assert rel.schema_of(backup / "polo.db") == 1       # the state the old code left
    assert any("schema migrated from 1 to 2" in line for line in pi.said)


def test_the_started_processes_hold_the_locks_cron_looks_at(pi):
    """cron runs `flock -n <lock> <command>` every five minutes. A release
    must leave the locks taken, or cron starts a second worker."""
    assert pi.deploy("r1") == rel.ACTIVATED
    assert pi.lock_is_held("worker") and pi.lock_is_held("web")
    pi.kill_all()
    deadline = time.monotonic() + 5
    while (pi.lock_is_held("worker") or pi.lock_is_held("web")) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not pi.lock_is_held("worker") and not pi.lock_is_held("web")   # cron may start them


def test_nothing_staged_is_refused_and_touches_nothing(pi):
    assert pi.deploy("r1") == rel.ACTIVATED
    running = pi.pids("worker") + pi.pids("web")
    assert pi.tool().activate("r2") == rel.REFUSED
    assert pi.live() == "r1" and pi.pids("worker") + pi.pids("web") == running


@pytest.mark.parametrize("how, why", [
    ({"web": "crash"}, "website exited with status 3"),
    ({"worker": "crash"}, "worker exited with status 4"),
    ({"worker": "dies"}, "worker exited with status 5"),
    ({"web": "sick"}, "/healthz answered 503 schema"),
    ({"says": "something-else"}, "reports release 'something-else', not 'r2'"),
])
def test_a_release_that_does_not_come_up_is_taken_back(pi, how, why):
    assert pi.deploy("r1") == rel.ACTIVATED
    pi.stage(**how)
    assert pi.tool(patience=1.5).activate("r2") == rel.ROLLED_BACK
    assert any(line.startswith("FAILED") and why in line for line in pi.said), pi.said
    assert pi.live() == "r1" and pi.health()["release"] == "r1"
    assert rel.release_of(pi.root / "polo.failed") == "r2"      # kept, to look at
    assert not (pi.root / "polo.prev").exists()
    assert len(pi.pids("worker")) == 1 and len(pi.pids("web")) == 1
    assert pi.lock_is_held("worker") and pi.lock_is_held("web")
    assert pi.said[-1].startswith("release r1 is running again")


def test_taking_back_a_release_that_migrated_restores_the_database(pi):
    assert pi.deploy("r1") == rel.ACTIVATED
    db = sqlite3.connect(pi.data / "polo.db")
    db.execute("CREATE TABLE labels(x)")
    db.execute("INSERT INTO labels VALUES('made before the deploy')")
    db.commit()
    db.close()
    pi.stage(schema=2, web="sick")
    assert pi.tool(patience=1.5).activate("r2") == rel.ROLLED_BACK
    assert pi.schema() == 1                                  # the old code can read it again
    assert "made_by_v2" not in pi.tables() and "labels" in pi.tables()
    assert pi.health() == {"status": "ok", "release": "r1", "schema": 1}
    assert not list(pi.data.glob("polo.db-wal")) or pi.schema() == 1
    assert any("database restored from" in line for line in pi.said)


def test_a_migration_that_fails_half_way_is_undone(pi):
    assert pi.deploy("r1") == rel.ACTIVATED
    pi.stage(schema=3, migrate="fail")                       # gets to 2, then stops
    assert pi.tool().activate("r2") == rel.ROLLED_BACK
    assert any("the migration step failed: migration blew up half way" in line for line in pi.said)
    assert pi.schema() == 1 and "made_by_v2" not in pi.tables()
    assert pi.live() == "r1" and pi.health()["status"] == "ok"


def test_a_release_without_a_health_page_still_counts_as_back(pi):
    """The release being returned to may be older than /healthz."""
    # Without /healthz it is not accepted as a new release, and with nothing
    # before it there is nothing to return to.
    assert pi.deploy("r0", web="old") == rel.NEEDS_A_PERSON
    assert "there was no release before this one: nothing is running" in pi.said
    assert not pi.pids("web") and not pi.lock_is_held("web")
    (pi.root / "polo.failed").rename(pi.root / "polo")       # but it is what "was live"
    pi.stage(web="crash")
    assert pi.tool(patience=1.5).activate("r1") == rel.ROLLED_BACK
    assert pi.live() == "r0" and len(pi.pids("web")) == 1


def test_when_the_old_release_does_not_come_back_either_a_person_is_told(pi):
    assert pi.deploy("r1") == rel.ACTIVATED
    (pi.root / "polo" / "behaviour.json").write_text(json.dumps({"schema": 1, "web": "crash"}))
    pi.stage(web="crash")
    assert pi.tool(patience=1.5).activate("r2") == rel.NEEDS_A_PERSON
    assert any(line.startswith("ROLLBACK FAILED") for line in pi.said)
    assert not pi.lock_is_held("web")                        # cron is free to try


def test_rollback_by_hand_swaps_the_two_releases(pi):
    assert pi.deploy("r1") == rel.ACTIVATED
    assert pi.deploy("r2") == rel.ACTIVATED
    assert pi.tool().rollback(restore_db=False) == rel.ACTIVATED
    assert pi.live() == "r1" and rel.release_of(pi.root / "polo.prev") == "r2"
    assert pi.health()["release"] == "r1"
    assert pi.tool().rollback(restore_db=False) == rel.ACTIVATED    # and forward again
    assert pi.live() == "r2"


def test_rollback_by_hand_over_a_migration_needs_to_be_told_to_restore(pi):
    assert pi.deploy("r1") == rel.ACTIVATED
    assert pi.deploy("r2", schema=2) == rel.ACTIVATED
    db = sqlite3.connect(pi.data / "polo.db")
    db.execute("CREATE TABLE written_since(x)")
    db.commit()
    db.close()
    running = pi.pids("web")
    assert pi.tool().rollback(restore_db=False) == rel.REFUSED
    assert "Say --restore-db" in pi.said[-1] and "from schema 1 to 2" in pi.said[-1]
    assert pi.live() == "r2" and pi.pids("web") == running   # untouched

    assert pi.tool().rollback(restore_db=True) == rel.ACTIVATED
    assert pi.live() == "r1" and pi.schema() == 1
    assert "written_since" not in pi.tables()
    kept = [p for p, meta in pi.tool().backups() if meta["for_release"] == "before-rollback"]
    assert len(kept) == 1                                    # what was dropped can be got back
    db = sqlite3.connect(kept[0] / "polo.db")
    assert db.execute("SELECT COUNT(*) FROM sqlite_master WHERE name = 'written_since'").fetchone()[0] == 1
    db.close()


def test_rollback_with_no_earlier_release_is_refused(pi):
    assert pi.deploy("r1") == rel.ACTIVATED
    assert pi.tool().rollback(restore_db=False) == rel.REFUSED


def test_only_the_newest_database_copies_are_kept(pi):
    assert pi.deploy("r1") == rel.ACTIVATED
    for i, old in enumerate(["20260101T000000Z-a", "20260102T000000Z-b", "20260103T000000Z-c"]):
        (pi.backups / old).mkdir(parents=True)
        (pi.backups / old / "meta.json").write_text("{}")
    (pi.backups / "not-a-backup").mkdir()
    pi.stage()
    assert pi.tool(keep_backups=2).activate("r2") == rel.ACTIVATED
    names = sorted(p.name for p in pi.backups.iterdir())
    assert len(names) == 3 and names[0] == "20260103T000000Z-c" and names[2] == "not-a-backup"
    assert names[1].endswith("-r2")


def test_too_little_disk_space_for_the_copy_is_refused_before_anything_changes(pi, monkeypatch):
    assert pi.deploy("r1") == rel.ACTIVATED
    pi.stage()
    monkeypatch.setattr(rel.shutil, "disk_usage", lambda p: types.SimpleNamespace(free=0))
    assert pi.tool().activate("r2") == rel.REFUSED
    assert pi.live() == "r1" and (pi.root / "polo.next").exists()
    time.sleep(0.5)
    assert pi.health()["release"] == "r1"                   # the old release was started again


def test_status_reports_without_changing_anything(pi):
    assert pi.deploy("r1") == rel.ACTIVATED
    assert pi.deploy("r2") == rel.ACTIVATED
    pi.said.clear()
    assert pi.tool().status() == 0
    text = "\n".join(pi.said)
    assert "live:     r2" in text and "previous: r1" in text and "schema:   1" in text
    assert "worker:   running" in text and "/healthz: 200" in text and "backup:" in text
    # A release from before releases had names is still shown as being there.
    (pi.root / "polo.prev" / "RELEASE").unlink()
    pi.said.clear()
    pi.tool().status()
    assert "previous: unnamed" in pi.said
