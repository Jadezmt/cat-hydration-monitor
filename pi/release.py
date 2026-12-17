#!/usr/bin/env python3
"""Puts a new release of the app live on the Pi, and takes it back if it is bad.

scripts/deploy_pi.sh copies the new code next to the running one and then runs
this file on the Pi. Needs only the Python standard library.

    python3 release.py activate --release 3f2c1ab   make polo.next the live code
    python3 release.py rollback                     go back to the release before
    python3 release.py status                       what is live, what is kept

The folders, all under ~/polo-water:

    polo/        the live code          polo.next/    the new code, just copied
    polo.prev/   the release before     polo.failed/  the last one that was rejected

What `activate` does, in order:

1. Stops the worker and the website and takes their lock files, the ones cron
   uses to decide whether to start them. While this script holds the locks
   cron cannot start anything halfway through.
2. Copies the database to ~/polo-backup/<time>-<release>/ with nothing writing
   to it, so the copy is exactly the state the old code left.
3. Swaps the folders and runs the migrations as a step of their own.
4. Starts both processes, handing each its lock, and asks the site's /healthz
   whether it is up, on this release, with the schema the code expects.
5. If any of that fails: stops them, swaps the folders back, puts the database
   copy back if the schema had been changed, starts the old release and checks
   that it answers.

A restored database loses what was written after step 2: at most the minute
the bad release was up. Events are not lost by that, only their verdicts: the
frames stay on disk and the worker judges them again.

Exit status: 0 the new release is live; 1 it was rejected and the old one is
running again; 2 it was rejected and the old one is not healthy either, so a
person has to look; 3 refused before anything was changed.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

ACTIVATED, ROLLED_BACK, NEEDS_A_PERSON, REFUSED = 0, 1, 2, 3

STOP_PATIENCE_S = 12.0      # the website gets 5 s to finish its requests
LOCK_PATIENCE_S = 10.0
HEALTH_PATIENCE_S = 60.0    # the Pi needs about 10 s to import the site
SETTLE_S = 8.0              # a worker that cannot start is gone well before this
MIGRATE_TIMEOUT_S = 300.0
KEEP_BACKUPS = 5


class Refused(Exception):
    """Nothing has been changed yet and nothing will be."""


class Failed(Exception):
    """The new release is not usable; the old one has to come back."""


@dataclass
class Service:
    name: str
    command: list[str]      # what cron runs behind the lock, relative to the root
    lock: Path              # cron: flock -n <lock> <command>
    pattern: str            # how `pgrep -f` finds it, whoever started it


@dataclass
class Layout:
    root: Path
    data: Path
    backups: Path

    @property
    def live(self) -> Path: return self.root / "polo"
    @property
    def staged(self) -> Path: return self.root / "polo.next"
    @property
    def prev(self) -> Path: return self.root / "polo.prev"
    @property
    def failed(self) -> Path: return self.root / "polo.failed"
    @property
    def db(self) -> Path: return self.data / "polo.db"


def default_services(port: int) -> list[Service]:
    return [
        Service("worker", [".venv/bin/python", "-m", "polo.worker"],
                Path("/tmp/polo-worker.lock"), r"polo\.worker"),
        Service("website", [".venv/bin/uvicorn", "polo.web.app:app", "--host", "0.0.0.0",
                            "--port", str(port), "--no-access-log", "--log-level", "warning",
                            "--timeout-graceful-shutdown", "5"],
                Path("/tmp/polo-web.lock"), r"uvicorn polo\.web\.app"),
    ]


def release_of(folder: Path) -> str | None:
    try:
        return (folder / "RELEASE").read_text().strip() or None
    except OSError:
        return None


def schema_of(db: Path) -> int | None:
    """The schema version of the database file, or None if there is no file."""
    if not db.exists():
        return None
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=30)
    try:
        return conn.execute("PRAGMA user_version").fetchone()[0]
    finally:
        conn.close()


def _pids(pattern: str) -> list[int]:
    found = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True)
    mine = {os.getpid(), os.getppid()}
    return [int(p) for p in found.stdout.split() if int(p) not in mine]


def _alive(pid: int) -> bool:
    try:
        os.waitpid(pid, os.WNOHANG)     # a stopped child of this process is gone once reaped
    except OSError:
        pass                            # not a child of ours: the usual case
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@dataclass
class Release:
    layout: Layout
    services: list[Service]
    health_url: str
    migrate: list[str] = field(default_factory=lambda: [
        ".venv/bin/python", "-c",
        "from polo import db; c = db.connect(); print(db.schema_version(c))"])
    say: callable = print
    health_patience_s: float = HEALTH_PATIENCE_S
    settle_s: float = SETTLE_S
    keep_backups: int = KEEP_BACKUPS

    def __post_init__(self):
        self.locks: dict[str, int] = {}             # service name -> open lock file
        self.children: dict[str, subprocess.Popen] = {}

    # -- processes ---------------------------------------------------------

    def env(self) -> dict[str, str]:
        return {**os.environ, "POLO_DATA_DIR": str(self.layout.data)}

    def stop(self) -> None:
        """Stops every service and takes its lock, so that cron leaves it stopped."""
        pids = [p for s in self.services for p in _pids(s.pattern)]
        for pid in pids:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + STOP_PATIENCE_S
        while any(_alive(p) for p in pids) and time.monotonic() < deadline:
            time.sleep(0.1)
        for pid in pids:
            if _alive(pid):
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        for child in self.children.values():
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        self.children.clear()
        for s in self.services:
            if s.name in self.locks:
                continue
            fd = os.open(s.lock, os.O_RDWR | os.O_CREAT, 0o644)
            deadline = time.monotonic() + LOCK_PATIENCE_S
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        os.close(fd)
                        raise Failed(f"{s.name} still holds {s.lock}: it did not stop") from None
                    time.sleep(0.2)
            self.locks[s.name] = fd

    def start(self) -> None:
        """Starts every service holding its lock: the open lock file is handed
        to the child, so there is no moment at which cron could take it."""
        for s in self.services:
            fd = self.locks.pop(s.name)
            try:
                self.children[s.name] = subprocess.Popen(
                    s.command, cwd=self.layout.root, env=self.env(), pass_fds=(fd,),
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL, start_new_session=True)
            except OSError as e:
                raise Failed(f"{s.name} could not be started: {e}") from None
            finally:
                os.close(fd)

    def unlock(self) -> None:
        for fd in self.locks.values():
            os.close(fd)
        self.locks.clear()

    # -- checks ------------------------------------------------------------

    def ask_health(self) -> tuple[int, dict]:
        try:
            with urllib.request.urlopen(self.health_url, timeout=5) as reply:
                return reply.status, json.loads(reply.read() or b"{}")
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.loads(e.read() or b"{}")
            except ValueError:
                return e.code, {}
        except (OSError, ValueError):
            return 0, {}

    def wait_healthy(self, release: str | None) -> None:
        """Waits until the site answers and every service has stayed up.
        `release` None means "whatever was live before": such a release may be
        older than /healthz, and then its sign-in page has to do."""
        started = time.monotonic()
        deadline = started + self.health_patience_s
        last = "no answer"
        while True:
            for s in self.services:
                code = self.children[s.name].poll()
                if code is not None:
                    raise Failed(f"{s.name} exited with status {code} right after starting")
            status, body = self.ask_health()
            if status == 200 and body.get("status") == "ok":
                if release is None or body.get("release") == release:
                    break
                last = f"the site reports release {body.get('release')!r}, not {release!r}"
            elif status == 404 and release is None and self._old_site_answers():
                break
            elif status:
                last = f"/healthz answered {status} {body.get('status', '')}".strip()
            if time.monotonic() >= deadline:
                raise Failed(f"the site is not healthy after {self.health_patience_s:.0f} s: {last}")
            time.sleep(0.5)
        while time.monotonic() - started < self.settle_s:
            time.sleep(0.2)
        for s in self.services:
            code = self.children[s.name].poll()
            if code is not None:
                raise Failed(f"{s.name} exited with status {code} soon after starting")

    def _old_site_answers(self) -> bool:
        try:
            with urllib.request.urlopen(self.health_url.rsplit("/", 1)[0] + "/login",
                                        timeout=5) as reply:
                return reply.status == 200
        except OSError:
            return False

    # -- the database ------------------------------------------------------

    def back_up(self, to_release: str, schema: int | None) -> Path | None:
        db = self.layout.db
        if schema is None:
            return None
        need = 3 * db.stat().st_size
        self.layout.backups.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(self.layout.backups).free < need:
            raise Refused(f"less than {need // 2**20 + 1} MB free for the database copy")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        folder = self.layout.backups / f"{stamp}-{to_release}"
        folder.mkdir()
        src, dst = sqlite3.connect(db, timeout=30), sqlite3.connect(folder / "polo.db")
        try:
            src.backup(dst)
            if dst.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise Refused("the copy of the database does not pass its integrity check")
        finally:
            src.close()
            dst.close()
        (folder / "meta.json").write_text(json.dumps({
            "taken": stamp, "schema": schema, "from_release": release_of(self.layout.live),
            "for_release": to_release}, indent=1) + "\n")
        return folder

    def restore(self, backup: Path) -> None:
        db = self.layout.db
        part = db.with_name(db.name + ".restore")
        shutil.copyfile(backup / "polo.db", part)
        for side in ("-wal", "-shm"):           # they belong to the file being replaced
            db.with_name(db.name + side).unlink(missing_ok=True)
        os.replace(part, db)

    def prune_backups(self) -> None:
        if not self.layout.backups.is_dir():
            return
        folders = sorted(p for p in self.layout.backups.iterdir()
                         if p.is_dir() and (p / "meta.json").exists())
        for old in folders[:-self.keep_backups]:
            shutil.rmtree(old)

    def backups(self) -> list[tuple[Path, dict]]:
        if not self.layout.backups.is_dir():
            return []
        out = []
        for p in sorted(self.layout.backups.iterdir()):
            try:
                out.append((p, json.loads((p / "meta.json").read_text())))
            except (OSError, ValueError):
                continue
        return out

    def run_migrations(self) -> int:
        try:
            done = subprocess.run(self.migrate, cwd=self.layout.root, env=self.env(),
                                  capture_output=True, text=True, timeout=MIGRATE_TIMEOUT_S)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise Failed(f"the migration step could not finish: {e}") from None
        if done.returncode != 0:
            tail = (done.stderr or done.stdout).strip().splitlines()[-1:] or ["no output"]
            raise Failed(f"the migration step failed: {tail[0]}")
        return int(done.stdout.split()[-1])

    # -- the commands ------------------------------------------------------

    def activate(self, release: str) -> int:
        lay = self.layout
        if not lay.staged.is_dir() or not any(lay.staged.iterdir()):
            self.say(f"refused: there is no new code in {lay.staged}")
            return REFUSED
        (lay.staged / "RELEASE").write_text(release + "\n")
        before, schema_before = release_of(lay.live), schema_of(lay.db)
        self.say(f"live now: release {before or 'unknown'}, schema {schema_before}")
        swapped, backup = False, None
        try:
            self.say("stopping the worker and the website")
            self.stop()
            backup = self.back_up(release, schema_before)
            if backup:
                self.say(f"database copied to {backup}")
            if lay.prev.exists():
                shutil.rmtree(lay.prev)
            if lay.live.exists():
                lay.live.rename(lay.prev)
            lay.staged.rename(lay.live)
            swapped = True
            schema_after = self.run_migrations()
            if schema_after != schema_before:
                self.say(f"schema migrated from {schema_before} to {schema_after}")
            self.say("starting the worker and the website")
            self.start()
            self.wait_healthy(release)
        except Refused as e:                # raised before the swap: the old code is untouched
            self.say(f"refused: {e}")
            self.start()
            return REFUSED
        except Failed as e:
            self.say(f"FAILED: {e}")
            return self.take_back(swapped, backup, schema_before)
        self.prune_backups()
        self.say(f"release {release} is live and healthy")
        return ACTIVATED

    def take_back(self, swapped: bool, backup: Path | None, schema_before: int | None) -> int:
        lay = self.layout
        self.say("rolling back")
        try:
            self.stop()
            if swapped:
                if lay.failed.exists():
                    shutil.rmtree(lay.failed)
                lay.live.rename(lay.failed)
                if lay.prev.exists():
                    lay.prev.rename(lay.live)
            if backup and schema_of(lay.db) != schema_before:
                self.restore(backup)
                self.say(f"database restored from {backup} (schema {schema_before})")
            if not lay.live.exists():
                self.say("there was no release before this one: nothing is running")
                self.unlock()
                return NEEDS_A_PERSON
            self.start()
            self.wait_healthy(None)
        except (Failed, OSError) as e:
            self.say(f"ROLLBACK FAILED: {e}")
            self.say(f"cron will start whatever is in {lay.live} within 5 minutes; look at it")
            self.unlock()
            return NEEDS_A_PERSON
        self.say(f"release {release_of(lay.live) or 'unknown'} is running again; "
                 f"the rejected code is in {lay.failed}")
        return ROLLED_BACK

    def rollback(self, restore_db: bool) -> int:
        """Goes back to the release before, by hand, after a deploy that looked fine."""
        lay = self.layout
        if not lay.prev.is_dir():
            self.say(f"refused: there is no earlier release in {lay.prev}")
            return REFUSED
        now, kept = schema_of(lay.db), self.backups()
        backup = next(((p, m) for p, m in reversed(kept)
                       if m.get("for_release") == release_of(lay.live)), None)
        needs_db = backup is not None and backup[1].get("schema") != now
        if needs_db and not restore_db:
            self.say(f"refused: release {release_of(lay.live)} migrated the database from schema "
                     f"{backup[1].get('schema')} to {now}, and the earlier code cannot read that. "
                     f"Going back means restoring the copy taken at {backup[1].get('taken')}: "
                     "everything written since then is dropped (a copy of the present database "
                     "is kept). Say --restore-db to do that.")
            return REFUSED
        try:
            self.say("stopping the worker and the website")
            self.stop()
            if needs_db:
                safety = self.back_up("before-rollback", now)
                self.say(f"present database copied to {safety}")
                self.restore(backup[0])
                self.say(f"database restored from {backup[0]}")
            aside = lay.root / "polo.swap"
            lay.live.rename(aside)
            lay.prev.rename(lay.live)
            aside.rename(lay.prev)
            self.start()
            self.wait_healthy(None)
        except Refused as e:
            self.say(f"refused: {e}")
            self.start()
            return REFUSED
        except (Failed, OSError) as e:
            self.say(f"FAILED: {e}")
            self.unlock()
            return NEEDS_A_PERSON
        self.say(f"release {release_of(lay.live) or 'unknown'} is live again; "
                 f"{release_of(lay.prev) or 'the other one'} is kept in {lay.prev}")
        return ACTIVATED

    def status(self) -> int:
        lay = self.layout
        self.say(f"live:     {release_of(lay.live) or 'unnamed'}")
        self.say(f"previous: {release_of(lay.prev) or ('unnamed' if lay.prev.is_dir() else 'none')}")
        self.say(f"schema:   {schema_of(lay.db)}")
        for s in self.services:
            self.say(f"{s.name + ':':9} {'running' if _pids(s.pattern) else 'NOT RUNNING'}")
        code, body = self.ask_health()
        self.say(f"/healthz: {code or 'no answer'} {json.dumps(body) if body else ''}".rstrip())
        for path, meta in self.backups():
            self.say(f"backup:   {path.name} (schema {meta.get('schema')})")
        return 0


def main(argv: list[str] | None = None) -> int:
    home = Path.home()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=["activate", "rollback", "status"])
    ap.add_argument("--release", help="name of the new release, e.g. the git commit")
    ap.add_argument("--restore-db", action="store_true",
                    help="rollback: also put back the database copy taken before the release")
    ap.add_argument("--root", type=Path, default=home / "polo-water")
    ap.add_argument("--data", type=Path, default=home / "polo-data")
    ap.add_argument("--backups", type=Path, default=home / "polo-backup")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args(argv)

    rel = Release(Layout(args.root, args.data, args.backups), default_services(args.port),
                  f"http://127.0.0.1:{args.port}/healthz")
    if args.command == "activate":
        if not args.release:
            ap.error("activate needs --release")
        return rel.activate(args.release)
    if args.command == "rollback":
        return rel.rollback(args.restore_db)
    return rel.status()


if __name__ == "__main__":
    sys.exit(main())
