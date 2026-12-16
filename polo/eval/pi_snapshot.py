"""Writes a consistent snapshot of a live polo database to standard output.

scripts/pull_eval_data.sh pipes this file to the Pi's own Python
(`ssh pi python3 - polo-data/polo.db < pi_snapshot.py > snapshot`), so it must
stay self-contained: standard library only, Python 3.12.

The website and the worker keep the database open in WAL mode, so copying the
file itself could catch it between two writes. SQLite's backup API copies it
inside one read transaction instead. The copy is made in /dev/shm (RAM), and
logins and other secrets (the mail password, the cameras' upload tokens) are
removed from it before it leaves the Pi: the harness needs events and labels.

The live database is opened read-only and its content is never changed. One
side effect on the card: if no other process has the database open at that
moment, SQLite creates its small -shm and empty -wal files beside it and a
read-only connection cannot remove them. They are harmless and are reused by
the next process that opens the database.

Exit status 3 means the database does not exist yet.
"""

import os
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

NO_DATABASE = 3


def snapshot(source: Path, target: Path) -> None:
    # Read-only: cannot change the live database, and never checkpoints its WAL.
    src = sqlite3.connect(f"{source.resolve().as_uri()}?mode=ro", uri=True, timeout=30)
    dst = sqlite3.connect(target)
    try:
        src.backup(dst)
        tables = {r[0] for r in dst.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        for table in ("auth_sessions", "login_attempts"):
            if table in tables:
                dst.execute(f"DELETE FROM {table}")
        if "users" in tables:
            dst.execute("UPDATE users SET password_hash = ''")
        # Neither does it need the mail account, the addresses alerts go to or
        # the cameras' upload tokens.
        if "settings" in tables:
            dst.execute("DELETE FROM settings WHERE key IN "
                        "('notify_email_password', 'notify_email_user', "
                        "'notify_email_from', 'notify_email_to')")
        if "devices" in tables:
            dst.execute("UPDATE devices SET token_hash = NULL")
        dst.commit()
        dst.execute("PRAGMA journal_mode = DELETE")  # one plain file, no -wal beside it
        dst.execute("VACUUM")                        # drop the removed rows from free pages too
        check = dst.execute("PRAGMA quick_check").fetchone()[0]
        if check != "ok":
            raise sqlite3.DatabaseError(f"snapshot failed its integrity check: {check}")
    finally:
        src.close()
        dst.close()


def main(argv: list[str]) -> int:
    source = Path(argv[1]).expanduser()
    if not source.exists():
        print(f"no database at {source}", file=sys.stderr)
        return NO_DATABASE
    ram = "/dev/shm" if os.path.isdir("/dev/shm") else None
    handle, name = tempfile.mkstemp(prefix="polo-snapshot-", suffix=".db", dir=ram)
    os.close(handle)
    try:
        snapshot(source, Path(name))
        with open(name, "rb") as f:
            shutil.copyfileobj(f, sys.stdout.buffer)
    finally:
        os.unlink(name)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
