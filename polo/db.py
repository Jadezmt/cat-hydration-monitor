"""SQLite access and the schema.

The schema is the contract between the pipeline (ingest, judge, sessions), the
website and the evaluation harness. Change it only by adding a migration to
MIGRATIONS; never edit one that has shipped.

Times are stored twice where they are queried: as epoch seconds (`*_ts`, for
arithmetic and ranges) and as ISO strings with the Pi's UTC offset (for
display). To group by local day or hour use
`strftime('%Y-%m-%d', start_ts, 'unixepoch', 'localtime')`.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

from . import config

MIGRATIONS: list[str] = [
    # 1 -------------------------------------------------------------------
    """
    -- One row per folder written by pi/capture.py.
    CREATE TABLE events (
        id          INTEGER PRIMARY KEY,
        path        TEXT NOT NULL UNIQUE,  -- relative to DATA_DIR: events/2026-12-07/220327
        started_at  TEXT NOT NULL,         -- ISO time of the first saved frame
        ended_at    TEXT NOT NULL,
        start_ts    REAL NOT NULL,
        end_ts      REAL NOT NULL,
        n_frames    INTEGER NOT NULL,
        peak_score  REAL,
        closed_by   TEXT,                  -- quiet | max_length | shutdown
        -- JSON list of {"file": "f_0000.jpg", "t": 0.0}; t = seconds from start_ts
        frames      TEXT NOT NULL,
        ingested_at REAL NOT NULL
    );
    CREATE INDEX events_start ON events(start_ts);

    -- One row per attempt to judge an event with one model configuration.
    CREATE TABLE judgments (
        id            INTEGER PRIMARY KEY,
        event_id      INTEGER NOT NULL REFERENCES events(id) ON DELETE CASCADE,
        run           TEXT NOT NULL,       -- 'production' or an evaluation run id
        model         TEXT NOT NULL,
        prompt_id     TEXT NOT NULL,
        thinking      INTEGER NOT NULL,    -- 0 | 1
        label         TEXT CHECK (label IN ('drinking','sniffing','other','no_cat')),
        confidence    REAL,
        note          TEXT NOT NULL DEFAULT '',
        drink_start_s REAL,                -- seconds from the event's start
        drink_end_s   REAL,
        frame_labels  TEXT NOT NULL DEFAULT '[]',  -- JSON, see core.Verdict
        frames_used   TEXT NOT NULL DEFAULT '[]',  -- JSON list of file names
        latency_ms    INTEGER NOT NULL DEFAULT 0,
        raw           TEXT NOT NULL DEFAULT '',
        error         TEXT,                -- NULL when the verdict is usable
        created_ts    REAL NOT NULL
    );
    CREATE INDEX judgments_event ON judgments(event_id, run);
    CREATE INDEX judgments_run ON judgments(run);

    -- The verdict the product uses for an event: its newest usable production
    -- judgment. Events with no row here are still waiting to be judged.
    CREATE VIEW event_verdict AS
        SELECT j.* FROM judgments j
        JOIN (SELECT MAX(id) AS id FROM judgments
              WHERE run = 'production' AND error IS NULL
              GROUP BY event_id) newest ON newest.id = j.id;

    CREATE TABLE users (
        id            INTEGER PRIMARY KEY,
        username      TEXT NOT NULL UNIQUE COLLATE NOCASE,
        password_hash TEXT NOT NULL,
        is_admin      INTEGER NOT NULL DEFAULT 0,
        created_ts    REAL NOT NULL,
        last_login_ts REAL
    );

    -- A person's answer for an event. At most one per event; it overrides the
    -- model's verdict in the product and is the ground truth for evaluation.
    CREATE TABLE labels (
        event_id      INTEGER PRIMARY KEY REFERENCES events(id) ON DELETE CASCADE,
        label         TEXT NOT NULL CHECK (label IN ('drinking','sniffing','other','no_cat')),
        drink_start_s REAL,
        drink_end_s   REAL,
        -- 'blind'  = labelled without seeing any model verdict (usable for evaluation)
        -- 'review' = confirmed or corrected while looking at the model's verdict
        source        TEXT NOT NULL CHECK (source IN ('blind','review')),
        user_id       INTEGER REFERENCES users(id) ON DELETE SET NULL,
        updated_ts    REAL NOT NULL
    );

    -- What the product treats an event as: the person's label when there is
    -- one, otherwise the model's verdict.
    CREATE VIEW event_effective AS
        SELECT e.id AS event_id,
               COALESCE(l.label, v.label) AS label,
               CASE WHEN l.event_id IS NOT NULL THEN l.drink_start_s ELSE v.drink_start_s END AS drink_start_s,
               CASE WHEN l.event_id IS NOT NULL THEN l.drink_end_s ELSE v.drink_end_s END AS drink_end_s,
               CASE WHEN l.event_id IS NOT NULL THEN 'human' ELSE 'model' END AS source
        FROM events e
        LEFT JOIN labels l ON l.event_id = e.id
        LEFT JOIN event_verdict v ON v.event_id = e.id
        WHERE COALESCE(l.label, v.label) IS NOT NULL;

    -- Drinking sessions. Derived data: polo.sessions.rebuild() replaces every
    -- row, so nothing else may reference a session id.
    CREATE TABLE sessions (
        id          INTEGER PRIMARY KEY,
        started_at  TEXT NOT NULL,
        ended_at    TEXT NOT NULL,
        start_ts    REAL NOT NULL,
        end_ts      REAL NOT NULL,
        duration_s  REAL NOT NULL,
        n_events    INTEGER NOT NULL,
        snapshot    TEXT                   -- relative to DATA_DIR: events/.../f_0012.jpg
    );
    CREATE INDEX sessions_start ON sessions(start_ts);
    CREATE TABLE session_events (
        session_id  INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
        event_id    INTEGER NOT NULL REFERENCES events(id) ON DELETE CASCADE,
        PRIMARY KEY (session_id, event_id)
    );

    CREATE TABLE auth_sessions (
        token_hash   TEXT PRIMARY KEY,     -- SHA-256 of the cookie value
        user_id      INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        csrf_token   TEXT NOT NULL,
        created_ts   REAL NOT NULL,
        expires_ts   REAL NOT NULL,
        last_seen_ts REAL NOT NULL,
        user_agent   TEXT,
        ip           TEXT
    );
    CREATE TABLE login_attempts (
        id        INTEGER PRIMARY KEY,
        username  TEXT NOT NULL,
        ip        TEXT,
        ts        REAL NOT NULL,
        success   INTEGER NOT NULL
    );
    CREATE INDEX login_attempts_ts ON login_attempts(ts);

    -- User-editable settings (judge_model, judge_prompt, judge_thinking,
    -- cat_name, alert thresholds ...).
    CREATE TABLE settings (
        key   TEXT PRIMARY KEY,
        value TEXT NOT NULL
    );
    -- Facts the processes report about themselves (worker_last_run,
    -- ollama_last_ok, ollama_last_error ...), shown on the System page.
    CREATE TABLE status (
        key        TEXT PRIMARY KEY,
        value      TEXT NOT NULL,
        updated_ts REAL NOT NULL
    );
    """,
    # 2 -------------------------------------------------------------------
    # Several cameras, several cats, and alerts.
    """
    -- A camera. Device 1 is the camera on the Pi that hosts the product: its
    -- events are read straight from DATA_DIR/events. A remote device uploads
    -- its events through /api/v1 and they are stored under
    -- DATA_DIR/devices/<id>/events/.
    CREATE TABLE devices (
        id            INTEGER PRIMARY KEY,
        name          TEXT NOT NULL UNIQUE COLLATE NOCASE,
        bowl          TEXT NOT NULL DEFAULT '',   -- which bowl it watches, for people
        kind          TEXT NOT NULL CHECK (kind IN ('local','remote')),
        token_hash    TEXT UNIQUE,                -- SHA-256 of the upload token; NULL for local
        enabled       INTEGER NOT NULL DEFAULT 1,
        created_ts    REAL NOT NULL,
        last_seen_ts  REAL,                       -- last accepted request; written at most once a minute
        last_event_ts REAL                        -- start of the newest event received
    );
    INSERT INTO devices(id, name, bowl, kind, created_ts)
        VALUES (1, 'Pi camera', 'Water bowl', 'local', CAST(strftime('%s','now') AS REAL));
    -- No REFERENCES: SQLite cannot add a NOT NULL foreign key column. Code
    -- refuses to delete a device that still has events.
    ALTER TABLE events ADD COLUMN device_id INTEGER NOT NULL DEFAULT 1;
    CREATE INDEX events_device ON events(device_id, start_ts);

    CREATE TABLE cats (
        id          INTEGER PRIMARY KEY,
        name        TEXT NOT NULL UNIQUE COLLATE NOCASE,
        description TEXT NOT NULL DEFAULT '',  -- how to tell this cat from the others, for the model
        photo       TEXT,                      -- reference photo, relative to DATA_DIR
        active      INTEGER NOT NULL DEFAULT 1,
        created_ts  REAL NOT NULL
    );
    -- The household so far had one cat, named in the settings.
    INSERT INTO cats(id, name, created_ts) VALUES (
        1,
        COALESCE((SELECT trim(value) FROM settings WHERE key = 'cat_name' AND trim(value) != ''),
                 'Polo'),
        CAST(strftime('%s','now') AS REAL));

    -- Which cat an event shows. NULL = not known, or no cat at the bowl.
    ALTER TABLE judgments ADD COLUMN cat_id INTEGER REFERENCES cats(id) ON DELETE SET NULL;
    ALTER TABLE judgments ADD COLUMN cat_note TEXT NOT NULL DEFAULT '';  -- the model's reason
    ALTER TABLE labels ADD COLUMN cat_id INTEGER REFERENCES cats(id) ON DELETE SET NULL;
    UPDATE judgments SET cat_id = 1
        WHERE run = 'production' AND error IS NULL AND label IN ('drinking','sniffing');
    UPDATE labels SET cat_id = 1 WHERE label IN ('drinking','sniffing');

    DROP VIEW event_effective;
    DROP VIEW event_verdict;
    CREATE VIEW event_verdict AS
        SELECT j.* FROM judgments j
        JOIN (SELECT MAX(id) AS id FROM judgments
              WHERE run = 'production' AND error IS NULL
              GROUP BY event_id) newest ON newest.id = j.id;
    -- As before, plus the device and the cat. A person's choice of cat wins
    -- over the model's; only a cat at the bowl (drinking, sniffing) has one.
    CREATE VIEW event_effective AS
        SELECT e.id AS event_id,
               e.device_id AS device_id,
               COALESCE(l.label, v.label) AS label,
               CASE WHEN l.event_id IS NOT NULL THEN l.drink_start_s ELSE v.drink_start_s END AS drink_start_s,
               CASE WHEN l.event_id IS NOT NULL THEN l.drink_end_s ELSE v.drink_end_s END AS drink_end_s,
               CASE WHEN l.event_id IS NOT NULL THEN 'human' ELSE 'model' END AS source,
               CASE WHEN COALESCE(l.label, v.label) IN ('drinking','sniffing')
                    THEN COALESCE(l.cat_id, v.cat_id) END AS cat_id
        FROM events e
        LEFT JOIN labels l ON l.event_id = e.id
        LEFT JOIN event_verdict v ON v.event_id = e.id
        WHERE COALESCE(l.label, v.label) IS NOT NULL;

    -- Sessions are now per cat and per device: two cats at two bowls at the
    -- same time are two sessions.
    ALTER TABLE sessions ADD COLUMN cat_id INTEGER;
    ALTER TABLE sessions ADD COLUMN device_id INTEGER NOT NULL DEFAULT 1;
    UPDATE sessions SET cat_id = 1;
    CREATE INDEX sessions_cat ON sessions(cat_id, start_ts);

    -- Things the owner should be told. A row is written once per occurrence:
    -- dedupe_key names the occurrence (e.g. 'low_intake:cat1:2026-12-15'), so
    -- checking again later adds nothing.
    CREATE TABLE alerts (
        id           INTEGER PRIMARY KEY,
        kind         TEXT NOT NULL,        -- low_intake | long_gap | camera_quiet | judging_stopped | weekly_report | test
        cat_id       INTEGER REFERENCES cats(id) ON DELETE SET NULL,
        device_id    INTEGER,
        dedupe_key   TEXT NOT NULL UNIQUE,
        title        TEXT NOT NULL,
        body         TEXT NOT NULL,
        created_ts   REAL NOT NULL,
        delivered_ts REAL,                 -- when it was last sent out; NULL = site only so far
        channels     TEXT NOT NULL DEFAULT '',  -- how it was sent: 'email', or empty
        error        TEXT,                 -- why sending failed, if it did
        seen_ts      REAL                  -- when someone opened it on the site
    );
    CREATE INDEX alerts_created ON alerts(created_ts);
    """,
]


def connect(path: Path | str | None = None) -> sqlite3.Connection:
    """Opens the database, creating and migrating it if needed."""
    path = Path(path) if path else config.DB_PATH
    if str(path) != ":memory:":
        path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 30000")
    if str(path) != ":memory:":
        _use_wal(conn)  # the worker and the website share the file
        # With WAL this cannot corrupt the file; a power cut may lose the last
        # commits. It saves an fsync per commit, which the SD card pays for.
        conn.execute("PRAGMA synchronous = NORMAL")
    migrate(conn)
    return conn


def _use_wal(conn: sqlite3.Connection, patience_s: float = 10.0) -> None:
    """Switching a new file to WAL needs the file to itself for a moment, and
    SQLite answers "locked" at once instead of waiting as it does for a write.
    That happens when two processes open a brand-new database together, so
    this waits for them."""
    deadline = time.monotonic() + patience_s
    while True:
        try:
            conn.execute("PRAGMA journal_mode = WAL")
            return
        except sqlite3.OperationalError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.05)


def schema_version(conn: sqlite3.Connection) -> int:
    return conn.execute("PRAGMA user_version").fetchone()[0]


def migrate(conn: sqlite3.Connection) -> None:
    """Brings the database up to the newest schema, one migration at a time.

    The worker and the website may both start on an old database at the same
    moment. Each migration takes the write lock before its first statement, so
    the second process waits; when its turn comes its copy of the migration
    fails on what already exists, and it sees from the version that the work
    is done."""
    while (version := schema_version(conn)) < len(MIGRATIONS):
        try:
            conn.executescript(f"BEGIN IMMEDIATE;\n{MIGRATIONS[version]}\n"
                               f"PRAGMA user_version = {version + 1};\nCOMMIT;")
        except sqlite3.Error:
            if conn.in_transaction:
                conn.rollback()
            if schema_version(conn) <= version:     # nobody else applied it: a real failure
                raise


def get_setting(conn: sqlite3.Connection, key: str, default: str | None = None) -> str | None:
    row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else default


def set_setting(conn: sqlite3.Connection, key: str, value: str) -> None:
    with conn:
        conn.execute("INSERT INTO settings(key, value) VALUES(?, ?) "
                     "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (key, value))


def set_status(conn: sqlite3.Connection, key: str, value: str) -> None:
    with conn:
        conn.execute("INSERT INTO status(key, value, updated_ts) VALUES(?, ?, ?) "
                     "ON CONFLICT(key) DO UPDATE SET value = excluded.value, "
                     "updated_ts = excluded.updated_ts", (key, value, time.time()))


def get_status(conn: sqlite3.Connection) -> dict[str, dict]:
    """All status rows as {key: {"value": ..., "updated_ts": ...}}."""
    return {r["key"]: {"value": r["value"], "updated_ts": r["updated_ts"]}
            for r in conn.execute("SELECT key, value, updated_ts FROM status")}
