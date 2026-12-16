"""Tests for polo.retention: what may be deleted from the SD card, and when."""

import json
import os
import time
from datetime import datetime, timedelta

import pytest

from polo import db, devices, ingest, retention, sessions

NOW = datetime(2026, 12, 20, 12, 0, 0).timestamp()
FRAME = 1000  # bytes per frame file in these tests


@pytest.fixture
def conn():
    ingest._seen.clear()
    retention._sizes.clear()
    c = db.connect(":memory:")
    yield c
    c.close()


def add_event(conn, data_dir, day, name, n=4, verdict=None, label=None):
    """An event folder of about n * FRAME bytes with its row; optionally a
    production verdict and a person's label."""
    folder = data_dir / "events" / day / name
    folder.mkdir(parents=True)
    for i in range(n):
        (folder / f"f_{i:04d}.jpg").write_bytes(b"x" * FRAME)
    start = datetime.strptime(f"{day} {name}", "%Y-%m-%d %H%M%S").timestamp()
    frames = [{"file": f"f_{i:04d}.jpg", "t": i * 0.5} for i in range(n)]
    event_id = conn.execute(
        "INSERT INTO events(path, started_at, ended_at, start_ts, end_ts, n_frames, frames, "
        "ingested_at) VALUES(?,?,?,?,?,?,?,?)",
        (f"events/{day}/{name}", "", "", start, start + n * 0.5, n, json.dumps(frames), 0)).lastrowid
    if verdict:
        conn.execute(
            "INSERT INTO judgments(event_id, run, model, prompt_id, thinking, label, created_ts) "
            "VALUES(?, 'production', 'm', 'p', 0, ?, 0)", (event_id, verdict))
    if label:
        conn.execute("INSERT INTO labels(event_id, label, source, updated_ts) "
                     "VALUES(?, ?, 'blind', 0)", (event_id, label))
    conn.commit()
    return event_id


def set_cap(conn, n_bytes):
    db.set_setting(conn, retention.SETTING_EVENTS_MAX_GB, repr(n_bytes / 1e9))


def kept(conn):
    """Names of the events that still have their frames, per the database."""
    return {r["path"].split("/")[-1] for r in conn.execute(
        "SELECT path FROM events WHERE frames != '[]'")}


def on_disk(data_dir):
    return {p.name for p in (data_dir / "events").glob("*/*")}


def add_heartbeats(data_dir, day, n=3):
    folder = data_dir / "heartbeat" / day
    folder.mkdir(parents=True)
    for i in range(n):
        (folder / f"{i:02d}0000.jpg").write_bytes(b"x" * FRAME)
    return folder


# -- defaults ---------------------------------------------------------------

def test_defaults_are_ten_gb_and_two_weeks(conn):
    assert retention.limits(conn) == (10_000_000_000, 14.0)


def test_nothing_is_deleted_from_events_under_the_default_cap(conn, tmp_path):
    add_event(conn, tmp_path, "2026-01-01", "080000", verdict="no_cat")   # nearly a year old
    add_event(conn, tmp_path, "2026-12-07", "080000", verdict="drinking")
    add_event(conn, tmp_path, "2026-12-07", "090000")
    before = retention.events_bytes(tmp_path)
    out = retention.run(conn, tmp_path, NOW)
    assert out["events_pruned"] == 0 and out["over_cap"] is False
    assert out["events_bytes"] == before == 12 * FRAME
    assert on_disk(tmp_path) == kept(conn) == {"080000", "090000"}


@pytest.mark.parametrize("value", ["abc", "-3", "nan", " "])
def test_unusable_settings_fall_back_to_the_defaults(conn, value):
    db.set_setting(conn, retention.SETTING_EVENTS_MAX_GB, value)
    db.set_setting(conn, retention.SETTING_HEARTBEAT_DAYS, value)
    assert retention.limits(conn) == (10_000_000_000, 14.0)


def test_limits_come_from_settings(conn):
    db.set_setting(conn, retention.SETTING_EVENTS_MAX_GB, "2.5")
    db.set_setting(conn, retention.SETTING_HEARTBEAT_DAYS, "3")
    assert retention.limits(conn) == (2_500_000_000, 3.0)


# -- heartbeats -------------------------------------------------------------

def test_old_heartbeat_days_are_deleted(conn, tmp_path):
    old = add_heartbeats(tmp_path, "2026-12-01")
    edge = add_heartbeats(tmp_path, "2026-12-06")    # its last hours are not 14 days old yet
    recent = add_heartbeats(tmp_path, "2026-12-19")
    other = tmp_path / "heartbeat" / "notes"
    other.mkdir()
    (other / "keep.txt").write_text("x")
    out = retention.run(conn, tmp_path, NOW)
    assert not old.exists()
    assert edge.exists() and recent.exists() and other.exists()
    assert out["heartbeat_days_deleted"] == 1 and out["bytes_freed"] == 3 * FRAME


def test_heartbeat_days_setting(conn, tmp_path):
    a = add_heartbeats(tmp_path, "2026-12-15")
    b = add_heartbeats(tmp_path, "2026-12-18")
    db.set_setting(conn, retention.SETTING_HEARTBEAT_DAYS, "0")   # keep everything
    retention.run(conn, tmp_path, NOW)
    assert a.exists() and b.exists()
    db.set_setting(conn, retention.SETTING_HEARTBEAT_DAYS, "3")
    retention.run(conn, tmp_path, NOW)
    assert not a.exists() and b.exists()


def test_no_data_folders_at_all(conn, tmp_path):
    out = retention.run(conn, tmp_path, NOW)
    assert out == {"heartbeat_days_deleted": 0, "events_pruned": 0, "bytes_freed": 0,
                   "events_bytes": 0, "over_cap": False, "parts_deleted": 0}


# -- events over the cap ------------------------------------------------------

def test_over_the_cap_oldest_non_drinking_events_go_first(conn, tmp_path):
    add_event(conn, tmp_path, "2026-12-01", "010000", verdict="drinking")
    add_event(conn, tmp_path, "2026-12-02", "020000", verdict="no_cat")
    add_event(conn, tmp_path, "2026-12-03", "030000", verdict="sniffing")
    add_event(conn, tmp_path, "2026-12-04", "040000", verdict="other")
    add_event(conn, tmp_path, "2026-12-05", "050000")                      # not judged yet
    set_cap(conn, 12 * FRAME)   # 20 frames on disk: two events must go
    out = retention.run(conn, tmp_path, NOW)

    assert out["events_pruned"] == 2 and out["bytes_freed"] == 8 * FRAME
    assert out["events_bytes"] == 12 * FRAME and out["over_cap"] is False
    assert kept(conn) == on_disk(tmp_path) == {"010000", "040000", "050000"}
    # The pruned events keep their rows and verdicts.
    row = conn.execute("SELECT * FROM events WHERE path LIKE '%020000'").fetchone()
    assert row["frames"] == "[]" and row["n_frames"] == 4
    assert conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 5
    assert conn.execute("SELECT COUNT(*) FROM judgments").fetchone()[0] == 4
    # Emptied day folders are removed.
    assert not (tmp_path / "events" / "2026-12-02").exists()


def test_drinking_goes_before_unjudged_and_only_when_needed(conn, tmp_path):
    add_event(conn, tmp_path, "2026-12-01", "010000")                      # not judged yet
    add_event(conn, tmp_path, "2026-12-02", "020000", verdict="drinking")
    add_event(conn, tmp_path, "2026-12-03", "030000", verdict="drinking")
    add_event(conn, tmp_path, "2026-12-04", "040000", verdict="no_cat")
    set_cap(conn, 8 * FRAME)
    retention.run(conn, tmp_path, NOW)
    assert kept(conn) == on_disk(tmp_path) == {"010000", "030000"}

    set_cap(conn, 2 * FRAME)    # now even the unjudged event has to go
    out = retention.run(conn, tmp_path, NOW)
    assert kept(conn) == on_disk(tmp_path) == set()
    assert out["events_bytes"] == 0 and out["over_cap"] is False


def test_labelled_events_are_never_touched(conn, tmp_path):
    add_event(conn, tmp_path, "2026-12-01", "010000", verdict="no_cat", label="no_cat")
    add_event(conn, tmp_path, "2026-12-02", "020000", verdict="other", label="drinking")
    add_event(conn, tmp_path, "2026-12-03", "030000", label="sniffing")
    add_event(conn, tmp_path, "2026-12-04", "040000", verdict="drinking")
    set_cap(conn, 1)            # an impossible cap
    out = retention.run(conn, tmp_path, NOW)
    assert kept(conn) == on_disk(tmp_path) == {"010000", "020000", "030000"}
    assert out["events_pruned"] == 1
    assert out["over_cap"] is True and out["events_bytes"] == 12 * FRAME


def test_cap_of_zero_means_never_delete(conn, tmp_path):
    add_event(conn, tmp_path, "2026-12-01", "010000", verdict="no_cat")
    db.set_setting(conn, retention.SETTING_EVENTS_MAX_GB, "0")
    out = retention.run(conn, tmp_path, NOW)
    assert out["events_pruned"] == 0 and out["over_cap"] is False
    assert on_disk(tmp_path) == {"010000"}


def test_open_and_unrecorded_folders_are_left_alone_but_counted(conn, tmp_path):
    add_event(conn, tmp_path, "2026-12-01", "010000", verdict="no_cat")
    for name in ("020000.open", "030000"):          # being written; not ingested yet
        folder = tmp_path / "events" / "2026-12-01" / name
        folder.mkdir()
        (folder / "f_0000.jpg").write_bytes(b"x" * FRAME)
    assert retention.events_bytes(tmp_path) == 6 * FRAME
    set_cap(conn, 1)
    out = retention.run(conn, tmp_path, NOW)
    assert on_disk(tmp_path) == {"020000.open", "030000"}
    assert out["events_bytes"] == 2 * FRAME and out["over_cap"] is True


def test_rows_with_strange_paths_delete_nothing(conn, tmp_path):
    outside = tmp_path / "precious"
    outside.mkdir()
    (outside / "file").write_bytes(b"x" * FRAME)
    add_event(conn, tmp_path, "2026-12-01", "010000", verdict="no_cat")
    for path in ("events/../precious", "../precious", "events/2026-12-01", "/etc",
                 "events/2026-12-01/..", "events/2026-12-01/010000/../../../precious"):
        conn.execute(
            "INSERT INTO events(path, started_at, ended_at, start_ts, end_ts, n_frames, frames, "
            "ingested_at) VALUES(?, '', '', 0, 1, 2, '[]', 0)", (path,))   # "pruned" rows
    conn.commit()
    retention.run(conn, tmp_path, NOW)
    assert (outside / "file").exists()
    assert on_disk(tmp_path) == {"010000"}


def test_interrupted_pruning_is_finished_on_the_next_run(conn, tmp_path):
    event_id = add_event(conn, tmp_path, "2026-12-01", "010000", verdict="no_cat")
    add_event(conn, tmp_path, "2026-12-02", "020000", verdict="no_cat")
    # As after a crash between marking the row and deleting the files.
    conn.execute("UPDATE events SET frames = '[]' WHERE id = ?", (event_id,))
    conn.commit()
    out = retention.run(conn, tmp_path, NOW)       # far under the default cap
    assert on_disk(tmp_path) == {"020000"}
    assert out["events_pruned"] == 1 and out["events_bytes"] == 4 * FRAME


def test_pruned_drinking_event_keeps_its_session_without_a_snapshot(conn, tmp_path):
    add_event(conn, tmp_path, "2026-12-01", "010000", verdict="drinking")
    sessions.rebuild(conn)
    assert conn.execute("SELECT snapshot FROM sessions").fetchone()[0] is not None
    set_cap(conn, 1)
    retention.run(conn, tmp_path, NOW)
    (session,) = conn.execute("SELECT * FROM sessions").fetchall()
    assert session["snapshot"] is None and session["duration_s"] == pytest.approx(2.0)


def test_pruned_events_are_not_ingested_again(conn, tmp_path):
    add_event(conn, tmp_path, "2026-12-01", "010000", verdict="no_cat")
    set_cap(conn, 1)
    retention.run(conn, tmp_path, NOW)
    assert ingest.scan(conn, tmp_path) == 0
    assert conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 1


# -- measuring ----------------------------------------------------------------

def test_event_sizes_measures_each_closed_folder_once(conn, tmp_path, monkeypatch):
    add_event(conn, tmp_path, "2026-12-01", "010000")
    add_event(conn, tmp_path, "2026-12-01", "020000", n=2)
    assert retention.event_sizes(tmp_path) == {"events/2026-12-01/010000": 4 * FRAME,
                                               "events/2026-12-01/020000": 2 * FRAME}
    measured = []
    real = retention._tree_bytes
    monkeypatch.setattr(retention, "_tree_bytes", lambda p: measured.append(p) or real(p))
    add_event(conn, tmp_path, "2026-12-02", "030000", n=1)
    assert retention.events_bytes(tmp_path) == 7 * FRAME
    assert [p.split("/")[-1] for p in measured] == ["030000"]


# -- events uploaded by other cameras -----------------------------------------

def add_device_event(conn, data_dir, device_id, day, name, n=4, verdict=None, label=None):
    """Like add_event, for an event a remote camera uploaded."""
    event_id = add_event(conn, data_dir, day, name, n=n, verdict=verdict, label=label)
    rel = f"devices/{device_id}/events/{day}/{name}"
    (data_dir / rel).parent.mkdir(parents=True, exist_ok=True)
    (data_dir / "events" / day / name).rename(data_dir / rel)
    conn.execute("UPDATE events SET path = ?, device_id = ? WHERE id = ?",
                 (rel, device_id, event_id))
    conn.commit()
    try:
        (data_dir / "events" / day).rmdir()
        (data_dir / "events").rmdir()
    except OSError:
        pass
    return event_id


def device_on_disk(data_dir):
    return {str(p.relative_to(data_dir)) for p in (data_dir / "devices").glob("*/events/*/*")}


def test_events_bytes_counts_every_cameras_events(conn, tmp_path):
    cam, _ = devices.register(conn, "Bedroom")
    add_event(conn, tmp_path, "2026-12-01", "010000", n=4)
    add_device_event(conn, tmp_path, cam, "2026-12-01", "020000", n=3)
    add_device_event(conn, tmp_path, cam + 5, "2026-12-02", "030000", n=2)   # whatever is on disk
    devices.heartbeat_file(tmp_path, cam).write_bytes(b"x" * FRAME)           # not an event
    (tmp_path / "devices" / "notes").mkdir()
    (tmp_path / "devices" / "notes" / "events").write_bytes(b"x" * FRAME)
    assert retention.event_sizes(tmp_path) == {
        "events/2026-12-01/010000": 4 * FRAME,
        f"devices/{cam}/events/2026-12-01/020000": 3 * FRAME,
        f"devices/{cam + 5}/events/2026-12-02/030000": 2 * FRAME}
    assert retention.events_bytes(tmp_path) == 9 * FRAME
    out = retention.run(conn, tmp_path, NOW)
    assert out["events_bytes"] == 9 * FRAME and out["events_pruned"] == 0


def test_events_bytes_with_only_uploaded_events(conn, tmp_path):
    cam, _ = devices.register(conn, "Bedroom")
    add_device_event(conn, tmp_path, cam, "2026-12-01", "020000", n=3)
    assert not (tmp_path / "events").exists()
    assert retention.events_bytes(tmp_path) == 3 * FRAME


def test_one_cap_covers_all_cameras_and_the_oldest_go_first(conn, tmp_path):
    cam, _ = devices.register(conn, "Bedroom")
    add_device_event(conn, tmp_path, cam, "2026-12-01", "010000", verdict="no_cat")
    add_event(conn, tmp_path, "2026-12-02", "020000", verdict="other")
    add_device_event(conn, tmp_path, cam, "2026-12-03", "030000", verdict="drinking")
    add_device_event(conn, tmp_path, cam, "2026-12-04", "040000", verdict="no_cat", label="no_cat")
    add_device_event(conn, tmp_path, cam, "2026-12-05", "050000", verdict="sniffing")
    add_event(conn, tmp_path, "2026-12-06", "060000", verdict="no_cat")
    set_cap(conn, 16 * FRAME)                     # room for four of the six
    out = retention.run(conn, tmp_path, NOW)
    # The two oldest that are neither drinking nor labelled: one of each camera.
    assert kept(conn) == {"030000", "040000", "050000", "060000"}
    assert on_disk(tmp_path) == {"060000"}
    assert device_on_disk(tmp_path) == {f"devices/{cam}/events/2026-12-0{d}/0{d}0000"
                                        for d in (3, 4, 5)}
    assert not (tmp_path / "devices" / str(cam) / "events" / "2026-12-01").exists()
    assert out["events_pruned"] == 2 and out["bytes_freed"] == 8 * FRAME
    assert out["events_bytes"] == 16 * FRAME and out["over_cap"] is False
    # The rows stay, with their camera.
    assert conn.execute("SELECT COUNT(*) FROM events WHERE device_id = ?", (cam,)).fetchone()[0] == 4
    # And the scan does not bring a pruned upload back.
    ingest._seen.clear()
    assert ingest.scan(conn, tmp_path) == 0


def test_an_upload_in_progress_is_counted_but_never_pruned(conn, tmp_path):
    cam, _ = devices.register(conn, "Bedroom")
    add_device_event(conn, tmp_path, cam, "2026-12-01", "010000", verdict="no_cat")
    part = tmp_path / "devices" / str(cam) / "events" / "2026-12-01" / "020000.part"
    part.mkdir()
    (part / "f_0000.jpg").write_bytes(b"x" * FRAME)
    # A row that claims the half-written folder must not get it deleted.
    conn.execute("INSERT INTO events(path, started_at, ended_at, start_ts, end_ts, n_frames, "
                 "frames, ingested_at, device_id) VALUES(?, '', '', 0, 1, 2, '[]', 0, ?)",
                 (f"devices/{cam}/events/2026-12-01/020000.part", cam))
    conn.commit()
    assert retention.events_bytes(tmp_path) == 5 * FRAME
    set_cap(conn, 1)
    out = retention.run(conn, tmp_path, NOW)
    assert device_on_disk(tmp_path) == {f"devices/{cam}/events/2026-12-01/020000.part"}
    assert out["parts_deleted"] == 0 and out["over_cap"] is True
    (part / "f_0001.jpg").write_bytes(b"x" * FRAME)            # it grows: measured again
    assert retention.events_bytes(tmp_path) == 2 * FRAME


def test_an_abandoned_upload_is_removed_after_a_day(conn, tmp_path):
    cam, _ = devices.register(conn, "Bedroom")
    add_device_event(conn, tmp_path, cam, "2026-12-01", "010000", verdict="drinking")
    day = tmp_path / "devices" / str(cam) / "events" / "2026-12-01"
    fresh, stale = day / "020000.part", day / "030000.part"
    for folder in (fresh, stale):
        folder.mkdir()
        (folder / "f_0000.jpg").write_bytes(b"x" * FRAME)
    local_part = tmp_path / "events" / "2026-12-01" / "040000.part"   # not an upload: not ours
    local_part.mkdir(parents=True)
    old = time.time() - retention.STALE_PART_S - 60
    os.utime(stale, (old, old))
    os.utime(local_part, (old, old))
    out = retention.run(conn, tmp_path, NOW)
    assert fresh.exists() and not stale.exists() and local_part.exists()
    assert (day / "010000").exists()
    assert out["parts_deleted"] == 1 and out["bytes_freed"] == FRAME
    assert out["events_pruned"] == 0


def test_rows_with_strange_device_paths_delete_nothing(conn, tmp_path):
    cam, _ = devices.register(conn, "Bedroom")
    outside = tmp_path / "precious"
    outside.mkdir()
    (outside / "file").write_bytes(b"x" * FRAME)
    devices.heartbeat_file(tmp_path, cam).parent.mkdir(parents=True)
    devices.heartbeat_file(tmp_path, cam).write_bytes(b"x" * FRAME)
    add_device_event(conn, tmp_path, cam, "2026-12-01", "010000", verdict="drinking", label="drinking")
    for path in (f"devices/{cam}", f"devices/{cam}/events", f"devices/{cam}/events/2026-12-01",
                 f"devices/{cam}/heartbeat.jpg", "devices/../precious", "devices/0/events/a/b",
                 f"devices/{cam}/events/../../precious", f"devices/{cam}/events/2026-12-01/..",
                 f"devices/{cam}/events/2026-12-01/010000/..", "devices/x/events/2026-12-01/010000",
                 f"devices/{cam}/../{cam}/events/2026-12-01/010000",
                 f"devices/{cam}/events/2026-12-01/010000.open"):
        conn.execute(
            "INSERT INTO events(path, started_at, ended_at, start_ts, end_ts, n_frames, frames, "
            "ingested_at) VALUES(?, '', '', 0, 1, 2, '[]', 0)", (path,))   # "pruned" rows
        assert retention._event_dir(tmp_path, path) is None, path
    conn.commit()
    retention.run(conn, tmp_path, NOW)
    assert (outside / "file").exists()
    assert devices.heartbeat_file(tmp_path, cam).exists()
    assert device_on_disk(tmp_path) == {f"devices/{cam}/events/2026-12-01/010000"}
