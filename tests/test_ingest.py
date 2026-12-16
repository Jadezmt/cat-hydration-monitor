"""Tests for polo.ingest: turning event folders into rows of `events`."""

import json
import os
import time
from datetime import datetime, timedelta

import pytest

from polo import db, devices, ingest

T0 = datetime(2026, 12, 7, 22, 3, 27, 250000).astimezone()


def make_event(data_dir, day="2026-12-07", name="220327", n=6, start=T0, meta_text=None,
               closed_by="quiet"):
    """Writes an event folder the way pi/capture.py does."""
    folder = data_dir / "events" / day / name
    folder.mkdir(parents=True)
    frames = []
    for i in range(n):
        (folder / f"f_{i:04d}.jpg").write_bytes(b"jpeg")
        frames.append({"file": f"f_{i:04d}.jpg",
                       "time": (start + timedelta(seconds=i * 0.5)).isoformat(timespec="milliseconds"),
                       "score": round(0.01 * i, 4)})
    meta = {"start": frames[0]["time"] if frames else start.isoformat(),
            "end": (start + timedelta(seconds=(n - 1) * 0.5 + 0.004)).isoformat(timespec="milliseconds"),
            "trigger": start.isoformat(), "closed_by": closed_by,
            "peak_score": max((f["score"] for f in frames), default=0.0),
            "settings": {"fps": 2.0}, "frames": frames}
    if meta_text is None:
        meta_text = json.dumps(meta, indent=1)
    if meta_text is not False:
        (folder / "event.json").write_text(meta_text)
    return folder


def age(path, seconds=3600):
    """Makes a folder look as if it was last changed `seconds` ago."""
    t = time.time() - seconds
    os.utime(path, (t, t))


@pytest.fixture
def conn():
    c = db.connect(":memory:")
    yield c
    c.close()


@pytest.fixture(autouse=True)
def fresh_cache():
    ingest._seen.clear()


def rows(conn):
    return conn.execute("SELECT * FROM events ORDER BY start_ts").fetchall()


def test_scan_records_a_closed_event(conn, tmp_path):
    make_event(tmp_path, n=6)
    assert ingest.scan(conn, tmp_path) == 1
    (row,) = rows(conn)
    assert row["path"] == "events/2026-12-07/220327"
    assert row["n_frames"] == 6
    assert row["closed_by"] == "quiet"
    assert row["peak_score"] == pytest.approx(0.05)
    assert row["start_ts"] == pytest.approx(T0.timestamp())
    assert row["end_ts"] == pytest.approx(T0.timestamp() + 2.504)
    assert datetime.fromisoformat(row["started_at"]).timestamp() == pytest.approx(row["start_ts"])
    frames = json.loads(row["frames"])
    assert frames[0] == {"file": "f_0000.jpg", "t": 0.0}
    assert [f["t"] for f in frames] == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]


def test_scan_is_idempotent(conn, tmp_path):
    make_event(tmp_path, name="220327")
    make_event(tmp_path, name="221500", start=T0 + timedelta(minutes=12))
    assert ingest.scan(conn, tmp_path) == 2
    assert ingest.scan(conn, tmp_path) == 0
    ingest._seen.clear()  # as after a restart of the worker
    assert ingest.scan(conn, tmp_path) == 0
    assert len(rows(conn)) == 2


def test_scan_skips_open_folders_until_they_close(conn, tmp_path):
    folder = make_event(tmp_path, name="220327.open")
    age(folder.parent)
    assert ingest.scan(conn, tmp_path) == 0
    assert ingest.scan(conn, tmp_path) == 0
    folder.rename(folder.with_suffix(""))  # what capture.py does when the event ends
    assert ingest.scan(conn, tmp_path) == 1
    assert rows(conn)[0]["path"] == "events/2026-12-07/220327"


def test_scan_finds_new_events_on_later_days(conn, tmp_path):
    make_event(tmp_path, day="2026-12-07")
    age(tmp_path / "events" / "2026-12-07")
    assert ingest.scan(conn, tmp_path) == 1
    make_event(tmp_path, day="2026-12-08", name="070000", start=T0 + timedelta(hours=9))
    assert ingest.scan(conn, tmp_path) == 1
    assert [r["path"] for r in rows(conn)] == ["events/2026-12-07/220327",
                                               "events/2026-12-08/070000"]


def test_scan_does_not_reread_days_that_did_not_change(conn, tmp_path, monkeypatch):
    make_event(tmp_path, day="2026-12-06", name="100000", start=T0 - timedelta(days=1))
    make_event(tmp_path, day="2026-12-07")
    for day in (tmp_path / "events").iterdir():
        age(day)
    assert ingest.scan(conn, tmp_path) == 2

    listed = []
    real_scandir = os.scandir
    monkeypatch.setattr(ingest.os, "scandir", lambda p: listed.append(str(p)) or real_scandir(p))
    monkeypatch.setattr(ingest, "read_event", lambda p: pytest.fail("an old folder was re-read"))
    assert ingest.scan(conn, tmp_path) == 0
    assert listed == [str(tmp_path / "events")]  # only the list of days, no day folder


def test_scan_rereads_when_the_database_is_not_the_one_it_saw(conn, tmp_path):
    make_event(tmp_path)
    age(tmp_path / "events" / "2026-12-07")
    assert ingest.scan(conn, tmp_path) == 1
    other = db.connect(":memory:")
    assert ingest.scan(other, tmp_path) == 1
    other.close()


def test_scan_without_an_events_folder(conn, tmp_path):
    assert ingest.scan(conn, tmp_path) == 0


@pytest.mark.parametrize("meta_text", ["{ this is not json", "", '{"frames": "nope"}',
                                       '{"start": "x", "frames": [{"file": "f_0000.jpg"}]}'])
def test_broken_event_json_is_rebuilt_from_the_frames(conn, tmp_path, meta_text):
    make_event(tmp_path, n=5, meta_text=meta_text)
    make_event(tmp_path, name="221500", start=T0 + timedelta(minutes=12))
    assert ingest.scan(conn, tmp_path) == 2  # the broken one does not stop the good one
    broken = conn.execute("SELECT * FROM events WHERE path LIKE '%220327'").fetchone()
    assert broken["n_frames"] == 5
    assert broken["closed_by"] is None and broken["peak_score"] is None
    assert broken["start_ts"] == pytest.approx(datetime(2026, 12, 7, 22, 3, 27).timestamp())
    assert broken["end_ts"] - broken["start_ts"] == pytest.approx(2.0)
    assert [f["t"] for f in json.loads(broken["frames"])] == [0.0, 0.5, 1.0, 1.5, 2.0]
    assert ingest.scan(conn, tmp_path) == 0


def test_folder_with_nothing_usable_is_skipped_once(conn, tmp_path, caplog):
    make_event(tmp_path, n=0, meta_text="garbage")
    make_event(tmp_path, name="not-a-time", n=3, meta_text="garbage")
    with caplog.at_level("WARNING", logger="polo.ingest"):
        assert ingest.scan(conn, tmp_path) == 0
        first = len(caplog.records)
        assert ingest.scan(conn, tmp_path) == 0
    assert first == 2 and len(caplog.records) == 2  # complained once per folder, not per scan
    assert rows(conn) == []


def test_closed_folder_still_arriving_is_left_for_later(conn, tmp_path):
    folder = make_event(tmp_path, n=3, meta_text=False)  # frames copied, event.json not yet
    assert ingest.scan(conn, tmp_path) == 0
    (folder / "event.json").write_text(json.dumps({
        "start": T0.isoformat(), "end": (T0 + timedelta(seconds=1)).isoformat(),
        "closed_by": "quiet", "peak_score": 0.1,
        "frames": [{"file": f"f_{i:04d}.jpg", "time": (T0 + timedelta(seconds=i * 0.5)).isoformat()}
                   for i in range(3)]}))
    assert ingest.scan(conn, tmp_path) == 1
    assert rows(conn)[0]["closed_by"] == "quiet"


def test_old_folder_without_event_json_is_rebuilt(conn, tmp_path):
    folder = make_event(tmp_path, n=3, meta_text=False)
    age(folder)
    assert ingest.scan(conn, tmp_path) == 1
    assert rows(conn)[0]["n_frames"] == 3


def test_read_event_matches_capture_output(tmp_path):
    """The real capture script's event.json is what read_event has to understand."""
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "pi"))
    import capture

    out = tmp_path / "out"
    out.mkdir()
    rec = capture.EventRecorder(capture.Settings(), out)
    src = tmp_path / "frame.jpg"
    src.write_bytes(b"jpeg")
    ts = T0.timestamp()
    assert rec._open(ts)
    for i in range(4):
        rec._save(src, ts + i * 0.5, 0.02 * i)
    rec.close(ts + 1.5, "quiet")

    (folder,) = [p for p in (out / "events").rglob("*") if p.is_dir() and p.parent.name != "events"]
    ev = ingest.read_event(folder)
    assert ev["rebuilt"] is False
    assert ev["n_frames"] == 4 and ev["closed_by"] == "quiet"
    assert ev["start_ts"] == pytest.approx(ts, abs=0.001)
    assert ev["end_ts"] == pytest.approx(ts + 1.5, abs=0.001)
    assert ev["peak_score"] == pytest.approx(0.06)
    assert [f["t"] for f in ev["frames"]] == [0.0, 0.5, 1.0, 1.5]
    assert ev["scores"] == pytest.approx([0.0, 0.02, 0.04, 0.06])


# -- events uploaded by other cameras -----------------------------------------

def make_device_event(data_dir, device_id, **kwargs):
    """An event folder where the API stores a remote camera's upload."""
    return make_event(data_dir / "devices" / str(device_id), **kwargs)


def test_the_local_scan_records_events_as_device_one(conn, tmp_path):
    make_event(tmp_path)
    ingest.scan(conn, tmp_path)
    (row,) = rows(conn)
    assert row["device_id"] == devices.LOCAL_DEVICE_ID
    assert devices.get(conn, 1)["last_event_ts"] == pytest.approx(row["start_ts"])


def test_scan_records_uploaded_folders_with_their_camera(conn, tmp_path):
    cam, _ = devices.register(conn, "Bedroom")
    other, _ = devices.register(conn, "Kitchen")
    make_event(tmp_path, name="220327")
    make_device_event(tmp_path, cam, name="220327")             # the same moment at another bowl
    make_device_event(tmp_path, cam, name="221500", start=T0 + timedelta(minutes=12))
    make_device_event(tmp_path, other, day="2026-12-08", name="070000",
                      start=T0 + timedelta(hours=9))
    assert ingest.scan(conn, tmp_path) == 4
    assert {(r["path"], r["device_id"]) for r in rows(conn)} == {
        ("events/2026-12-07/220327", 1),
        (f"devices/{cam}/events/2026-12-07/220327", cam),
        (f"devices/{cam}/events/2026-12-07/221500", cam),
        (f"devices/{other}/events/2026-12-08/070000", other)}
    assert devices.get(conn, cam)["last_event_ts"] == pytest.approx(
        (T0 + timedelta(minutes=12)).timestamp())
    assert ingest.scan(conn, tmp_path) == 0
    ingest._seen.clear()
    assert ingest.scan(conn, tmp_path) == 0


def test_scan_ignores_uploads_in_progress(conn, tmp_path):
    cam, _ = devices.register(conn, "Bedroom")
    folder = make_device_event(tmp_path, cam, name="220327.part")
    age(folder.parent)
    assert ingest.scan(conn, tmp_path) == 0
    assert ingest.scan(conn, tmp_path) == 0
    folder.rename(folder.with_suffix(""))                       # what the API does at the end
    assert ingest.scan(conn, tmp_path) == 1
    assert rows(conn)[0]["path"] == f"devices/{cam}/events/2026-12-07/220327"


def test_scan_ignores_folders_of_cameras_that_do_not_exist(conn, tmp_path):
    cam, _ = devices.register(conn, "Bedroom")
    make_device_event(tmp_path, cam + 7)                        # no such camera
    make_event(tmp_path / "devices" / "notes")
    make_event(tmp_path / "devices" / "1")                      # the local camera is not a remote one
    assert ingest.scan(conn, tmp_path) == 0
    assert rows(conn) == []


def test_scan_does_not_reread_uploaded_days_that_did_not_change(conn, tmp_path, monkeypatch):
    cam, _ = devices.register(conn, "Bedroom")
    make_device_event(tmp_path, cam)
    make_event(tmp_path)
    for day in (tmp_path / "events", tmp_path / "devices" / str(cam) / "events"):
        age(day / "2026-12-07")
    assert ingest.scan(conn, tmp_path) == 2

    listed = []
    real_scandir = os.scandir
    monkeypatch.setattr(ingest.os, "scandir", lambda p: listed.append(str(p)) or real_scandir(p))
    monkeypatch.setattr(ingest, "read_event", lambda p: pytest.fail("an old folder was re-read"))
    assert ingest.scan(conn, tmp_path) == 0
    # Only the two lists of days, no day folder.
    assert listed == [str(tmp_path / "events"), str(tmp_path / "devices" / str(cam) / "events")]


def test_record_adds_each_event_once(conn, tmp_path):
    cam, _ = devices.register(conn, "Bedroom")
    folder = make_device_event(tmp_path, cam)
    ev = ingest.read_event(folder)
    path = f"devices/{cam}/events/2026-12-07/220327"
    assert ingest.record(conn, [(path, ev, cam)], now=123.0) == 1
    assert ingest.record(conn, [(path, ev, cam)], now=456.0) == 0
    (row,) = rows(conn)
    assert (row["device_id"], row["ingested_at"], row["n_frames"]) == (cam, 123.0, 6)
    # last_event_ts only ever moves forward.
    earlier = dict(ev, start_ts=ev["start_ts"] - 3600)
    assert ingest.record(conn, [(path + "x", earlier, cam)]) == 1
    assert devices.get(conn, cam)["last_event_ts"] == pytest.approx(ev["start_ts"])


def test_device_events_folder():
    assert ingest.device_events(1) == "events"
    assert ingest.device_events(12) == "devices/12/events"


def test_parse_meta_is_strict_where_read_event_is_forgiving(tmp_path):
    """read_event rebuilds a broken local folder from its frames; an upload
    with the same event.json is refused instead (polo/web/api.py)."""
    folder = make_event(tmp_path, n=3, meta_text='{"frames": "nope"}')
    assert ingest.read_event(folder)["rebuilt"] is True
    for bad in ({}, {"frames": "nope"}, {"frames": [{"file": "f_0000.jpg"}]},
                {"frames": [{"file": "f_0000.jpg", "time": "yesterday"}]}, {"frames": [7]}):
        with pytest.raises((ValueError, KeyError, TypeError, AttributeError)):
            ingest.parse_meta(bad)
    with pytest.raises(ingest.BadEvent):
        ingest.parse_meta({"frames": []})
    good = json.loads(make_event(tmp_path, name="230000", n=2).joinpath("event.json").read_text())
    assert ingest.parse_meta(good)["n_frames"] == 2
