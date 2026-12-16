"""Tests for the Pi capture trigger, run on synthetic frames (no camera needed).

    python -m unittest discover tests
"""

import json
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pi"))
from capture import EventRecorder, Settings, replay  # noqa: E402

SIZE = (640, 480)
FPS = 2.0


def background() -> Image.Image:
    """A textured mid-grey floor."""
    texture = Image.effect_noise(SIZE, 40).filter(ImageFilter.GaussianBlur(3))
    return ImageChops.add(Image.new("L", SIZE, 150), texture, offset=-128)


def with_noise(img: Image.Image) -> Image.Image:
    """Adds fresh sensor noise, so no two frames are identical."""
    return ImageChops.add(img, Image.effect_noise(SIZE, 4), offset=-128)


def with_cat(img: Image.Image, x: int) -> Image.Image:
    """Draws a dark blob whose left edge is at x (off-frame when x >= 640)."""
    out = img.copy()
    ImageDraw.Draw(out).ellipse((x, 180, x + 170, 300), fill=45)
    return out


def run(frames: list[Image.Image], **overrides) -> list[dict]:
    """Feeds frames through the recorder and returns the saved events."""
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp) / "src", Path(tmp) / "out"
        src.mkdir()
        out.mkdir()
        for i, f in enumerate(frames):
            with_noise(f).convert("RGB").save(src / f"{i:05d}.jpg", quality=85)
        rec = EventRecorder(Settings(fps=FPS, heartbeat_min=0, min_free_gb=0, **overrides), out)
        ts = 0.0
        for path, ts in replay(src, FPS):
            rec.feed(path, ts)
        rec.close(ts, "shutdown")
        events = []
        for meta_file in sorted(out.glob("events/*/*/event.json")):
            meta = json.loads(meta_file.read_text())
            saved = sorted(p.name for p in meta_file.parent.glob("f_*.jpg"))
            assert saved == [f["file"] for f in meta["frames"]], "frames on disk match event.json"
            events.append(meta)
        assert not list(out.glob("events/*/*.open")), "no event left open"
        return events


def seconds(event: dict) -> float:
    """Length of a saved event."""
    return (datetime.fromisoformat(event["end"]) - datetime.fromisoformat(event["start"])).total_seconds()


class CaptureTrigger(unittest.TestCase):
    def setUp(self):
        self.bg = background()

    def test_empty_scene_saves_nothing(self):
        self.assertEqual(run([self.bg] * 60), [])

    def test_cat_that_holds_still_is_one_event(self):
        idle = [self.bg] * 10
        enters = [with_cat(self.bg, x) for x in (560, 420, 300)]
        drinks = [with_cat(self.bg, 250)] * 30  # 15 s without moving
        leaves = [with_cat(self.bg, x) for x in (380, 520)]
        events = run(idle + enters + drinks + leaves + [self.bg] * 20)

        self.assertEqual(len(events), 1)
        ev = events[0]
        self.assertEqual(ev["closed_by"], "quiet")
        self.assertLess(ev["frames"][0]["score"], 0.015, "starts with idle pre-roll frames")
        # The event runs from before the cat enters until after it has left...
        self.assertGreaterEqual(seconds(ev), len(enters + drinks + leaves) / FPS)
        # ...but of the 15 still seconds only the first 2 s and then one frame
        # every 5 s are saved.
        still = [f for f in ev["frames"] if f["score"] > 0.015]
        self.assertGreaterEqual(len(still), len(enters + leaves) + 4)
        self.assertLessEqual(len(still), len(enters + leaves) + 5 + 3 + 2)

    def test_every_frame_of_a_moving_cat_is_kept(self):
        moving = [with_cat(self.bg, 250 + 12 * (i % 3)) for i in range(40)]  # 20 s
        events = run([self.bg] * 10 + moving + [self.bg] * 20)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["closed_by"], "quiet")
        self.assertGreaterEqual(len(events[0]["frames"]), len(moving))

    def test_exposure_shift_is_ignored(self):
        brighter = self.bg.point(lambda v: min(255, v + 35))
        self.assertEqual(run([self.bg] * 10 + [brighter] * 40), [])

    def test_permanent_change_ends_when_the_scene_is_still(self):
        moved = with_cat(self.bg, 250)  # e.g. an object left in view, or a lamp switched on
        events = run([self.bg] * 10 + [moved] * 240)  # 2 minutes
        self.assertEqual(len(events), 1, "the changed scene became the background")
        ev = events[0]
        self.assertEqual(ev["closed_by"], "static")
        # Pre-roll, the change, and 2 s of the still scene: not 2 minutes of it.
        self.assertLessEqual(len(ev["frames"]), 4 + 2 + 5)
        self.assertLess(seconds(ev), 8)

    def test_cat_taken_into_the_background_then_leaving(self):
        enters = [with_cat(self.bg, x) for x in (560, 420, 300)]
        sleeps = [with_cat(self.bg, 250)] * 80  # 40 s without moving
        leaves = [with_cat(self.bg, x) for x in (380, 520)]
        events = run([self.bg] * 10 + enters + sleeps + leaves + [self.bg] * 160)
        # One event for the arrival, one for the departure. The empty scene
        # after it differs from the background with the cat in it, and must
        # not be recorded for two minutes.
        self.assertEqual([e["closed_by"] for e in events], ["static", "static"])
        self.assertLessEqual(len(events[1]["frames"]), 4 + len(leaves) + 5 + 2)

    def test_scene_that_keeps_moving_ends_at_the_cap(self):
        moving = [with_cat(self.bg, 250 + 12 * (i % 3)) for i in range(120)]
        events = run([self.bg] * 10 + moving, max_s=20)
        self.assertEqual(events[0]["closed_by"], "max_length")
        self.assertAlmostEqual(seconds(events[0]), 20, delta=3)

    def test_stillness_rule_can_be_switched_off(self):
        moved = with_cat(self.bg, 250)
        events = run([self.bg] * 10 + [moved] * 120, max_s=20, static_s=0)
        self.assertEqual(events[0]["closed_by"], "max_length")

    def test_two_visits_are_two_events(self):
        visit = [with_cat(self.bg, 250)] * 10
        gap = [self.bg] * 30  # 15 s apart
        events = run([self.bg] * 10 + visit + gap + visit + [self.bg] * 20)
        self.assertEqual(len(events), 2)


if __name__ == "__main__":
    unittest.main()
