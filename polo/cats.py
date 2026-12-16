"""The cats of the household, and which one an event shows.

Owned by the cats feature. The worker calls `after_verdict` right after it has
stored a usable production verdict and before sessions are rebuilt.

Two parts:

- The list of cats (table `cats`): add, rename, describe, give a reference
  photo, take out of the household. A cat that has history is deactivated
  rather than deleted, so its past drinks keep their name.
- The identity step. With one active cat every drink is that cat's and the
  model is not asked. With two or more, the model is asked which cat it is in
  a second call of its own, after the drinking verdict. It answers yes or no
  for each cat, and the cat is known only when exactly one answer is yes.
  Anything else, and anything that goes wrong, leaves the cat unknown: an
  unidentified drink is shown as such on the site and a person can say whose
  it was, whereas a wrong guess would quietly spoil one cat's numbers.

The model goes by words: the owner's description of each cat, or, where there
is none, the words the model itself found for the cat's reference photo
(`describe_photo`, one call per photo, kept in the settings table). The photo
is not sent along with the question. Both choices were made on real frames
(2026-12-15, 36 events of the one grey cat that really lives here, both
models); see the notes in the prompt section.
"""

from __future__ import annotations

import io
import json
import logging
import secrets
import sqlite3
import time
from pathlib import Path

from PIL import Image, ImageOps

from . import db

log = logging.getLogger("polo.cats")

# Only an event with a cat at the bowl has a cat (see the view event_effective).
AT_BOWL = ("drinking", "sniffing")

NAME_MAX = 30
DESCRIPTION_MAX = 300
# Each active cat adds a description and a photo to the identity question.
MAX_ACTIVE = 6
PHOTO_DIR = "cats"                # under DATA_DIR; served by /media
PHOTO_MAX_SIDE = 640
PHOTO_MAX_BYTES = 12 * 1024 * 1024
PHOTO_MAX_PIXELS = 50_000_000     # refuse to decode anything larger
PHOTO_FORMATS = ("JPEG", "PNG", "WEBP", "MPO")

# --------------------------------------------------------------------------
# IDENTITY PROMPT TEXT
#
# Everything the model is told when it is asked which cat an event shows.
# This is a second call, separate from the drinking verdict, on purpose: the
# model comparison showed that lengthening the drinking prompt turned 0 false
# alarms into 15, so the validated drinking prompt in polo.judge
# (frame-short-v1) is never touched or extended from here.
#
# The answer format is stated in the prompt as well as in the schema, because
# the model never sees the schema (see polo.judge), and the note comes before
# the answers so that they can use it.
#
# What trying it on real frames showed (2026-12-15; the frames all show the
# household's one grey cat, the other cats were made up):
#
# - which-cat-v1 sent each reference photo along with the frames and asked for
#   one choice, "A, B or unknown". With a cat that had a photo but no
#   description, qwen3.5:4b answered "unknown" for every event: it saw a grey
#   cat and did not match it to the photo. With per-cat answers and the photos
#   still attached, both models described the reference photo as if it were
#   the cat at the bowl. So photos are not sent with the question. Each photo
#   is put into words once (PHOTO_WORDS_*) and the words are used instead.
# - Asked for one choice, qwen3.5:2b guessed when no cat fitted. Asked yes or
#   no for each cat, it did not. The code, not the model, turns the answers
#   into a cat: exactly one yes.
# --------------------------------------------------------------------------

IDENTITY_PROMPT_ID = "which-cat-v2"

IDENTITY_INTRO = (
    "More than one cat lives in this home. For each cat described below, decide whether it "
    "is the cat at the water bowl.")
# One line per cat that has words to go by.
IDENTITY_CAT = "Cat {key} is called {name}. It looks like this: {description}"
IDENTITY_FRAMES_ONE = (
    "The photo was taken by the camera at the water bowl and shows the cat to identify.")
IDENTITY_FRAMES_MANY = (
    "The {n} photos were taken by the camera at the water bowl within one visit and show "
    "the cat to identify.")
IDENTITY_RULE = (
    "Compare the cat in the photos with each description: coat colour and pattern first, "
    "then markings and size. Say yes for a cat only if the cat at the bowl fits its "
    "description. Say no for every cat if the photos do not show enough of the cat to tell, "
    "or if it fits none of them.")
IDENTITY_ANSWER = (
    'Answer with JSON only: {{"note": "<one short sentence: the coat colour and pattern of '
    'the cat at the bowl>", {answers}}}')
IDENTITY_ANSWER_CAT = '"{key}": "<yes or no: is it {name}?>"'

# Putting a reference photo into words, once per photo.
PHOTO_WORDS_PROMPT_ID = "cat-photo-words-v1"
PHOTO_WORDS_PROMPT = (
    "This is a photo of a pet cat. Describe the cat's coat so that it can be told from other "
    "cats: its colour, its pattern (plain, striped, patched), and any markings. Do not "
    "describe the room or the pose.\n"
    'Answer with JSON only: {"coat": "<one short sentence>"}')

# --------------------------------------------------------------------------

# Frames of the event sent with the question.
IDENTITY_FRAMES = 3
IDENTITY_TIMEOUT_S = 60.0
CAT_NOTE_MAX = 200
# cat_note when the model was not, or could not be, asked. The site shows
# these words; the part after the colon is the reason.
NOT_ASKED = "not asked: "
NO_REASON = "no reason given"
# Settings key holding the words for a cat's reference photo, as JSON:
# {"photo": <the photo they describe>, "words": ..., "model": ...}.
PHOTO_WORDS_KEY = "cat_photo_words:{cat_id}"
PHOTO_WORDS_TIMEOUT_S = 30.0


class CatError(ValueError):
    """A change to the list of cats that cannot be made; the text is for the owner."""


# --- the list of cats -------------------------------------------------------

def all_cats(conn: sqlite3.Connection) -> list[dict]:
    """Every cat, the active ones first, each in the order they were added."""
    return [dict(r) for r in conn.execute(
        "SELECT id, name, description, photo, active, created_ts FROM cats "
        "ORDER BY active DESC, id")]


def active_cats(conn: sqlite3.Connection) -> list[dict]:
    return [c for c in all_cats(conn) if c["active"]]


def get(conn: sqlite3.Connection, cat_id: int) -> dict | None:
    row = conn.execute("SELECT id, name, description, photo, active, created_ts FROM cats "
                       "WHERE id = ?", (cat_id,)).fetchone()
    return dict(row) if row else None


def _need(conn: sqlite3.Connection, cat_id: int) -> dict:
    cat = get(conn, cat_id)
    if cat is None:
        raise CatError("That cat does not exist.")
    return cat


def clean_name(name: str) -> str:
    name = " ".join((name or "").split())
    if not 1 <= len(name) <= NAME_MAX:
        raise CatError(f"The cat's name should be 1 to {NAME_MAX} characters.")
    return name


def clean_description(description: str) -> str:
    description = " ".join((description or "").split())
    if len(description) > DESCRIPTION_MAX:
        raise CatError(f"Keep the description under {DESCRIPTION_MAX} characters.")
    return description


def _check_room(conn: sqlite3.Connection) -> None:
    if conn.execute("SELECT COUNT(*) FROM cats WHERE active = 1").fetchone()[0] >= MAX_ACTIVE:
        raise CatError(f"There can be at most {MAX_ACTIVE} cats.")


def add(conn: sqlite3.Connection, name: str, description: str = "") -> int:
    name, description = clean_name(name), clean_description(description)
    _check_room(conn)
    try:
        with conn:
            return conn.execute(
                "INSERT INTO cats(name, description, created_ts) VALUES(?,?,?)",
                (name, description, time.time())).lastrowid
    except sqlite3.IntegrityError:
        raise CatError(f"There is already a cat called {name}.") from None


def update(conn: sqlite3.Connection, cat_id: int, name: str | None = None,
           description: str | None = None) -> bool:
    """Renames and/or describes a cat. Writes only when something changed;
    returns whether it did."""
    cat = _need(conn, cat_id)
    new_name = cat["name"] if name is None else clean_name(name)
    new_description = cat["description"] if description is None \
        else clean_description(description)
    if (new_name, new_description) == (cat["name"], cat["description"]):
        return False
    try:
        with conn:
            conn.execute("UPDATE cats SET name = ?, description = ? WHERE id = ?",
                         (new_name, new_description, cat_id))
    except sqlite3.IntegrityError:
        raise CatError(f"There is already a cat called {new_name}.") from None
    return True


def _delete_file(data_dir: Path, rel_path: str | None) -> None:
    if not rel_path:
        return
    root = (Path(data_dir) / PHOTO_DIR).resolve()
    try:
        target = (Path(data_dir) / rel_path).resolve()
        if target.is_relative_to(root) and target.is_file():
            target.unlink()
    except OSError:
        pass


def set_photo(conn: sqlite3.Connection, data_dir: Path | str, cat_id: int,
              data: bytes) -> str:
    """Stores `data` (an uploaded image file) as the cat's reference photo and
    returns its path relative to DATA_DIR.

    The upload is decoded, turned upright, shrunk to at most PHOTO_MAX_SIDE on
    its long side and re-encoded as JPEG, so what is kept is small, is really
    an image, and carries none of the original's metadata (a phone photo
    records where it was taken). The file name changes with every upload
    because /media lets browsers keep images for a week.
    """
    _need(conn, cat_id)
    if not data:
        raise CatError("Choose a photo to upload.")
    if len(data) > PHOTO_MAX_BYTES:
        raise CatError(f"That file is too large (at most {PHOTO_MAX_BYTES // (1024 * 1024)} MB).")
    try:
        with Image.open(io.BytesIO(data)) as im:
            if im.format not in PHOTO_FORMATS:
                raise CatError("Use a JPEG, PNG or WebP photo.")
            if im.width * im.height > PHOTO_MAX_PIXELS:
                raise CatError("That photo has too many pixels.")
            im = ImageOps.exif_transpose(im)
            im = im.convert("RGB")
            im.thumbnail((PHOTO_MAX_SIDE, PHOTO_MAX_SIDE), Image.LANCZOS)
            out = io.BytesIO()
            im.save(out, "JPEG", quality=85)
    except CatError:
        raise
    except Exception:  # Pillow raises many kinds of error for a broken or disguised file
        raise CatError("That file is not a photo this site can read.") from None

    data_dir = Path(data_dir)
    rel_path = f"{PHOTO_DIR}/cat-{cat_id}-{secrets.token_hex(4)}.jpg"
    (data_dir / PHOTO_DIR).mkdir(parents=True, exist_ok=True)
    (data_dir / rel_path).write_bytes(out.getvalue())
    old = conn.execute("SELECT photo FROM cats WHERE id = ?", (cat_id,)).fetchone()["photo"]
    with conn:
        conn.execute("UPDATE cats SET photo = ? WHERE id = ?", (rel_path, cat_id))
        _forget_photo_words(conn, cat_id)       # they described the old photo
    _delete_file(data_dir, old)
    return rel_path


def clear_photo(conn: sqlite3.Connection, data_dir: Path | str, cat_id: int) -> None:
    cat = _need(conn, cat_id)
    if cat["photo"]:
        with conn:
            conn.execute("UPDATE cats SET photo = NULL WHERE id = ?", (cat_id,))
            _forget_photo_words(conn, cat_id)
        _delete_file(Path(data_dir), cat["photo"])


def has_history(conn: sqlite3.Connection, cat_id: int) -> bool:
    """Whether anything recorded names this cat."""
    return any(conn.execute(f"SELECT 1 FROM {table} WHERE cat_id = ? LIMIT 1",
                            (cat_id,)).fetchone()
               for table in ("judgments", "labels", "alerts"))


def remove(conn: sqlite3.Connection, data_dir: Path | str, cat_id: int) -> str:
    """Takes a cat out of the household. A cat with history is deactivated and
    keeps its row, name and photo, so its past drinks still say whose they
    were; a cat nothing refers to is deleted. Returns "deactivated" or
    "deleted". The last active cat cannot be removed: the site is about a cat.
    """
    cat = _need(conn, cat_id)
    if cat["active"] and conn.execute(
            "SELECT COUNT(*) FROM cats WHERE active = 1").fetchone()[0] <= 1:
        raise CatError("This is the only cat. Rename it instead, or add the other cat first.")
    if has_history(conn, cat_id):
        if cat["active"]:
            with conn:
                conn.execute("UPDATE cats SET active = 0 WHERE id = ?", (cat_id,))
        return "deactivated"
    with conn:
        conn.execute("DELETE FROM cats WHERE id = ?", (cat_id,))
        _forget_photo_words(conn, cat_id)
    _delete_file(Path(data_dir), cat["photo"])
    return "deleted"


def reactivate(conn: sqlite3.Connection, cat_id: int) -> None:
    cat = _need(conn, cat_id)
    if not cat["active"]:
        _check_room(conn)
        with conn:
            conn.execute("UPDATE cats SET active = 1 WHERE id = ?", (cat_id,))


# --- which cat is it? -------------------------------------------------------

def identity_frames(verdict_label: str | None, frame_labels: list[dict],
                    frames_used: list[str], n: int = IDENTITY_FRAMES) -> list[str]:
    """File names of at most `n` frames to show the model: the ones the verdict
    itself labelled with the event's label (they show the cat at the bowl),
    spread over the event. Falls back to any frame with a cat at the bowl, then
    to the frames the verdict was made from."""
    labelled = [f for f in frame_labels or [] if isinstance(f, dict) and f.get("file")]
    files = [f["file"] for f in labelled if f.get("label") == verdict_label] \
        or [f["file"] for f in labelled if f.get("label") in AT_BOWL] \
        or [f for f in frames_used or [] if isinstance(f, str)]
    if len(files) <= n:
        return files
    if n == 1:
        return [files[len(files) // 2]]
    return [files[round(i * (len(files) - 1) / (n - 1))] for i in range(n)]


# -- a reference photo, in words

def _forget_photo_words(conn: sqlite3.Connection, cat_id: int) -> None:
    conn.execute("DELETE FROM settings WHERE key = ?", (PHOTO_WORDS_KEY.format(cat_id=cat_id),))


def photo_words(conn: sqlite3.Connection, cat: dict) -> str:
    """The words the model found for the cat's current reference photo, or ""
    when it has no photo or the photo has not been described yet."""
    if not cat.get("photo"):
        return ""
    try:
        kept = json.loads(db.get_setting(conn, PHOTO_WORDS_KEY.format(cat_id=cat["id"])) or "{}")
    except ValueError:
        return ""
    if not isinstance(kept, dict) or kept.get("photo") != cat["photo"]:
        return ""
    return str(kept.get("words") or "")


def describe_photo(conn: sqlite3.Connection, data_dir: Path | str, cat: dict, ask_fn, *,
                   model: str, ollama_url: str,
                   timeout_s: float = PHOTO_WORDS_TIMEOUT_S) -> str:
    """Has the model put the cat's reference photo into words (one call),
    keeps the words and returns them. Raises whatever `ask_fn` raises, and
    ValueError when the answer has no words."""
    reply = ask_fn(model, PHOTO_WORDS_PROMPT, [Path(data_dir) / cat["photo"]],
                   {"type": "object", "properties": {"coat": {"type": "string"}},
                    "required": ["coat"]},
                   ollama_url=ollama_url, timeout_s=timeout_s)
    words = " ".join(str((reply if isinstance(reply, dict) else {}).get("coat") or "").split())
    if not words:
        raise ValueError("the answer does not describe the photo")
    words = words[:DESCRIPTION_MAX]
    db.set_setting(conn, PHOTO_WORDS_KEY.format(cat_id=cat["id"]), json.dumps(
        {"photo": cat["photo"], "words": words, "model": model}))
    return words


def words_for(conn: sqlite3.Connection, cat: dict) -> str:
    """How the cat is described to the model: in the owner's words, else in
    the words found for its reference photo, else not at all ("")."""
    return cat["description"] or photo_words(conn, cat)


# -- the question

def identity_question(cats: list[dict], n_frames: int) -> tuple[str, dict, dict[str, int]]:
    """The question for `cats` (each with a non-empty "description": the words
    to recognise it by) and `n_frames` frames of the event.
    Returns (prompt, answer schema, {answer key: cat id})."""
    keys = {chr(ord("A") + i): cat for i, cat in enumerate(cats)}
    lines = [IDENTITY_INTRO]
    for key, cat in keys.items():
        text = cat["description"].rstrip()
        lines.append(IDENTITY_CAT.format(
            key=key, name=cat["name"],
            description=text if text.endswith((".", "!", "?")) else text + "."))
    lines.append(IDENTITY_FRAMES_ONE if n_frames == 1 else IDENTITY_FRAMES_MANY.format(n=n_frames))
    lines.append(IDENTITY_RULE)
    lines.append(IDENTITY_ANSWER.format(answers=", ".join(
        IDENTITY_ANSWER_CAT.format(key=key, name=cat["name"]) for key, cat in keys.items())))
    schema = {
        "type": "object",
        "properties": {"note": {"type": "string"},
                       **{key: {"type": "string", "enum": ["yes", "no"]} for key in keys}},
        "required": ["note", *keys],
    }
    return "\n".join(lines), schema, {key: cat["id"] for key, cat in keys.items()}


def identify(ask_fn, cats: list[dict], data_dir: Path | str, event_path: str,
             frames: list[str], *, model: str, ollama_url: str,
             timeout_s: float = IDENTITY_TIMEOUT_S) -> tuple[int | None, str]:
    """Asks the model which of `cats` the frames show; each cat's
    "description" must hold the words to recognise it by. Returns (cat id, or
    None for "cannot tell"; the model's one-line note). The cat is the one the
    model said yes to, if it said yes to exactly one. Raises whatever `ask_fn`
    raises, and ValueError for an answer that is not yes or no for every cat."""
    data_dir = Path(data_dir)
    prompt, schema, by_key = identity_question(cats, len(frames))
    reply = ask_fn(model, prompt, [data_dir / event_path / f for f in frames], schema,
                   ollama_url=ollama_url, timeout_s=timeout_s)
    if not isinstance(reply, dict):
        raise ValueError("the answer is not a JSON object")
    answers = {key: str(reply.get(key) or "").strip().lower() for key in by_key}
    if any(answer not in ("yes", "no") for answer in answers.values()):
        raise ValueError(f"the answer is not yes or no for every cat: {answers}")
    # Never empty: a cat_note is how the site knows the model was asked.
    note = " ".join(str(reply.get("note") or "").split())[:CAT_NOTE_MAX] or NO_REASON
    fits = [key for key, answer in answers.items() if answer == "yes"]
    if len(fits) == 1:
        return by_key[fits[0]], note
    if len(fits) > 1:
        names = " and ".join(c["name"] for key, c in zip(by_key, cats) if key in fits)
        note = f"{note} (fits {names} alike)"[:CAT_NOTE_MAX]
    return None, note


def _store(conn: sqlite3.Connection, judgment_id: int, cat_id: int | None, note: str) -> None:
    with conn:
        conn.execute("UPDATE judgments SET cat_id = ?, cat_note = ? WHERE id = ?",
                     (cat_id, note[:CAT_NOTE_MAX], judgment_id))


def after_verdict(worker, event, judgment_id: int, verdict) -> None:
    """Sets judgments.cat_id (and cat_note) for the stored verdict when it
    shows a cat at the bowl. `event` is the worker's queue row (id, path).

    Never raises: whatever goes wrong, the verdict stays and the cat stays
    unknown (NULL), with the reason in cat_note.
    """
    try:
        if verdict.label not in AT_BOWL:
            return
        conn = worker.conn
        cats = active_cats(conn)
        if not cats:
            return
        if len(cats) == 1:
            # Whose drink it is, is not a question: no model call.
            _store(conn, judgment_id, cats[0]["id"], "")
            return
        data_dir = Path(worker.data_dir)
        model = worker.settings().model
        # The words for each cat. A photo that has not been put into words yet
        # (the PC was off when it was uploaded) is described now, once.
        described, trouble = [], ""
        for c in cats:
            words = words_for(conn, c)
            if not words and c["photo"] and (data_dir / c["photo"]).is_file():
                try:
                    words = describe_photo(conn, data_dir, c, worker.ask_fn, model=model,
                                           ollama_url=worker.ollama_url)
                except Exception as e:
                    trouble = f"; the photo of {c['name']} could not be described: {e}"
                    log.warning("could not put the photo of %s into words: %s", c["name"], e)
            if words:
                described.append({**c, "description": words})
        if not described:
            _store(conn, judgment_id, None, NOT_ASKED + " ".join(
                ("the cats have no description to tell them apart by" + trouble).split()))
            return
        frames = [f for f in identity_frames(verdict.label, verdict.frame_labels,
                                             verdict.frames_used)
                  if (data_dir / event["path"] / f).is_file()]
        if not frames:
            _store(conn, judgment_id, None, NOT_ASKED + "the event has no frames left to show")
            return
        try:
            cat_id, note = identify(worker.ask_fn, described, data_dir, event["path"], frames,
                                    model=model, ollama_url=worker.ollama_url)
        except Exception as e:  # network, timeout, cut-off or unusable answer
            log.warning("%s: could not ask which cat: %s", event["path"], e)
            _store(conn, judgment_id, None, NOT_ASKED + " ".join(str(e).split()))
            return
        _store(conn, judgment_id, cat_id, note)
    except Exception:
        log.exception("the identity step failed")
