"""Asks the vision model on the PC what one event shows.

`judge_event` picks a few frames from an event folder, sends them to Ollama and
returns a `core.Verdict`. How the question is asked is a *strategy*; the
strategies in PROMPTS are what the model comparison test compares, so each has
a stable id and its wording lives in the PROMPT TEXT section below. Changing
the wording of a strategy changes what its stored verdicts mean: give the new
wording a new id (…-v2) instead of editing a shipped one.

What was checked against the live server (Ollama 0.40.21, qwen3.5:2b and
qwen3.5:4b, 2026-12-07) and is relied on here:

- Images go in the user message as `images`: a list of base64 strings. Several
  images in ONE message keep their order; one message per image does not.
- `think` must be sent explicitly: leaving it out turns thinking ON for these
  models. The reasoning comes back in `message.thinking`, the answer in
  `message.content`.
- `format` takes a JSON schema and constrains the answer's tokens, but the
  model never sees the schema. The prompt has to state the same format, or the
  model is forced into fields it did not plan for (asked a yes/no question it
  wanted to say "Yes" and was forced into the label "no_cat").
- `temperature: 0` makes a repeated request return the same text (the models'
  own default temperature is 1, and gave three different answers in three
  tries). It held for requests repeated in one sitting; between two runs an
  hour apart, 1 frame label in 320 came out differently, so treat a rerun as
  nearly, not exactly, repeatable.
- Without `num_ctx` the server loads these models with a 262144-token context
  (11.9 GB and 5.8 GB of GPU memory, so the two cannot stay loaded together).
  With 16384 they take 3.7 GB and 2.6 GB and both stay loaded.
- A 640x480 frame costs about 300 prompt tokens.
- Thinking multiplies the generated tokens by 10 to 40 and does not always
  end: on real frames at temperature 0, 2 of 12 single-frame calls (4b) and 4
  of 12 (2b) were still reasoning at 2048 tokens. The models' own sampling
  (temperature 1, presence_penalty 1.5, fixed seed) was worse: 5 and 11 of 12.
  So thinking runs at temperature 0 too, under the caps in NUM_PREDICT_THINKING.
- A model that is not in GPU memory is loaded by the first call, which then
  takes 2 to 9 s longer; Ollama unloads a model 5 minutes after its last use.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
from PIL import Image

from . import config, core, ingest

log = logging.getLogger("polo.judge")

# --------------------------------------------------------------------------
# PROMPT TEXT
# --------------------------------------------------------------------------

# The class definitions, in two styles.
LABELS_SHORT = """\
- drinking: a cat is drinking from the bowl.
- sniffing: a cat is at the bowl but is not drinking.
- other: a cat that is not at the bowl, or a person, a hand or an object.
- no_cat: no cat and nothing else, only the bowl and the floor."""

# The camera view as it was set up on 2026-12-07. Update it (under a new
# strategy id) if the camera or the bowl is moved.
SCENE = """\
The camera is fixed above a cat's water station and looks straight down. Its \
normal, empty view is: carpet, a grey plastic feeding tray, and a round \
stainless-steel water bowl sitting in the tray (the water itself is hard to \
see). The tray has a second round opening with no bowl in it, so the carpet \
shows through. When a cat is there it is seen from above: mostly the top of \
its head, its ears, its back and its tail.

The camera saves a photo whenever anything changes, even the light, so many \
photos show only the empty view."""

LABELS_DETAILED = """\
- drinking: a cat's head is over the steel bowl with its nose and mouth lowered to the water. From above, the head covers part of the bowl.
- sniffing: a cat's head is at the tray, within reach of the bowl, but its mouth is not at the water: it is arriving at the bowl, looking around, sniffing the rim or the tray, or has lifted its head from the bowl.
- other: something that is not part of the empty view, and no cat's head at the tray: a cat further away or walking past, only a tail or a paw, a person's hand, arm or foot, an object, or a strong shadow.
- no_cat: only the empty view, with no cat and nothing new.
Choose drinking only if the cat's head is over the steel bowl itself. A head over the tray's edge, the empty opening or the carpet is not drinking."""

# One photo per call.
FRAME_SHORT = """\
This photo was taken by a camera above a cat's water bowl. Choose the label that fits it.
{labels}
{answer}"""

FRAME_DETAILED = """\
{scene}

Decide what this photo shows.
{labels}
{answer}"""

FRAME_ANSWER = (
    'Answer with JSON only: {"note": "<one short sentence saying what you see>", '
    '"label": "<drinking, sniffing, other or no_cat>", "confidence": <a number from 0 to 1>}')

# Several photos of one event in one call. The answer starts with what each
# photo shows, because a model asked for the clip's story first tells the story
# it expects ("a cat comes and drinks") whatever the photos show; see the notes
# on FIELD ORDER below.
SEQUENCE_SHORT = """\
These {n} photos were taken by a camera above a cat's water bowl. They are in \
time order, about {step} seconds apart, from one clip {span} seconds long. \
Look at each photo on its own and choose its label; then give one label for \
the whole clip.
{labels}
{clip_rule}
{answer}"""

SEQUENCE_DETAILED = """\
{scene}

These {n} photos are in time order, about {step} seconds apart, from one clip \
{span} seconds long. Look at each photo on its own and choose its label; then \
give one label for the whole clip.
{labels}
{clip_rule}
{answer}"""

CLIP_RULE = (
    "The label for the whole clip follows from the photos: drinking if any photo is "
    "drinking; otherwise sniffing if any photo is sniffing; otherwise other if any photo "
    "is other; otherwise no_cat.")

SEQUENCE_ANSWER = (
    'Answer with JSON only: {{"frames": {{"1": {frame}, ... "{n}": {frame}}}, '
    '"label": "<label for the whole clip>", "confidence": <a number from 0 to 1>, '
    '"note": "<one short sentence saying what happens in the clip>"}}')
SEQUENCE_FRAME = '{"sees": "<a few words: what is in this photo>", "label": "<label>"}'

# FIELD ORDER. The answer is generated left to right, so a field can only use
# what was written before it. Tried on the first five real events (2026-12-07,
# thinking off):
# - Per frame, the note comes before the label.
# - For a clip, with the note first, qwen3.5:4b labelled all 8 frames of empty
#   clips "drinking" (short prompt). With the frame labels first and no words
#   before them, qwen3.5:2b did the same (detailed prompt). With a few words of
#   "sees" before each frame's label, both models labelled the empty clips
#   no_cat, except qwen3.5:4b on one of four with the short prompt.


@dataclass(frozen=True)
class Strategy:
    """One way of asking. `mode` is how the frames are sent: "per_frame" is one
    call per frame with the answers combined by `aggregate`; "sequence" is one
    call with every frame, in which the model also labels the whole clip."""

    id: str
    mode: str      # "per_frame" | "sequence"
    style: str     # "short" | "detailed"
    summary: str   # one line for tables and reports

    def prompt(self, n: int = 1, span_s: float = 0.0) -> str:
        """The exact text sent with `n` frames covering `span_s` seconds."""
        labels = LABELS_SHORT if self.style == "short" else LABELS_DETAILED
        if self.mode == "per_frame":
            template = FRAME_SHORT if self.style == "short" else FRAME_DETAILED
            return template.format(scene=SCENE, labels=labels, answer=FRAME_ANSWER)
        template = SEQUENCE_SHORT if self.style == "short" else SEQUENCE_DETAILED
        return template.format(
            scene=SCENE, labels=labels, clip_rule=CLIP_RULE, n=n,
            step=_seconds(span_s / n if n else 0.0), span=_seconds(span_s),
            answer=SEQUENCE_ANSWER.format(n=n, frame=SEQUENCE_FRAME))


def _seconds(value: float) -> str:
    return f"{value:.0f}" if value >= 10 else f"{value:.1f}"


# Two things are varied, each in two ways, so their effects can be told apart:
# how the frames are sent, and how much the prompt explains.
PROMPTS: dict[str, Strategy] = {s.id: s for s in (
    Strategy("frame-short-v1", "per_frame", "short",
             "one call per frame, one-line class definitions, answers combined by rule"),
    Strategy("frame-detailed-v1", "per_frame", "detailed",
             "one call per frame, scene description and visual cues for each class"),
    Strategy("seq-short-v1", "sequence", "short",
             "all frames in one call, one-line class definitions, the model labels the clip"),
    Strategy("seq-detailed-v1", "sequence", "detailed",
             "all frames in one call, scene description and visual cues for each class"),
)}

# Chosen by the comparison run cmp-1212 (2026-12-13, see reports/cmp-1212): the best
# prompt for both models, and with qwen3.5:4b it raised no false drinking alarm.
DEFAULT_PROMPT = "frame-short-v1"

# --------------------------------------------------------------------------
# REQUEST SETTINGS
# --------------------------------------------------------------------------

# Frames sent per event, spread over it (see pick_frames). Every strategy gets
# the same frames, so differences between strategies come from the asking alone.
MAX_FRAMES = 8
# Frames larger than this on their long side are shrunk before sending; the
# camera's 640x480 frames are sent as they are.
IMAGE_MAX_SIDE = 640
NUM_CTX = 16384
# Caps on generated tokens per call. An answer needs 40 to 400. Thinking adds
# 350 to 2000 or more for a single frame, and at temperature 0 it sometimes
# circles without ever answering; the cap is what ends such a call (2048
# tokens take about 20 s on qwen3.5:4b and 14 s on qwen3.5:2b). A sequence
# call thinks about all its frames at once and gets twice the room.
NUM_PREDICT_ANSWER = 768
NUM_PREDICT_THINKING = {"per_frame": 2048, "sequence": 4096}
CONNECT_TIMEOUT_S = 5.0
RAW_MAX = 4000
NOTE_MAX = 300


def _options(thinking: bool = False, mode: str = "per_frame") -> dict:
    return {
        "temperature": 0,
        "seed": 0,
        "num_ctx": NUM_CTX,
        "num_predict": NUM_PREDICT_THINKING[mode] if thinking else NUM_PREDICT_ANSWER,
        # The models ship with presence_penalty 1.5, which makes a token less
        # likely once it has been used. A label must not become less likely
        # because the frame before it had the same one, so it is switched off.
        # (A precaution: on 8 empty frames the answers were the same either way.)
        "presence_penalty": 0,
    }


def _frame_schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "note": {"type": "string"},
            "label": {"type": "string", "enum": list(core.LABELS)},
            "confidence": {"type": "number"},
        },
        "required": ["note", "label", "confidence"],
    }


def _sequence_schema(n: int) -> dict:
    keys = [str(i) for i in range(1, n + 1)]
    label = {"type": "string", "enum": list(core.LABELS)}
    frame = {"type": "object", "properties": {"sees": {"type": "string"}, "label": label},
             "required": ["sees", "label"]}
    return {
        "type": "object",
        "properties": {
            "frames": {"type": "object", "properties": {k: frame for k in keys},
                       "required": keys},
            "label": label,
            "confidence": {"type": "number"},
            "note": {"type": "string"},
        },
        "required": ["frames", "label", "confidence", "note"],
    }


# --------------------------------------------------------------------------
# TALKING TO OLLAMA
# --------------------------------------------------------------------------

# The first word of Verdict.error says what went wrong:
#   network       the server could not be reached or the connection broke
#   timeout       no answer within the time allowed
#   http          the server answered with an error status
#   truncated     the token cap was reached before the answer was complete
#   invalid_json  the answer is not the JSON object asked for
#   bad_label     the answer names a label that does not exist
#   no_frames     the event folder has no readable frames
SERVER_ERRORS = ("network", "timeout", "http")


class JudgeError(Exception):
    def __init__(self, kind: str, detail: str):
        super().__init__(f"{kind}: {detail}")
        self.kind = kind


def error_kind(error: str | None) -> str | None:
    """The first word of a Verdict.error, e.g. "timeout"."""
    return error.split(":", 1)[0] if error else None


_client: httpx.Client | None = None


def _http() -> httpx.Client:
    global _client
    if _client is None:
        _client = httpx.Client()
    return _client


def call_ollama(ollama_url: str, body: dict, timeout_s: float) -> dict:
    """POSTs one /api/chat request and returns the decoded reply.

    Raises JudgeError. Tests replace this function to run without a server.
    """
    timeout = httpx.Timeout(timeout_s, connect=min(CONNECT_TIMEOUT_S, timeout_s))
    try:
        r = _http().post(f"{ollama_url.rstrip('/')}/api/chat", json=body, timeout=timeout)
    except httpx.ConnectTimeout as e:
        raise JudgeError("network", f"connect timed out ({e})") from e
    except httpx.TimeoutException as e:
        raise JudgeError("timeout", f"no reply in {timeout_s:.0f} s") from e
    except httpx.HTTPError as e:
        raise JudgeError("network", f"{type(e).__name__}: {e}") from e
    if r.status_code != 200:
        raise JudgeError("http", f"{r.status_code} {r.text[:200]}")
    try:
        reply = r.json()
    except ValueError as e:
        raise JudgeError("http", f"reply body is not JSON: {r.text[:200]}") from e
    if not isinstance(reply, dict):
        raise JudgeError("http", f"unexpected reply body: {r.text[:200]}")
    return reply


def ping(ollama_url: str = config.OLLAMA_URL, timeout_s: float = 5.0) -> str | None:
    """None when the Ollama server answers, otherwise what went wrong."""
    try:
        r = _http().get(f"{ollama_url.rstrip('/')}/api/version", timeout=timeout_s)
    except httpx.HTTPError as e:
        return f"network: {type(e).__name__}: {e}"
    return None if r.status_code == 200 else f"http: {r.status_code} {r.text[:200]}"


def warm_up(model: str, ollama_url: str = config.OLLAMA_URL, timeout_s: float = 120.0) -> str | None:
    """Loads `model` on the server with the settings judging uses, so that the
    first judged event does not pay the load time. None when it worked."""
    body = {"model": model, "stream": False, "think": False, "options": _options(),
            "messages": []}
    try:
        call_ollama(ollama_url, body, timeout_s)
    except JudgeError as e:
        return str(e)
    return None


def _chat(model: str, prompt: str, images: list[str], schema: dict, options: dict,
          thinking: bool, ollama_url: str, timeout_s: float) -> tuple[str, str, bool]:
    """One model call. Returns (answer text, thinking text, whether the token
    cap cut the reply short)."""
    body = {
        "model": model,
        "stream": False,
        "think": thinking,
        "format": schema,
        "options": options,
        "messages": [{"role": "user", "content": prompt, "images": images}],
    }
    reply = call_ollama(ollama_url, body, timeout_s)
    message = reply.get("message") or {}
    return (message.get("content") or "", message.get("thinking") or "",
            reply.get("done_reason") == "length")


# --------------------------------------------------------------------------
# FRAMES
# --------------------------------------------------------------------------

def pick_frames(frames: list[dict], scores: list | None = None,
                n: int = MAX_FRAMES) -> list[dict]:
    """At most `n` frames, in time order. The event is cut into n equal parts
    and each part gives one frame: the one capture.py scored as differing most
    from the empty background, or the middle one when the scores are level or
    unknown. A 2-minute event has 15 s between picks; taking each part's
    busiest frame keeps a short visit from falling between them."""
    if len(frames) <= n:
        return list(frames)
    if not scores or len(scores) != len(frames):
        scores = [None] * len(frames)
    picked = []
    for part in range(n):
        lo, hi = part * len(frames) // n, (part + 1) * len(frames) // n
        middle = int((part + 0.5) * len(frames) / n)
        # Scores are compared to two decimals, so noise does not move the pick.
        best = max(range(lo, hi), key=lambda i: (round(scores[i] or 0.0, 2), -abs(i - middle)))
        picked.append(frames[best])
    return picked


def _encode(path: Path) -> str:
    """The frame as base64 JPEG, shrunk if it is larger than IMAGE_MAX_SIDE."""
    data = path.read_bytes()
    with Image.open(io.BytesIO(data)) as im:
        if max(im.size) > IMAGE_MAX_SIDE:
            im = im.convert("RGB")
            im.thumbnail((IMAGE_MAX_SIDE, IMAGE_MAX_SIDE), Image.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=85)
            data = buf.getvalue()
    return base64.b64encode(data).decode("ascii")


# --------------------------------------------------------------------------
# READING THE ANSWER
# --------------------------------------------------------------------------

def _parse_json(text: str) -> dict:
    text = text.strip()
    try:
        obj = json.loads(text)
    except ValueError:
        # Without the format constraint these models wrap JSON in a code fence.
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise JudgeError("invalid_json", text[:120] or "empty answer") from None
        try:
            obj = json.loads(text[start:end + 1])
        except ValueError:
            raise JudgeError("invalid_json", text[:120]) from None
    if not isinstance(obj, dict):
        raise JudgeError("invalid_json", f"not an object: {text[:120]}")
    return obj


def _label(value) -> str:
    label = str(value).strip().lower().replace(" ", "_").replace("-", "_")
    if label not in core.LABELS:
        raise JudgeError("bad_label", repr(value)[:80])
    return label


def _confidence(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    if value != value or value < 0:
        return None
    if 1 < value <= 100:  # a percentage
        value /= 100
    return round(min(value, 1.0), 3)


def _note(value) -> str:
    return " ".join(str(value).split())[:NOTE_MAX] if isinstance(value, str) else ""


def aggregate(labels: list[str]) -> str:
    """The event's label from the labels of its frames: drinking if any frame
    is drinking, else sniffing if any is, else other if any is, else no_cat."""
    for label in core.LABELS:  # in exactly that order of precedence
        if label in labels:
            return label
    return "no_cat"


def drink_span(frame_labels: list[dict], length_s: float) -> tuple[float | None, float | None]:
    """The drinking span, in seconds from the event's start, from its first
    drinking frame to its last. Each sampled frame stands for the time around
    it, so the span runs from halfway after the previous sampled frame to
    halfway before the next one (or to the event's edge)."""
    hits = [i for i, f in enumerate(frame_labels) if f.get("label") == "drinking"]
    if not hits:
        return None, None
    first, last = hits[0], hits[-1]
    t = [float(f["t"]) for f in frame_labels]
    length_s = max(length_s, t[-1])
    start = (t[first - 1] + t[first]) / 2 if first > 0 else 0.0
    end = (t[last] + t[last + 1]) / 2 if last + 1 < len(t) else length_s
    return round(start, 2), round(end, 2)


def _raw(answers: list[str], thoughts: list[str]) -> str:
    """What the model said, for the `raw` column: one line per answer, then
    the reasoning. The answers come first so the cut never removes them."""
    raw = "\n".join(" ".join(a.split()) for a in answers if a.strip())
    thinking = "\n".join(t.strip() for t in thoughts if t.strip())
    if thinking:
        raw += "\n--- thinking ---\n" + thinking
    return raw[:RAW_MAX]


# --------------------------------------------------------------------------
# JUDGING
# --------------------------------------------------------------------------

def judge_event(event_dir: Path, *, model: str, prompt_id: str | None = None,
                thinking: bool = False, ollama_url: str = config.OLLAMA_URL,
                timeout_s: float = 120.0) -> core.Verdict:
    """Judges one event folder. `timeout_s` is the time allowed for each call
    to the server (a per-frame strategy makes up to MAX_FRAMES calls, and stops
    at the first one that fails).

    Never raises for trouble with the network, the model or the folder: the
    Verdict then has `error` set (its first word is one of the kinds listed
    above) and `label` None. An unknown `prompt_id` is a caller's mistake and
    raises ValueError.
    """
    strategy = PROMPTS.get(prompt_id or DEFAULT_PROMPT)
    if strategy is None:
        raise ValueError(f"unknown prompt id {prompt_id!r}; known: {', '.join(PROMPTS)}")
    verdict = core.Verdict(model=model, prompt_id=strategy.id, thinking=bool(thinking))
    event_dir = Path(event_dir)
    options = _options(verdict.thinking, strategy.mode)
    answers: list[str] = []
    thoughts: list[str] = []
    spent = 0.0

    def ask(prompt: str, images: list[str], schema: dict) -> str:
        nonlocal spent
        started = time.monotonic()
        try:
            answer, thought, cut = _chat(model, prompt, images, schema, options,
                                         verdict.thinking, ollama_url, timeout_s)
        finally:
            spent += time.monotonic() - started
        answers.append(answer)
        thoughts.append(thought)
        if cut:
            raise JudgeError("truncated",
                             f"no complete answer within {options['num_predict']} tokens")
        return answer

    try:
        try:
            event = ingest.read_event(event_dir)
        except ingest.BadEvent as e:
            raise JudgeError("no_frames", str(e)) from e
        frames, images = [], []
        for frame in pick_frames(event["frames"], event["scores"]):
            try:
                images.append(_encode(event_dir / frame["file"]))
                frames.append(frame)
            except (OSError, SyntaxError, ValueError) as e:  # missing, or not an image
                log.warning("%s/%s unreadable: %s", event_dir, frame["file"], e)
        if not frames:
            raise JudgeError("no_frames", f"{event_dir}: none of the picked frames is readable")
        verdict.frames_used = [f["file"] for f in frames]
        length_s = event["end_ts"] - event["start_ts"]

        if strategy.mode == "per_frame":
            _judge_per_frame(verdict, strategy, frames, images, ask)
        else:
            _judge_sequence(verdict, strategy, frames, images, length_s, ask)
        if verdict.label == "drinking":
            verdict.drink_start_s, verdict.drink_end_s = drink_span(verdict.frame_labels, length_s)
    except JudgeError as e:
        verdict.error = str(e)
        verdict.label = verdict.confidence = None
        verdict.drink_start_s = verdict.drink_end_s = None
    verdict.latency_ms = round(spent * 1000)
    verdict.raw = _raw(answers, thoughts)
    return verdict


def _judge_per_frame(verdict: core.Verdict, strategy: Strategy, frames: list[dict],
                     images: list[str], ask) -> None:
    prompt, schema = strategy.prompt(), _frame_schema()
    failures: list[JudgeError] = []
    for frame, image in zip(frames, images):
        try:
            answer = ask(prompt, [image], schema)
            reply = _parse_json(answer)
            verdict.frame_labels.append({
                "file": frame["file"], "t": frame["t"], "label": _label(reply.get("label")),
                "confidence": _confidence(reply.get("confidence")),
                "note": _note(reply.get("note"))})
        except JudgeError as e:
            if e.kind in SERVER_ERRORS:
                raise  # the server is in trouble: the other frames would fail too
            failures.append(e)
    # One unusable answer among many does not spoil the event; more than half does.
    if len(failures) * 2 > len(frames) or not verdict.frame_labels:
        raise JudgeError(failures[0].kind, f"{len(failures)} of {len(frames)} frames: "
                         + str(failures[0]).split(": ", 1)[1])
    verdict.label = aggregate([f["label"] for f in verdict.frame_labels])
    agreeing = [f for f in verdict.frame_labels if f["label"] == verdict.label]
    scores = [f["confidence"] for f in agreeing if f["confidence"] is not None]
    verdict.confidence = round(sum(scores) / len(scores), 3) if scores else None
    best = max(agreeing, key=lambda f: f["confidence"] or 0.0)
    verdict.note = (f"{len(agreeing)} of {len(verdict.frame_labels)} frames "
                    f"{verdict.label}. {best['note']}")[:NOTE_MAX]


def _judge_sequence(verdict: core.Verdict, strategy: Strategy, frames: list[dict],
                    images: list[str], length_s: float, ask) -> None:
    n = len(frames)
    answer = ask(strategy.prompt(n, length_s), images, _sequence_schema(n))
    reply = _parse_json(answer)
    verdict.label = _label(reply.get("label"))
    verdict.confidence = _confidence(reply.get("confidence"))
    verdict.note = _note(reply.get("note"))
    per_frame = reply.get("frames")
    if isinstance(per_frame, list):
        per_frame = {str(i + 1): v for i, v in enumerate(per_frame)}
    if not isinstance(per_frame, dict):
        per_frame = {}
    for i, frame in enumerate(frames, start=1):
        answer = per_frame.get(str(i))
        if not isinstance(answer, dict):
            answer = {"label": answer}
        try:
            label = _label(answer.get("label"))
        except JudgeError:
            continue  # the clip's label still stands without this frame's
        verdict.frame_labels.append({"file": frame["file"], "t": frame["t"], "label": label,
                                     "note": _note(answer.get("sees"))})


# --------------------------------------------------------------------------
# SINGLE CALLS, for the features built on top of judging
# --------------------------------------------------------------------------

def ask_json(model: str, prompt: str, image_paths: list[Path | str], schema: dict, *,
             ollama_url: str = config.OLLAMA_URL, timeout_s: float = 60.0) -> dict:
    """One call: `prompt` with the images, answered as JSON matching `schema`
    (state the same format in the prompt: the model never sees the schema).
    Reasoning is off and the request settings are the judge's own, so the call
    does not make the server reload the model. Returns the decoded object.

    Raises JudgeError (kinds as for Verdict.error) for trouble with the
    server, an unreadable image, a cut-off answer or an answer that is not JSON.
    """
    try:
        images = [_encode(Path(p)) for p in image_paths]
    except (OSError, SyntaxError, ValueError) as e:
        raise JudgeError("no_frames", f"unreadable image: {e}") from e
    options = _options()
    answer, _thought, cut = _chat(model, prompt, images, schema, options, False,
                                  ollama_url, timeout_s)
    if cut:
        raise JudgeError("truncated", f"no complete answer within {options['num_predict']} tokens")
    return _parse_json(answer)


def label_frame(frame_path: Path | str, *, model: str, prompt_id: str | None = None,
                ollama_url: str = config.OLLAMA_URL, timeout_s: float = 30.0) -> dict:
    """What one frame shows, asked exactly as a per-frame strategy asks it:
    {"label": one of core.LABELS, "confidence": float | None, "note": str}.
    `prompt_id` must be a per-frame strategy (default: DEFAULT_PROMPT).
    Raises JudgeError like ask_json, and ValueError for a wrong prompt id.
    """
    strategy = PROMPTS.get(prompt_id or DEFAULT_PROMPT)
    if strategy is None or strategy.mode != "per_frame":
        raise ValueError(f"{prompt_id!r} is not a per-frame prompt id")
    reply = ask_json(model, strategy.prompt(), [frame_path], _frame_schema(),
                     ollama_url=ollama_url, timeout_s=timeout_s)
    return {"label": _label(reply.get("label")),
            "confidence": _confidence(reply.get("confidence")),
            "note": _note(reply.get("note"))}


def save_verdict(conn: sqlite3.Connection, event_id: int, verdict: core.Verdict,
                 run: str = core.PRODUCTION_RUN) -> int:
    """Stores a verdict as a row in `judgments` and returns the row id."""
    with conn:
        cur = conn.execute(
            "INSERT INTO judgments(event_id, run, model, prompt_id, thinking, label, confidence, "
            "note, drink_start_s, drink_end_s, frame_labels, frames_used, latency_ms, raw, error, "
            "created_ts) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (event_id, run, verdict.model, verdict.prompt_id, int(bool(verdict.thinking)),
             verdict.label if verdict.error is None else None, verdict.confidence,
             verdict.note or "", verdict.drink_start_s, verdict.drink_end_s,
             json.dumps(verdict.frame_labels, separators=(",", ":")),
             json.dumps(verdict.frames_used, separators=(",", ":")),
             int(verdict.latency_ms), (verdict.raw or "")[:RAW_MAX], verdict.error, time.time()))
    return cur.lastrowid
