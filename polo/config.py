"""Settings, read from environment variables.

Every value has a default that is right for the Pi, so the app runs there with
no configuration. On the dev Mac, point POLO_DATA_DIR at a local folder.
"""

from __future__ import annotations

import os
from pathlib import Path

# Where pi/capture.py writes events and heartbeats.
DATA_DIR = Path(os.environ.get("POLO_DATA_DIR", Path.home() / "polo-data")).expanduser()
DB_PATH = Path(os.environ.get("POLO_DB", DATA_DIR / "polo.db")).expanduser()

# Ollama on the Windows PC.
OLLAMA_URL = os.environ.get("POLO_OLLAMA_URL", "http://192.168.6.242:11434").rstrip("/")

# Model, prompt and thinking used for production verdicts until the settings
# table says otherwise (keys: judge_model, judge_prompt, judge_thinking).
# Chosen on 2026-12-13 after the model comparison (see the README):
# qwen3.5:4b with the prompt frame-short-v1 (the judge's default), thinking off.
DEFAULT_MODEL = os.environ.get("POLO_MODEL", "qwen3.5:4b")
DEFAULT_PROMPT = os.environ.get("POLO_PROMPT", "")  # "" = the judge's own default
DEFAULT_THINKING = os.environ.get("POLO_THINKING", "0") == "1"

# Drinking events closer together than this are one session.
SESSION_GAP_S = float(os.environ.get("POLO_SESSION_GAP_S", "60"))

def _release() -> str:
    """Which build this is: POLO_RELEASE, else the RELEASE file a deploy writes
    into the package folder (pi/release.py), else "dev"."""
    named = os.environ.get("POLO_RELEASE", "").strip()
    if named:
        return named[:40]
    try:
        return (Path(__file__).resolve().parent / "RELEASE").read_text().strip()[:40] or "dev"
    except OSError:
        return "dev"


RELEASE = _release()

WEB_HOST = os.environ.get("POLO_HOST", "0.0.0.0")
WEB_PORT = int(os.environ.get("POLO_PORT", "8000"))
