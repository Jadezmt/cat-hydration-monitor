"""Types shared by every part of the Pi-side app."""

from __future__ import annotations

from dataclasses import dataclass, field

# What an event can show. "sniffing" covers a cat at the bowl that is not
# drinking; "other" is anything else that moved (a person, a cat walking past,
# a light change); "no_cat" is an empty scene.
LABELS = ("drinking", "sniffing", "other", "no_cat")

# judgments.run value for verdicts that drive the product. Evaluation runs use
# their own run ids, so they never affect what the website shows.
PRODUCTION_RUN = "production"


@dataclass
class Verdict:
    """One model's answer for one event.

    A failed call or an unparseable reply is still a Verdict: `error` is set and
    `label` is None. Judging never raises for model or network trouble.
    """

    model: str
    prompt_id: str
    thinking: bool
    label: str | None = None          # one of LABELS, or None when error is set
    confidence: float | None = None   # 0..1 as reported by the model
    note: str = ""                    # the model's one-line reason
    # Drinking span in seconds from the event's first frame; None unless the
    # label is "drinking" and the strategy can estimate it.
    drink_start_s: float | None = None
    drink_end_s: float | None = None
    # Optional per-frame labels: [{"file": "f_0003.jpg", "t": 1.5, "label": "drinking"}]
    frame_labels: list[dict] = field(default_factory=list)
    frames_used: list[str] = field(default_factory=list)
    latency_ms: int = 0               # wall time for the whole event, all calls
    raw: str = ""                     # the model's raw reply text
    error: str | None = None
