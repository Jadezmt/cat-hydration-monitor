"""Command line for the model comparison harness: python -m polo.eval <command>."""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

from .. import config as settings
from .. import db
from ..core import LABELS
from . import data, report, runner
from .ollama import Ollama

DEFAULT_MODELS = "qwen3.5:2b,qwen3.5:4b"


def _csv(text: str) -> list[str]:
    return [part.strip() for part in text.split(",") if part.strip()]


def _sources(text: str) -> tuple[str, ...]:
    sources = tuple(_csv(text))
    unknown = [s for s in sources if s not in data.ALL_SOURCES]
    if unknown or not sources:
        raise argparse.ArgumentTypeError(f"label sources are {', '.join(data.ALL_SOURCES)}")
    return sources


def _thinking(text: str) -> list[bool]:
    try:
        return [{"off": False, "on": True}[part] for part in _csv(text)]
    except KeyError:
        raise argparse.ArgumentTypeError("use off, on or off,on") from None


def _open(args) -> sqlite3.Connection:
    """Opens the evaluation database and brings it up to date with the newest
    snapshot of the Pi's database, if there is one."""
    data_dir = Path(args.data_dir)
    db_path = Path(args.db) if args.db else data_dir / data.EVAL_DB_NAME
    if db_path.resolve() == settings.DB_PATH.resolve():
        raise SystemExit(f"{db_path} is the product's own database. The harness writes thousands "
                         "of rows and keeps them in a separate file; leave --db unset.")
    snapshot = Path(args.snapshot) if args.snapshot else data_dir / data.SNAPSHOT_NAME
    have_snapshot = snapshot.exists() and not args.no_sync
    if not have_snapshot and (args.command == "sync" or not db_path.exists()):
        raise SystemExit(f"No snapshot of the Pi's database at {snapshot}. "
                         "Run scripts/pull_eval_data.sh first.")
    conn = db.connect(db_path)
    if not have_snapshot:
        return conn
    info = data.sync(conn, snapshot)
    by_source = ", ".join(f"{n} {s}" for s, n in info["by_source"].items())
    print(f"synced from {snapshot.name}: {info['events']} events, {info['labels']} labels "
          f"({by_source})")
    if info["labels"] < info["labels_before"]:
        print(f"note: the snapshot has fewer labels than before "
              f"({info['labels_before']} -> {info['labels']})")
    return conn


def cmd_sync(args) -> int:
    _open(args)
    return 0


def cmd_split(args) -> int:
    conn = _open(args)
    if args.cutoff:
        data.set_cutoff(conn, args.cutoff, change=args.change)
    cutoff = data.get_cutoff(conn)
    if cutoff:
        print(f"cutoff {cutoff}: events before it are dev, events from it on are test")
    else:
        print("no cutoff set (python -m polo.eval split --cutoff YYYY-MM-DD)")
    counts = data.label_counts(conn, cutoff)
    print(f"{'split':<6}{'source':<8}" + "".join(f"{label:>10}" for label in LABELS)
          + f"{'total':>10}")
    for split in ("dev", "test", "all"):
        for source, by_label in sorted(counts.get(split, {}).items()):
            note = "" if source in data.DEFAULT_SOURCES else "  (left out by default)"
            print(f"{split:<6}{source:<8}" + "".join(f"{by_label[label]:>10}" for label in LABELS)
                  + f"{sum(by_label.values()):>10}{note}")
    if not counts:
        print("no labelled events yet")
    return 0


class _Progress:
    """One changing line on a terminal; every tenth update as a line otherwise."""

    def __init__(self):
        self.tty = sys.stdout.isatty()
        self.count = 0

    def update(self, text: str) -> None:
        self.count += 1
        if self.tty:
            print(f"\r\033[K{text}", end="", flush=True)
        elif self.count % 10 == 0:
            print(text, flush=True)

    def say(self, text: str) -> None:
        print(f"\r\033[K{text}" if self.tty else text, flush=True)


def cmd_run(args) -> int:
    data.check_run_id(args.run)
    try:
        from .. import judge
    except ImportError as error:
        raise SystemExit(f"polo.judge cannot be imported ({error}); the harness judges events "
                         "through it.") from None
    known = list(judge.PROMPTS)
    prompts = _csv(args.prompts) if args.prompts else known
    unknown = [p for p in prompts if p not in known]
    if unknown:
        raise SystemExit(f"unknown prompt ids {unknown}; polo.judge has {known}")
    # Thinking off first: those configurations are several times faster, so a
    # long run that is stopped early has the complete thinking-off grid.
    configs = [data.Config(model, prompt, thinking) for thinking in sorted(args.thinking)
               for model in _csv(args.models) for prompt in prompts]

    conn = _open(args)
    events = data.labelled_events(conn, sources=args.sources, split=args.split,
                                  cutoff=data.get_cutoff(conn))
    if args.limit:
        events = events[:args.limit]
    if not events:
        print(f"no labelled events in split {args.split!r} with sources "
              f"{', '.join(args.sources)}: nothing to run")
        return 1
    # Recorded with the run so the report can say what each configuration was.
    names = ("MAX_FRAMES", "IMAGE_MAX_SIDE", "NUM_CTX", "NUM_PREDICT_ANSWER",
             "NUM_PREDICT_THINKING")
    facts = {"prompts": {p: getattr(judge.PROMPTS[p], "summary", "") for p in prompts},
             "judge_settings": {n: getattr(judge, n) for n in names if hasattr(judge, n)}}
    show = _Progress()
    try:
        summary = runner.run_grid(
            conn, run=args.run, events=events, configs=configs, data_dir=Path(args.data_dir),
            server=Ollama(args.ollama_url), ollama_url=args.ollama_url, timeout_s=args.timeout_s,
            retry_errors=args.retry_errors, facts=facts, say=show.say, progress=show.update)
    except KeyboardInterrupt:
        show.say("Stopped. Every verdict so far is stored; run the same command to resume.")
        return 130
    except runner.RunStopped as stop:
        show.say(str(stop))
        return 2
    print(f"done: {summary.judged} verdicts stored this session ({summary.failed} failed), "
          f"{summary.already_stored} were already there")
    if summary.missing_frames:
        print(f"{len(set(summary.missing_frames))} events were left out for lack of frames")
    print(f"next: python -m polo.eval report --run {args.run} --split {args.split}")
    return 0


def cmd_report(args) -> int:
    conn = _open(args)
    if args.run not in data.run_ids(conn):
        have = ", ".join(data.run_ids(conn)) or "none"
        raise SystemExit(f"no verdicts stored for run {args.run!r} (runs here: {have})")
    result = report.build(conn, args.run, split=args.split, sources=args.sources,
                          alpha=args.alpha)
    out_dir = Path(args.out) if args.out else data.REPORTS_DIR / args.run / args.split
    for path in report.write(result, out_dir):
        print(path)
    print(f"recommended: {result.final.pick.config.name}" if result.final else result.no_choice)
    return 0


def main(argv: list[str] | None = None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-dir", default=str(data.DATA_DIR),
                        help="pulled copy of the Pi's data (default: data_pi/)")
    common.add_argument("--db", help="evaluation database (default: <data-dir>/eval.db)")
    common.add_argument("--snapshot",
                        help="snapshot of the Pi's database (default: <data-dir>/pi_snapshot.db)")
    common.add_argument("--no-sync", action="store_true",
                        help="do not refresh events and labels from the snapshot")
    scored = argparse.ArgumentParser(add_help=False)
    scored.add_argument("--run", default="eval-1", help="run id (default: eval-1)")
    scored.add_argument("--split", choices=data.SPLITS, default="dev")
    scored.add_argument("--sources", type=_sources, default=data.DEFAULT_SOURCES,
                        help="label sources to use: blind (default) or blind,review")

    parser = argparse.ArgumentParser(prog="python -m polo.eval", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("sync", parents=[common],
                        help="copy events and labels from the snapshot of the Pi's database")

    p = commands.add_parser("split", parents=[common],
                            help="show the labelled events per split, or set the cutoff date")
    p.add_argument("--cutoff", help="first day of the test set, YYYY-MM-DD")
    p.add_argument("--change", action="store_true", help="move a cutoff that is already set")

    p = commands.add_parser("run", parents=[common, scored],
                            help="judge every labelled event with every configuration; "
                                 "stores each verdict at once and resumes where it stopped")
    p.add_argument("--models", default=DEFAULT_MODELS)
    p.add_argument("--prompts", help="prompt ids (default: all of polo.judge.PROMPTS)")
    p.add_argument("--thinking", type=_thinking, default=[False, True],
                   help="off, on or off,on (default: off,on)")
    p.add_argument("--timeout-s", type=float, default=120.0,
                   help="seconds allowed for each call to the model (default: 120)")
    p.add_argument("--limit", type=int, help="only the first N events (for a trial run)")
    p.add_argument("--retry-errors", action="store_true",
                   help="judge again the cells whose stored verdict failed")
    p.add_argument("--ollama-url", default=settings.OLLAMA_URL)

    p = commands.add_parser("report", parents=[common, scored],
                            help="write report.md and CSV files under reports/<run>/<split>/")
    p.add_argument("--alpha", type=float, default=0.05,
                   help="p-value below which two configurations count as different")
    p.add_argument("--out", help="output folder")

    args = parser.parse_args(argv)
    try:
        return {"sync": cmd_sync, "split": cmd_split, "run": cmd_run,
                "report": cmd_report}[args.command](args)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
