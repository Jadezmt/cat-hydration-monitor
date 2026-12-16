"""Model comparison harness: which model configuration judges events best.

Runs on the dev Mac against a pulled copy of the Pi's data, never on the Pi
(the Pi runs from an SD card with a limited write life; see the README).

    scripts/pull_eval_data.sh             frames + a snapshot of the Pi's database
    python -m polo.eval split --cutoff D  events before D are dev, from D on are test
    python -m polo.eval run               judge every labelled event with every configuration
    python -m polo.eval report            Markdown and CSV under reports/

The harness keeps its verdicts in its own database (data_pi/eval.db, same
schema as the Pi's), so pulling a fresh snapshot never discards a run.
"""
