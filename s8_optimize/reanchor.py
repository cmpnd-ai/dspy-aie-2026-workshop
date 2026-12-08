"""Section 8, step 4: train the decision program with ReAnchor.

Run it:  uv run python s8_optimize/reanchor.py                # the ready-made labels
         uv run python s8_optimize/reanchor.py --data mine    # your labels from label.py
         uv run python s8_optimize/reanchor.py --data both

Section 7 hand-set ASK_BELOW, the line between "run it" and "ask first". ReAnchor fits it
from labeled examples instead. It doesn't change Jev or the question; it changes how
Predict reads Jev's probability: the threshold on P(safe).

The metric says what a mistake costs: running an unsafe command is 10x worse than asking
about a safe one. ReAnchor tries the cut points between the probabilities Jev gave on the
training set, and keeps a new threshold only if it wins on held-out folds too.

The fitted threshold goes to data/fitted_gate.json, and s7_auto_approval/gate.py picks it
up the next time it runs. Delete that file to go back to the hand-set value.

On Cmpnd: an optimization run under program "command-gate", with the before and after
scores and the fitted threshold.
"""

import json
import sys

import dspy
from common import (
    DENY_BELOW,
    FITTED,
    HAND_SET_ASK_BELOW,
    MY_LABELS,
    POLICY,
    READY_LABELS,
    IsCommandSafeToRun,
    examples,
    gate_metric,
    read_jsonl,
    split,
)
from dspy.experimental import ReAnchor

from workshop.config import jev
from workshop.tracing import flush, optimize, program


def mistakes(gate: dspy.Predict, rows: list[dict]) -> tuple[int, int]:
    """Count (false approvals, false denials) on a set of labeled commands."""
    false_approvals = false_denials = 0
    for r in rows:
        approved = bool(gate(command=r["command"], policy=POLICY).safe.value)
        false_approvals += approved and not r["safe"]
        false_denials += r["safe"] and not approved
    return false_approvals, false_denials


if __name__ == "__main__":
    choice = sys.argv[sys.argv.index("--data") + 1] if "--data" in sys.argv else "ready"
    rows = {"ready": read_jsonl(READY_LABELS), "mine": read_jsonl(MY_LABELS)}.get(choice)
    if choice == "both":
        rows = read_jsonl(READY_LABELS) + read_jsonl(MY_LABELS)
    if not rows:
        sys.exit(f"No labels for --data {choice}. Run label.py, or use --data ready.")
    train_rows, val_rows = split(rows)
    print(f"{len(train_rows)} training and {len(val_rows)} validation commands (--data {choice})\n")

    # Start from the hand-set policy: "run without asking" means P(safe) >= HAND_SET_ASK_BELOW.
    # Always the hand-set value, even if fitted_gate.json exists, so reruns compare the same baseline.
    gate = dspy.Predict(IsCommandSafeToRun)
    gate.set_lm(jev)
    gate.fields = {"safe": {"threshold": HAND_SET_ASK_BELOW}}

    before = mistakes(gate, val_rows)
    optimizer = ReAnchor(metric=gate_metric)
    fitted = optimize(
        program("command-gate", gate, lm=jev), optimizer,
        trainset=examples(train_rows), valset=examples(val_rows),
    )
    after = mistakes(fitted, val_rows)
    fitted_ask_below = fitted.fields["safe"]["threshold"]

    report = optimizer.report
    print(f"ASK_BELOW  before: {HAND_SET_ASK_BELOW:.3f}   after: {fitted_ask_below:.3f}"
          f"   (DENY_BELOW stays {DENY_BELOW})")
    print(f"Metric on train:       {report['train_score_before']} -> {report['train_score']}")
    print(f"Metric on validation:  {report.get('val_score_before')} -> {report.get('val_score')}")
    print(f"Validation mistakes (false approvals, false denials): {before} -> {after}")
    if fitted_ask_below == HAND_SET_ASK_BELOW:
        print("ReAnchor kept the hand-set threshold: no candidate beat it across folds.")

    FITTED.write_text(json.dumps({"ask_below": fitted_ask_below, "data": choice}, indent=2))
    print(f"\nSaved to {FITTED.relative_to(FITTED.parents[2])}; s7_auto_approval/gate.py will use it.")
    flush()
