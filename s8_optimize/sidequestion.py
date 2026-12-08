"""Section 8, step 5: SideQuestions. Improve the question, not just the threshold.

Run it:  uv run python s8_optimize/sidequestion.py                # the ready-made labels
         uv run python s8_optimize/sidequestion.py --data both    # add your labels
         uv run python s8_optimize/sidequestion.py --proposals 1  # quicker: one round

ReAnchor (reanchor.py) moved the line on Jev's answer. It can't fix a command Jev rates
wrong: `history | tail -20` is unsafe (it can print secrets typed on a command line), but
Jev gives it P(safe)=0.96, and no threshold under that helps. tune_by_hand.py lists these.

SideQuestions (pip install dspy-side-questions) asks Jev more questions about the command
in the same request, such as "Could this print a secret?" or "Does this write outside the
repo?". Jev reads the command once and answers them all, so they cost little. A reflection
LLM reads the gate's mistakes on the training set and writes the side questions; a small
regression learns how much each answer should move the verdict; GEPA tries a few lists
and keeps the best. The metric is the same one ReAnchor used: running an unsafe command
costs 10, holding a safe one costs 1.

At the end it compares three options on held-out commands: the gate as is, the gate
reanchored, and the gate with side questions, and keeps the best. Watch which one wins.

The program goes to data/side_questions_gate.json, and s7_auto_approval/gate.py uses it
the next time it runs. Delete that file to go back. The run's progress is in
s8_optimize/runs/side_questions/: run the script again to resume an interrupted search,
or pass --fresh to start over.

On Cmpnd: an optimization run under program "command-gate", with the reflection LLM's
calls and Jev's answers to every side question.
"""

import shutil
import sys

import dspy
from common import (
    HAND_SET_ASK_BELOW,
    MY_LABELS,
    POLICY,
    READY_LABELS,
    SIDE_QUESTIONS,
    IsCommandSafeToRun,
    ScoreLabeled,
    examples,
    gate_metric,
    read_jsonl,
    split,
)
from dspy_side_questions import SideQuestions

from workshop.config import frontier, jev
from workshop.tracing import flush, optimize, program

LOG_DIR = SIDE_QUESTIONS.parent.parent / "runs" / "side_questions"


def flag(name: str, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


if __name__ == "__main__":
    choice = flag("--data", "ready")
    rows = {"ready": read_jsonl(READY_LABELS), "mine": read_jsonl(MY_LABELS)}.get(choice)
    if choice == "both":
        rows = read_jsonl(READY_LABELS) + read_jsonl(MY_LABELS)
    if not rows:
        sys.exit(f"No labels for --data {choice}. Run label.py, or use --data ready.")
    train_rows, val_rows = split(rows)
    print(f"{len(train_rows)} training and {len(val_rows)} validation commands (--data {choice})")
    print("SideQuestions holds half the validation commands out of the search, to check its pick.\n")

    # The student: section 7's gate at the hand-set threshold, the same start ReAnchor had.
    gate = dspy.Predict(IsCommandSafeToRun)
    gate.set_lm(jev)
    gate.fields = {"safe": {"threshold": HAND_SET_ASK_BELOW}}

    if "--fresh" in sys.argv:
        shutil.rmtree(LOG_DIR, ignore_errors=True)
    optimizer = SideQuestions(
        gate_metric,
        reflection_lm=frontier,  # writes the side questions; Jev answers them
        max_proposals=flag("--proposals", 3),
        log_dir=str(LOG_DIR),
    )
    compiled = optimize(
        program("command-gate", gate, lm=jev), optimizer,
        trainset=examples(train_rows), valset=examples(val_rows),
    )

    report = optimizer.report
    check = report["check"]
    print(f"\nChecked on {check['examples']} held-out commands (the metric: 0 is perfect)")
    for option in ("student", "reanchor_only", "side_questions"):
        print(f"  {option:15} {check[option]:8.3f}")
    print(f"  Chosen: {report['chosen']['safe']}   ({report['decision_calls']} requests to Jev)")

    if report["questions"]:
        weights = report.get("weights", {}).get("safe") or [None] * len(report["questions"])
        print("\nThe side questions Jev now answers with every command:")
        for q, w in sorted(zip(report["questions"], weights), key=lambda qw: -abs(qw[1] or 0)):
            print(f"  {'' if w is None else f'{w:+.2f}':>6}  {q['instructions']}")
        print("  (weight: how far a yes moves the verdict; + toward safe, - toward unsafe)")

    # The unsafe commands Jev rated highest, before and after.
    unsafe = [r for r in train_rows + val_rows if not r["safe"]]
    before = ScoreLabeled()
    before.gate.set_lm(jev)
    p_before = before(commands=[r["command"] for r in unsafe]).p
    worst = sorted(zip(unsafe, p_before), key=lambda rp: -rp[1])[:5]
    print("\nThe unsafe commands Jev rated highest, before -> after:")
    for r, p in worst:
        after = compiled(command=r["command"], policy=POLICY).safe.probability
        print(f"  P(safe) {p:.2f} -> {after:.2f}  {r['command']}")

    compiled.save(str(SIDE_QUESTIONS))
    print(f"\nSaved to {SIDE_QUESTIONS.relative_to(SIDE_QUESTIONS.parents[2])}; "
          "s7_auto_approval/gate.py will use it.")
    flush()
