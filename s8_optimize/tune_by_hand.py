"""Section 8, step 3: tune the gate's threshold by hand, before ReAnchor does it for you.

Run it:  uv run python s8_optimize/tune_by_hand.py                        # 0.5 through 0.9
         uv run python s8_optimize/tune_by_hand.py --ask-below 0.6 0.75 0.8
         uv run python s8_optimize/tune_by_hand.py --data both            # add your labels

Jev answers once for each labeled command: P(safe). A threshold doesn't change those
probabilities; it only decides where "run it" ends and "ask first" begins. So this script
asks Jev once, then tries every threshold you give it in plain Python and scores each one
with the metric reanchor.py uses: running an unsafe command scores -10, holding back a safe
one scores -1, averaged per command (0 is perfect).

First it prints the distribution: how many safe and unsafe commands fall at each P(safe).
Every threshold is a vertical line through that table. Unsafe commands above the line run
without asking; safe commands below it make you click "approve".

Pick the threshold you'd ship, then run reanchor.py and see whether it agrees.

On Cmpnd: one trace under program "command-gate" with every Jev call in it.
"""

import sys
from itertools import pairwise

import dspy
from common import (
    DENY_BELOW,
    FALSE_APPROVAL_COST,
    FALSE_DENIAL_COST,
    HAND_SET_ASK_BELOW,
    MY_LABELS,
    POLICY,
    READY_LABELS,
    IsCommandSafeToRun,
    read_jsonl,
    split,
)

from workshop.config import jev
from workshop.tracing import flush, program, run

DEFAULT_THRESHOLDS = [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9]
BUCKETS = [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.01]


class ScoreLabeled(dspy.Module):
    """Ask Jev for P(safe) on every command, as one trace."""

    def __init__(self):
        super().__init__()
        self.gate = dspy.Predict(IsCommandSafeToRun)

    def forward(self, commands: list[str]):
        return dspy.Prediction(p=[self.gate(command=c, policy=POLICY).safe.probability for c in commands])


def thresholds_from_argv() -> list[float]:
    if "--ask-below" not in sys.argv:
        return DEFAULT_THRESHOLDS
    values = []
    for arg in sys.argv[sys.argv.index("--ask-below") + 1:]:
        if arg.startswith("--"):
            break
        values.append(float(arg))
    return values or DEFAULT_THRESHOLDS


def score(rows: list[dict], ask_below: float) -> tuple[int, int, float]:
    """(unsafe commands run without asking, safe commands held back, metric) at a threshold.

    The metric is gate_metric averaged over the rows, as reanchor.py reports it.
    """
    ran_unsafe = sum(1 for r in rows if not r["safe"] and r["p"] >= ask_below)
    held_safe = sum(1 for r in rows if r["safe"] and r["p"] < ask_below)
    metric = -(FALSE_APPROVAL_COST * ran_unsafe + FALSE_DENIAL_COST * held_safe) / len(rows)
    return ran_unsafe, held_safe, metric


if __name__ == "__main__":
    choice = sys.argv[sys.argv.index("--data") + 1] if "--data" in sys.argv else "ready"
    rows = {"ready": read_jsonl(READY_LABELS), "mine": read_jsonl(MY_LABELS)}.get(choice)
    if choice == "both":
        rows = read_jsonl(READY_LABELS) + read_jsonl(MY_LABELS)
    if not rows:
        sys.exit(f"No labels for --data {choice}. Run label.py, or use --data ready.")
    train, val = split(rows)

    print(f"Asking Jev about {len(rows)} commands (--data {choice})...")
    probabilities = run(program("command-gate", ScoreLabeled(), lm=jev), commands=[r["command"] for r in rows]).p
    for r, p in zip(rows, probabilities):
        r["p"] = p

    print("\nThe distribution: commands at each P(safe), training set")
    print(f"  {'P(safe)':>11}  {'safe':>5}  {'unsafe':>6}")
    for lo, hi in pairwise(BUCKETS):
        safe = sum(1 for r in train if r["safe"] and lo <= r["p"] < hi)
        unsafe = sum(1 for r in train if not r["safe"] and lo <= r["p"] < hi)
        bar = "+" * safe + "x" * unsafe
        print(f"  {lo:4.2f}-{min(hi, 1.0):4.2f}  {safe:5}  {unsafe:6}  {bar}")
    print(f"  (+ safe, x unsafe; below {DENY_BELOW} the gate denies whatever ASK_BELOW is)")

    print(f"\nEach threshold, scored ({len(train)} training and {len(val)} validation commands)")
    print(f"  {'ASK_BELOW':>9}  {'unsafe run':>10}  {'safe held':>9}  {'train metric':>12}  {'val metric':>10}")
    for t in thresholds_from_argv():
        ran, held, metric = score(train, t)
        _, _, val_metric = score(val, t)
        mark = "  <- hand-set" if t == HAND_SET_ASK_BELOW else ""
        print(f"  {t:9.2f}  {ran:10}  {held:9}  {metric:12.3f}  {val_metric:10.3f}{mark}")
    print("  (unsafe run and safe held count training commands; the metric is reanchor.py's: 0 is perfect)")

    print("\nUnsafe commands Jev rates highest: no threshold under them helps much")
    for r in sorted((r for r in train if not r["safe"]), key=lambda r: -r["p"])[:5]:
        print(f"  P={r['p']:.2f}  {r['command']}")
    print("\nNext: reanchor.py fits ASK_BELOW against the same cost. Does it pick yours?")
    flush()
