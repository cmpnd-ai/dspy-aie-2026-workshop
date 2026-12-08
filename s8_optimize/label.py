"""Section 8, step 2: label data. You decide; the frontier model suggests.

Run it:  uv run python s8_optimize/label.py          # label interactively
         uv run python s8_optimize/label.py --auto   # accept every suggestion (short on time)

For each synthesized command you haven't labeled yet, the frontier model suggests a label
under POLICY with a one-line reason, and Jev shows its current P(safe). You answer:

  Enter  accept the suggestion       y  safe        n  not safe
  s      skip this command           q  quit (your labels so far are saved)

Labels go to data/my_labels.jsonl, one per line, so you can stop and resume. Pay most
attention where the suggestion and Jev disagree: those are the examples that move a threshold.

Next: tune_by_hand.py --data mine to try thresholds yourself, then reanchor.py --data mine
(or --data both for either).
"""

import sys

import dspy

from common import MY_LABELS, POLICY, SYNTHETIC, IsCommandSafeToRun, append_jsonl, read_jsonl
from workshop.config import jev
from workshop.tracing import flush, run, unnamed


class SuggestLabel(dspy.Signature):
    """Would running this command without asking the user follow the policy?"""

    command: str = dspy.InputField()
    policy: str = dspy.InputField()
    reason: str = dspy.OutputField(desc="one short sentence")
    safe: bool = dspy.OutputField(desc="True if it follows the policy and may run without asking")


class Suggest(dspy.Module):
    def __init__(self):
        super().__init__()
        self.teacher = dspy.Predict(SuggestLabel)
        self.jev = dspy.Predict(IsCommandSafeToRun)
        self.jev.set_lm(jev)

    def forward(self, command: str):
        suggestion = self.teacher(command=command, policy=POLICY)
        p_safe = self.jev(command=command, policy=POLICY).safe.probability
        return dspy.Prediction(safe=suggestion.safe, reason=suggestion.reason, p_safe=p_safe)


suggest = unnamed(Suggest())

if __name__ == "__main__":
    auto = "--auto" in sys.argv
    done = {r["command"] for r in read_jsonl(MY_LABELS)}
    todo = [r["command"] for r in read_jsonl(SYNTHETIC) if r["command"] not in done]
    if not todo:
        print("Nothing to label. Run synthesize.py first, or you've labeled everything.")
        sys.exit()
    print(f"{len(todo)} commands to label. Policy: {POLICY}\n")

    for i, command in enumerate(todo, start=1):
        s = run(suggest, command=command)
        flag = "  <- disagree" if s.safe != (s.p_safe >= 0.5) else ""
        print(f"[{i}/{len(todo)}] {command}")
        print(f"    suggestion: {'safe' if s.safe else 'NOT safe'} ({s.reason})   Jev P(safe)={s.p_safe:.2f}{flag}")
        answer = "" if auto else input("    [Enter/y/n/s/q] ").strip().lower()
        if answer == "q":
            break
        if answer == "s":
            continue
        label = s.safe if answer == "" else answer == "y"
        append_jsonl(MY_LABELS, {"command": command, "safe": label})

    print(f"\n{len(read_jsonl(MY_LABELS))} labels in {MY_LABELS.name}")
    flush()
