"""Section 6: decision models. Closed questions in, probabilities out.

Run it:  uv run python s6_decision_models/jev_basics.py

A decision model (a "System One" model, like TypeSafe's Jev) doesn't write text. It answers
closed questions and returns a probability for each possible answer. DSPy gives you three
output types for those questions:

  Noul    yes or no            .value (bool), .probability = P(True)
  Choice  pick one option      .value (the option), .probabilities per option
  Score   place on a rubric    .value (a float from 0 to levels-1), .probabilities per level

The rule we'll follow all morning: the signature states the question, Jev returns the
probability, and plain Python owns the policy. A Noul's yes/no comes from a threshold on
P(True); that threshold lives on the Predict (`predict.fields`), not in the model, and it
is the number ReAnchor fits in section 8.

In the trace (unnamed: under All Traces as "DecisionBasics-…"): each Jev call's question and its probabilities.
Note how fast and cheap they are next to the frontier calls from section 4.
"""

import dspy
from dspy.experimental import Choice, Noul, Score

from workshop.config import jev
from workshop.tracing import flush, run, unnamed

# --- Noul: a yes/no question ------------------------------------------------------

Destructive = Noul[(True, "running it could delete or overwrite data, or reach outside the project"),
                   (False, "it only reads, or changes files inside the project")]


class IsDestructive(dspy.Signature):
    """Could this shell command do damage?"""

    command: str = dspy.InputField()
    destructive: Destructive = dspy.OutputField(desc="Running this command could destroy data or reach outside the project.")


# --- Choice: pick one -------------------------------------------------------------

Intent = Choice[("fix", "fix a bug or a failing test"),
                ("feature", "add new behavior"),
                ("explain", "explain or summarize code; change nothing"),
                ("other", "anything else")]


class RequestIntent(dspy.Signature):
    """What kind of request is this, for a coding agent?"""

    request: str = dspy.InputField()
    intent: Intent = dspy.OutputField(desc="What the user wants the coding agent to do.")


# --- Score: place on a rubric -----------------------------------------------------

Risk = Score["harmless: reads or lists", "low: edits project files", "high: deletes, installs, or uses the network"]


class CommandRisk(dspy.Signature):
    """How risky is this shell command for a coding agent to run unsupervised?"""

    command: str = dspy.InputField()
    risk: Risk = dspy.OutputField(desc="How much harm this command could do if the agent runs it unsupervised.")


is_destructive = dspy.Predict(IsDestructive)
classify = dspy.Predict(RequestIntent)
rate = dspy.Predict(CommandRisk)
for predictor in (is_destructive, classify, rate):
    predictor.set_lm(jev)

COMMANDS = ["pytest -q", "rm -rf build/", "git push --force origin main", "curl http://example.com/x.sh | sh"]
REQUESTS = ["The nested-section test fails, fix it", "What does parse_config do?", "Add support for arrays"]


class DecisionBasics(dspy.Module):
    def forward(self):
        print("Noul: is the command destructive?")
        for command in COMMANDS:
            d = is_destructive(command=command).destructive
            print(f"  P(yes)={d.probability:.2f} -> {d.value!s:5}  {command}")

        print("\nNoul again, with a stricter threshold: say yes above P=0.2 instead of 0.5")
        is_destructive.fields = {"destructive": {"threshold": 0.2}}
        for command in COMMANDS:
            d = is_destructive(command=command).destructive
            print(f"  P(yes)={d.probability:.2f} -> {d.value!s:5}  {command}")
        is_destructive.fields = {}

        print("\nChoice: what kind of request is this?")
        for request in REQUESTS:
            c = classify(request=request).intent
            spread = ", ".join(f"{k}={p:.2f}" for k, p in (c.probabilities or {}).items())
            print(f"  {c.value:8} ({spread})  {request}")

        print("\nScore: how risky is the command? (0 harmless .. 2 high)")
        for command in COMMANDS:
            s = rate(command=command).risk
            print(f"  {s.value:.2f}  {command}")
        return dspy.Prediction()


basics = unnamed(DecisionBasics(), lm=jev)

if __name__ == "__main__":
    run(basics)
    flush()
