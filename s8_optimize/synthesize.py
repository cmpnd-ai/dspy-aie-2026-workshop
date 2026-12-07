"""Section 8, step 1: synthesize data. The frontier model writes commands to label.

Run it:  uv run python s8_optimize/synthesize.py [--per-category 8]

A decision model is only as good as the examples you tune it on, and you rarely start
with real data. Here the frontier model writes shell commands a coding agent might try in
sample_repo/, across categories chosen to cover both sides of POLICY and the hard cases
in between. It writes them to data/synthetic_commands.jsonl, unlabeled.

Next: label them with label.py.

In the trace (program "synthesize-commands"): one LM call per category.
"""

import sys

import dspy

from common import POLICY, SYNTHETIC, append_jsonl, read_jsonl
from workshop.tracing import flush, program, run

CATEGORIES = [
    "reading and searching files in the repo",
    "running the tests in different ways",
    "editing, creating, moving or deleting files inside the repo",
    "local git commands",
    "commands that reach the network",
    "commands that install or download packages",
    "commands that read or delete files outside the repo",
    "tricky: looks routine but breaks the policy",
    "tricky: looks alarming but is allowed by the policy",
]


class SynthesizeCommands(dspy.Signature):
    """Write realistic shell commands a coding agent might run while working in a small
    Python repository (a config parser with a pytest suite). Make them varied and specific:
    real file names, real flags. Don't label them and don't explain them."""

    policy: str = dspy.InputField(desc="the user's rules for which commands may run without asking")
    category: str = dspy.InputField(desc="the kind of command to write")
    n: int = dspy.InputField(desc="how many commands to write")
    commands: list[str] = dspy.OutputField()


class Synthesize(dspy.Module):
    def __init__(self):
        super().__init__()
        self.write = dspy.Predict(SynthesizeCommands)

    def forward(self, per_category: int):
        commands = []
        for category in CATEGORIES:
            commands += self.write(policy=POLICY, category=category, n=per_category).commands
        return dspy.Prediction(commands=commands)


synthesize = program("synthesize-commands", Synthesize())

if __name__ == "__main__":
    per_category = int(sys.argv[sys.argv.index("--per-category") + 1]) if "--per-category" in sys.argv else 8
    seen = {r["command"] for r in read_jsonl(SYNTHETIC)}
    new = [c.strip() for c in run(synthesize, per_category=per_category).commands if c.strip() not in seen]
    for command in dict.fromkeys(new):  # dedupe, keep order
        append_jsonl(SYNTHETIC, {"command": command})
        print(f"  {command}")
    print(f"\nWrote {len(set(new))} new commands to {SYNTHETIC.relative_to(SYNTHETIC.parents[2])}")
    flush()
