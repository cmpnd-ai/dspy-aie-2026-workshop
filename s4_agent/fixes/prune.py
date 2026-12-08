"""Fix 3: Context pruning. A small model drops the turns the new request won't need. (Slide 19.)

Run it:  uv run python s4_agent/fixes/prune.py [--keep] [--seed]

Before each turn, Jev reads every past message and answers one closed question: "will this
request need what's in this turn?" Messages it says no to are left out of this call.

--seed starts the session with eight earlier turns (workshop/sample_history.py): three that
matter for the failing test and five that don't, so pruning has work to do on turn one.

In the trace (program "coding-agent", this script's label): one Jev call per past message, then a ReAct span with
fewer history messages than the session holds.

Mind prompt caching: providers cache the shared prefix of consecutive calls. Dropping an
early message changes the prefix, so the next call can't reuse the cache.
"""

import sys

import dspy
from dspy.experimental import Noul

from workshop.chat import CODING_SIGNATURE, banner, context_size
from workshop.config import jev
from workshop.repo import ensure_sample_repo, reset_sample_repo
from workshop.sample_history import seeded_history
from workshop.tools import CODING_TOOLS
from workshop.tracing import flush, program, run

Keep = Noul[(True, "this request will need what's in this turn"),
            (False, "it was a dead end, or it's already been used")]


class Prune(dspy.Signature):
    """Does this old turn still earn its place in context?"""

    request: str = dspy.InputField(desc="what the user just asked")
    turn: str = dspy.InputField(desc="one past turn: tool calls and results")
    keep: Keep = dspy.OutputField(desc="Still needed?")


judge = dspy.Predict(Prune)
judge.set_lm(jev)


def prune(request: str, history: dspy.History) -> dspy.History:
    kept = [m for m in history.messages if judge(request=request, turn=str(m)).keep]
    print(f"  [prune: kept {len(kept)} of {len(history.messages)} messages]")
    return dspy.History(messages=kept)


react = dspy.ReAct(CODING_SIGNATURE, tools=CODING_TOOLS, max_iters=20)


class PruningAgent(dspy.Module):
    def forward(self, request: str, history: dspy.History):
        return react(request=request, history=prune(request, history))


agent = program("coding-agent", PruningAgent())

if __name__ == "__main__":
    ensure_sample_repo() if "--keep" in sys.argv else reset_sample_repo()
    banner("Fix 3: context pruning", "Jev drops past turns the new request won't need.")

    history = seeded_history() if "--seed" in sys.argv else dspy.History(messages=[])
    while request := input("> "):
        pred = run(agent, request=request, history=history)
        print(f"\n{pred.response}\n")
        history = pred.history
        print(f"  [context: {context_size(history)}]\n")
    flush()
