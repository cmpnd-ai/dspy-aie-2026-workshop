"""Section 9 (optional): build compaction. Prune with the decision model, compact with the LLM.

Run it:  uv run python s9_compaction/compaction.py [--keep] [--seed] [--max 12]

This is compact(request, history) from the talk's last code slide: a relevance pass before
the summary. When the history passes MAX_MESSAGES:

  1. Jev reads each past message and decides whether the current work still needs it
     (cheap, fast, one closed question per message).
  2. The frontier model folds only the kept messages into one briefing.
  3. The session restarts from that briefing.

The summary is built from what matters, so it's shorter and less likely to carry a dead
end forward. Compare with s4_agent/fixes/summarize.py, which summarizes everything.

--seed starts with eight earlier turns, five of them unrelated to the failing test.
--max sets the limit (default 12, low so you see it fire during the workshop).

In the trace (unnamed: under All Traces as "Compact-…"): the Jev pruning calls, then the ChainOfThought that
wrote the briefing, in one trace.

Try: make the briefing a structured output (facts, decisions, open_questions as lists).
Try: keep the last two messages verbatim and compact only the rest.
"""

import sys

import dspy
from dspy.experimental import Noul

from workshop.chat import CODING_SIGNATURE, banner, context_size
from workshop.config import jev
from workshop.repo import ensure_sample_repo, reset_sample_repo
from workshop.sample_history import seeded_history
from workshop.tools import CODING_TOOLS
from workshop.tracing import flush, program, run, unnamed

MAX_MESSAGES = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else 12

Relevant = Noul[(True, "the work in progress still needs what's in this turn"),
                (False, "it was a dead end, unrelated, or already used")]


class StillRelevant(dspy.Signature):
    """Does this past turn matter for the work in progress?"""

    request: str = dspy.InputField(desc="the user's latest request")
    turn: str = dspy.InputField(desc="one past turn: thoughts, tool calls and results")
    relevant: Relevant = dspy.OutputField(desc="The work in progress still needs this turn.")


class Rewrite(dspy.Signature):
    """Fold these turns into one briefing a fresh agent can pick up cold.
    Keep facts, decisions, and open questions. Drop dead ends."""

    request: str = dspy.InputField(desc="the user's latest request")
    turns: list[str] = dspy.InputField()
    briefing: str = dspy.OutputField()


class Compact(dspy.Module):
    def __init__(self):
        super().__init__()
        self.judge = dspy.Predict(StillRelevant)
        self.judge.set_lm(jev)  # the decision model prunes
        self.rewrite = dspy.ChainOfThought(Rewrite)  # the LLM compacts

    def forward(self, request: str, history: dspy.History):
        turns = [str(m) for m in history.messages]
        kept = [t for t in turns if self.judge(request=request, turn=t).relevant]
        brief = self.rewrite(request=request, turns=kept).briefing
        print(f"  [compaction: kept {len(kept)} of {len(turns)} messages for the briefing]")
        # ReAct renders `next_thought` from a history message; a "response" key would be dropped.
        return dspy.Prediction(history=dspy.History(messages=[{"request": "Where are we?", "next_thought": brief}]))


compactor = unnamed(Compact())


def compact(request: str, history: dspy.History) -> dspy.History:
    return run(compactor, request=request, history=history).history


agent = program("coding-agent", dspy.ReAct(CODING_SIGNATURE, tools=CODING_TOOLS, max_iters=20))

if __name__ == "__main__":
    ensure_sample_repo() if "--keep" in sys.argv else reset_sample_repo()
    banner("Compaction", f"Past {MAX_MESSAGES} messages: Jev prunes, the LLM writes a briefing.")

    history = seeded_history() if "--seed" in sys.argv else dspy.History(messages=[])
    while request := input("> "):
        pred = run(agent, request=request, history=history)
        print(f"\n{pred.response}\n")
        history = pred.history
        if len(history.messages) > MAX_MESSAGES:
            before = context_size(history)
            history = compact(request, history)
            print(f"  [compacted: {before} -> {context_size(history)}]")
            print(f"  [briefing: {history.messages[0]['next_thought'][:300]}...]")
        print(f"  [context: {context_size(history)}]\n")
    flush()
