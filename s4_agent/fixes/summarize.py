"""Fix 4: Context summarization. Rewrite the history into one briefing and restart from it. (Slide 20.)

Run it:  uv run python s4_agent/fixes/summarize.py [--keep] [--seed]

When the history passes MAX_MESSAGES, the frontier model folds every past message into one
briefing, and the session restarts from a single message holding it.

--seed starts the session with eight earlier turns so you hit the limit sooner.

One change from the slide: on DSPy 3.5, ReAct renders only `request`, `next_thought` and
`tool_calls` from a history message. A message shaped {"request": ..., "response": brief}
would show the model the request and silently drop the briefing. So the briefing goes in
`next_thought`, which ReAct renders as the agent's own earlier thought.

In the trace (program "coding-agent", this script's label): after the turn that crosses the limit, a separate
unnamed trace ("ChainOfThought-…") with the call that wrote the briefing. The next turn's history
holds one message.
"""

import sys

import dspy

from workshop.chat import CODING_SIGNATURE, banner, context_size
from workshop.repo import ensure_sample_repo, reset_sample_repo
from workshop.sample_history import seeded_history
from workshop.tools import CODING_TOOLS
from workshop.tracing import flush, program, run, unnamed

MAX_MESSAGES = 20


class Rewrite(dspy.Signature):
    """Fold these turns into one briefing a fresh agent can pick up cold.
    Keep facts, decisions, and open questions."""

    turns: list[str] = dspy.InputField()
    briefing: str = dspy.OutputField()


rewrite = unnamed(dspy.ChainOfThought(Rewrite))


def compact(history: dspy.History) -> dspy.History:
    turns = [str(m) for m in history.messages]
    brief = run(rewrite, turns=turns).briefing
    return dspy.History(messages=[{"request": "Where are we?", "next_thought": brief}])


agent = program("coding-agent", dspy.ReAct(CODING_SIGNATURE, tools=CODING_TOOLS, max_iters=20))

if __name__ == "__main__":
    ensure_sample_repo() if "--keep" in sys.argv else reset_sample_repo()
    banner("Fix 4: context summarization", f"Past {MAX_MESSAGES} messages, the history becomes one briefing.")

    history = seeded_history() if "--seed" in sys.argv else dspy.History(messages=[])
    while request := input("> "):
        pred = run(agent, request=request, history=history)
        print(f"\n{pred.response}\n")
        history = pred.history
        if len(history.messages) > MAX_MESSAGES:  # restart from one turn
            before = context_size(history)
            history = compact(history)
            print(f"  [compacted: {before} -> {context_size(history)}]")
        print(f"  [context: {context_size(history)}]\n")
    flush()
