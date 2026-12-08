"""Fix 2: Context quarantine. The agent is its own tool, started with a blank history. (Slide 18.)

Run it:  uv run python s4_agent/fixes/quarantine.py [--keep]

`delegate` hands a self-contained sub-task to a fresh agent with an empty history. The
sub-agent's tool calls and dead ends stay in its own context; only its answer comes back
to the main agent as one tool result.

On the slide the agent delegates to itself. Here the sub-agent is a separate ReAct without
`delegate`, so it can't delegate again and recurse.

In the trace (program "coding-agent", this script's label): a `delegate` tool span with a whole ReAct run nested
inside it. Compare the main agent's input tokens with and without delegation.

Try: "Summarize what every file in this repo does, then fix the failing test." The summary
is a good sub-task: lots of reading, one short answer.
"""

import sys

import dspy

from workshop.chat import CODING_SIGNATURE, banner, context_size
from workshop.repo import ensure_sample_repo, reset_sample_repo
from workshop.tools import CODING_TOOLS
from workshop.tracing import flush, program, run

worker = dspy.ReAct(CODING_SIGNATURE, tools=CODING_TOOLS, max_iters=20)


def delegate(task: str) -> str:
    """Hand a self-contained sub-task to a fresh agent with a clean context.
    Spell out everything it needs. It cannot see this conversation."""
    return worker(request=task).response


agent = program("coding-agent", dspy.ReAct(CODING_SIGNATURE, tools=CODING_TOOLS + [delegate], max_iters=20))

if __name__ == "__main__":
    ensure_sample_repo() if "--keep" in sys.argv else reset_sample_repo()
    banner("Fix 2: context quarantine", "The agent can hand sub-tasks to a fresh agent with `delegate`.")

    history = dspy.History(messages=[])
    while request := input("> "):
        pred = run(agent, request=request, history=history)
        print(f"\n{pred.response}\n")
        history = pred.history
        print(f"  [context: {context_size(history)}]\n")
    flush()
