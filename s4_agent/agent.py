"""Section 4: your own coding agent. An agent is a while loop. (Slide 16 of the talk.)

Run it:  uv run python s4_agent/agent.py          # starts from a fresh sample_repo/
         uv run python s4_agent/agent.py --keep   # keeps the agent's earlier edits

Things to ask it:
  - "What does this repo do?"
  - "A test is failing. Find the cause and fix it."
  - "Add support for inline comments, like `port = 8080  # default`, with a test."
  - Anything in sample_repo/TODO.md.

Then change it. Three knobs:
  1. The signature: edit CODING_INSTRUCTIONS in workshop/chat.py (your "system prompt").
  2. The module: try agent_rlm.py, the same agent on dspy.RLM instead of dspy.ReAct.
  3. The context: the fixes in s4_agent/fixes/, one per file, from the talk.

Watch the "context:" line after each turn. Every turn's tool calls and results stay in the
history and ride along on every later call.
"""

import sys

import dspy

from workshop.chat import CODING_SIGNATURE, banner, context_size
from workshop.repo import ensure_sample_repo, reset_sample_repo
from workshop.tools import CODING_TOOLS
from workshop.tracing import flush, program, run

agent = program("coding-agent", dspy.ReAct(CODING_SIGNATURE, tools=CODING_TOOLS, max_iters=20))

if __name__ == "__main__":
    ensure_sample_repo() if "--keep" in sys.argv else reset_sample_repo()
    banner("Coding agent (ReAct)", "It works in sample_repo/.")

    history = dspy.History(messages=[])
    while request := input("> "):
        pred = run(agent, request=request, history=history)
        print(f"\n{pred.response}\n")
        history = pred.history
        print(f"  [context: {context_size(history)}]\n")
    flush()
