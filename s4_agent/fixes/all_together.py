"""All together: four fixes, one loop, four lines changed. (Slide 21.)

Run it:  uv run python s4_agent/fixes/all_together.py [--keep] [--seed]

  quarantine     the agent can `delegate` sub-tasks to a fresh agent
  loadout        Jev picks the tools for each request, `delegate` included
  pruning        Jev drops past messages the request won't need
  summarization  past MAX_MESSAGES, the history becomes one briefing

Each piece is imported from its own file in this folder, so you can change one and rerun.
The slide calls compact(request, history), the variant that prunes before it summarizes.
That variant is section 9 (s9_compaction/compaction.py); this loop uses the plain one.
"""

import sys

import dspy

from loadout import loadout
from prune import prune
from quarantine import delegate
from summarize import MAX_MESSAGES, compact
from workshop.chat import CODING_SIGNATURE, banner, context_size
from workshop.repo import ensure_sample_repo, reset_sample_repo
from workshop.sample_history import seeded_history
from workshop.tools import ALL_TOOLS
from workshop.tracing import flush, program, run

TOOLS = ALL_TOOLS + [dspy.Tool(delegate)]  # quarantine


class ContextAgent(dspy.Module):
    def forward(self, request: str, history: dspy.History):
        tools = loadout(request, TOOLS)  # loadout
        print(f"  [loadout: {', '.join(t.name for t in tools)}]")
        agent = dspy.ReAct(CODING_SIGNATURE, tools=tools, max_iters=20)
        return agent(request=request, history=prune(request, history))  # pruning


agent = program("fix-all-together", ContextAgent())

if __name__ == "__main__":
    ensure_sample_repo() if "--keep" in sys.argv else reset_sample_repo()
    banner("All together: quarantine, loadout, pruning, summarization")

    history = seeded_history() if "--seed" in sys.argv else dspy.History(messages=[])
    while request := input("> "):
        pred = run(agent, request=request, history=history)
        print(f"\n{pred.response}\n")
        history = pred.history
        if len(history.messages) > MAX_MESSAGES:  # summarization
            history = compact(history)
        print(f"  [context: {context_size(history)}]\n")
    flush()
