"""Fix 1: Tool loadout. A small model picks the tools this request will actually use. (Slide 17.)

Run it:  uv run python s4_agent/fixes/loadout.py [--keep]

The agent now carries ALL_TOOLS: the six coding tools plus a dozen it should never need
(send_email, run_sql, deploy_to_production...). Every tool's name, description and schema
would sit in the prompt on every turn. Instead, before each turn, Jev answers one closed
question per tool: "will this request call this tool?" We keep the top k.

In the trace (program "coding-agent", this script's label): one Jev call per tool, then a ReAct span whose prompt
lists only the k tools that survived.

Try: change K. Try a request that does need an odd tool ("email the team the test results").
"""

import sys

import dspy
from dspy.experimental import Noul

from workshop.chat import CODING_SIGNATURE, banner, context_size
from workshop.config import jev
from workshop.repo import ensure_sample_repo, reset_sample_repo
from workshop.tools import ALL_TOOLS
from workshop.tracing import flush, program, run

K = 6

Needed = Noul[(True, "this request will call this tool"),
              (False, "it won't")]


class Loadout(dspy.Signature):
    """Will the agent need this tool for this request?"""

    request: str = dspy.InputField()
    tool: str = dspy.InputField(desc="name and description")
    needed: Needed = dspy.OutputField(desc="Will the agent call it?")


pick = dspy.Predict(Loadout)
pick.set_lm(jev)


def loadout(request: str, tools: list[dspy.Tool], k: int = K) -> list[dspy.Tool]:
    fit = lambda t: pick(request=request, tool=f"{t.name}: {t.desc}").needed.probability  # noqa: E731
    return sorted(tools, key=fit, reverse=True)[:k]


class LoadoutAgent(dspy.Module):
    """One turn: pick the loadout, then run a ReAct agent that carries only those tools."""

    def forward(self, request: str, history: dspy.History):
        tools = loadout(request, ALL_TOOLS)
        print(f"  [loadout: {', '.join(t.name for t in tools)}]")
        agent = dspy.ReAct(CODING_SIGNATURE, tools=tools, max_iters=20)
        return agent(request=request, history=history)


agent = program("coding-agent", LoadoutAgent())

if __name__ == "__main__":
    ensure_sample_repo() if "--keep" in sys.argv else reset_sample_repo()
    banner("Fix 1: tool loadout", f"Jev keeps the top {K} of {len(ALL_TOOLS)} tools each turn.")

    history = dspy.History(messages=[])
    while request := input("> "):
        pred = run(agent, request=request, history=history)
        print(f"\n{pred.response}\n")
        history = pred.history
        print(f"  [context: {context_size(history)}]\n")
    flush()
