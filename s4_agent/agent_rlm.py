"""Section 4, knob 2: change the module. The same coding agent on dspy.RLM.

Run it:  uv run python s4_agent/agent_rlm.py [--keep]

ReAct puts every past turn into the prompt. RLM puts its inputs in a sandbox as variables,
and the model writes Python to read only what it needs. Here the past turns arrive as
`past_turns: list[str]`, so the model sees a preview of them, not the whole text, and they
cost nothing until its code reads them. (RLM reserves the name `history` for itself.)

Compare the two in Cmpnd: both run as program "coding-agent". Open a ReAct trace and an RLM
trace for the same request (the module class shows on each) and look at input tokens per LM call.
"""

import sys

import dspy

from workshop.chat import CODING_INSTRUCTIONS, banner
from workshop.config import cheap
from workshop.repo import ensure_sample_repo, reset_sample_repo
from workshop.tools import CODING_TOOLS
from workshop.tracing import flush, program, run

RLM_SIGNATURE = dspy.Signature(
    "past_turns: list[str], request: str -> response: str",
    CODING_INSTRUCTIONS + "\n`past_turns` holds the earlier turns of this session, oldest first.",
)

agent = program("coding-agent", dspy.RLM(RLM_SIGNATURE, tools=CODING_TOOLS, sub_lm=cheap, max_iters=20))

if __name__ == "__main__":
    ensure_sample_repo() if "--keep" in sys.argv else reset_sample_repo()
    banner("Coding agent (RLM)", "It works in sample_repo/.")

    turns: list[str] = []
    while request := input("> "):
        pred = run(agent, past_turns=turns, request=request)
        print(f"\n{pred.response}\n")
        turns.append(f"user: {request}\nagent: {pred.response}")
    flush()
