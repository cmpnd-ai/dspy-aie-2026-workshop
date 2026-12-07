"""Hello world 2: dspy.ReAct, a model calling tools in a loop.

Run it:  uv run python s3_hello/react.py

What to look for in the trace (program "hello-react" on Cmpnd):
  1. The ReAct span holds several LM calls, one per turn.
  2. Each turn the model writes a thought and picks tool calls; each tool call is its own
     span with its inputs and output.
  3. Every turn's LM call is sent the whole history so far. Watch the input tokens grow.
     That growing history is the context we'll spend the rest of the morning managing.
  4. The last turn calls `submit` with the final answer.
"""

import dspy

from workshop.tracing import flush, program, run

SCHEDULE = {
    "09:00": "Welcome",
    "09:10": "Context Fails and Fixes overview",
    "09:40": "Setup and first trace",
    "10:20": "Building your own coding agent",
    "10:45": "Break",
    "10:55": "Intro to decision models",
    "11:10": "Building auto-approval",
    "11:35": "Optimizing with ReAnchor and SideQuestion",
    "12:05": "Building compaction",
    "12:30": "Close",
}


def get_schedule() -> str:
    """Return today's workshop schedule as 'HH:MM  session' lines."""
    return "\n".join(f"{start}  {session}" for start, session in SCHEDULE.items())


def minutes_between(start: str, end: str) -> int:
    """Return the minutes from one HH:MM time to a later HH:MM time."""
    (h1, m1), (h2, m2) = (map(int, t.split(":")) for t in (start, end))
    return (h2 * 60 + m2) - (h1 * 60 + m1)


agent = program(
    "hello-react",
    dspy.ReAct("question -> answer", tools=[get_schedule, minutes_between], max_iters=6),
)

if __name__ == "__main__":
    pred = run(agent, question="How long is the break, and what session comes right after it?")
    print(pred.answer)
    print(f"\n({len(pred.history.messages)} turns, ended by {pred.termination_reason})")
    flush()
