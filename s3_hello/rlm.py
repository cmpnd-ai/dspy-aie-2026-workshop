"""Hello world 3: dspy.RLM, a model that writes code to read its inputs.

Run it:  uv run python s3_hello/rlm.py

RLM (Recursive Language Model) never puts a big input in the prompt. Each input becomes a
variable in a Python sandbox (Monty). The model sees only each variable's type, length and
a short preview, then writes code to read the parts it needs. It can hand a slice of text
to the cheap model with `llm_query(...)`. It loops until it calls SUBMIT(...).

Here the input is a ~400 KB server log, far more than we'd want in a prompt.

What to look for in the trace (program "hello-rlm" on Cmpnd):
  1. The first LM call: a preview of `log`, not the log itself. Compare its input tokens
     with the size of the log printed below.
  2. Interpreter spans: the code the model wrote and what it printed.
  3. Any `llm_query` calls: the cheap model reading a slice the code picked.
"""

import random

import dspy

from workshop.config import cheap
from workshop.tracing import flush, program, run

SERVICES = ["auth", "billing", "search", "checkout", "notifications"]
ERRORS = {
    "auth": "token signature expired",
    "billing": "card processor timeout after 30s",
    "search": "index shard 7 unavailable",
    "checkout": "inventory reservation conflict",
    "notifications": "SMTP relay refused connection",
}


def make_log(lines: int = 6000, seed: int = 9) -> str:
    """Build a fake server log: mostly INFO lines, with a few hundred WARN and ERROR lines."""
    rng = random.Random(seed)
    weights = [1, 5, 2, 3, 1]  # billing errors most often
    out = []
    for i in range(lines):
        service = rng.choice(SERVICES)
        stamp = f"2026-12-09T{9 + i // 1200:02d}:{(i // 20) % 60:02d}:{i % 60:02d}Z"
        roll = rng.random()
        if roll < 0.04:
            service = rng.choices(SERVICES, weights)[0]
            out.append(f"{stamp} ERROR {service}: {ERRORS[service]} (request id r{rng.randrange(10**6):06d})")
        elif roll < 0.10:
            out.append(f"{stamp} WARN  {service}: slow response {rng.randrange(800, 3000)}ms")
        else:
            out.append(f"{stamp} INFO  {service}: handled request in {rng.randrange(5, 300)}ms")
    return "\n".join(out)


reader = program(
    "hello-rlm",
    dspy.RLM("log: str, question: str -> answer: str", sub_lm=cheap, max_iters=10),
)

if __name__ == "__main__":
    log = make_log()
    print(f"The log is {len(log):,} characters (~{len(log) // 4:,} tokens).")
    pred = run(
        reader,
        log=log,
        question="Which service logged the most ERROR lines, how many, and what is its error message?",
    )
    print(pred.answer)
    flush()
