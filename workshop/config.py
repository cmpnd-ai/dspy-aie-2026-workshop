"""One place to configure every model the workshop uses.

Three models play three roles:
  - `frontier` does the agent work: it reasons, picks tools and writes code. DSPy uses it
    by default for every module.
  - `cheap` reads and summarizes. RLM hands it slices of text through `llm_query(...)`.
  - `jev` is TypeSafe's decision model, a System One model. It answers closed questions
    (yes/no, pick one, score) with probabilities. We never configure it globally; each
    decision sets it on its own predictor with `predictor.set_lm(jev)`.

Change a model here and every script picks it up.
"""

from pathlib import Path

import dspy
from dotenv import load_dotenv
from dspy_monty_interpreter import MontyInterpreter

ROOT = Path(__file__).resolve().parent.parent

# Read CMPND_API_KEY, OPENAI_API_KEY and TYPESAFE_API_KEY from the .env at the repo root.
# override=True: .env wins over keys already exported in your shell, so traces land in the
# org whose key you put here. A blank CMPND_API_KEY falls back to `cmpnd login`'s key.
load_dotenv(ROOT / ".env", override=True)

# The frontier model. We use OpenAI here because Claude Sonnet 5.5 and Opus 5.5 refused
# dspy.RLM's action prompt in testing. Any model works for Predict and ReAct.
frontier = dspy.LM("openai/gpt-6-luna", timeout=120)

# The cheap model reads slices and writes summaries.
cheap = dspy.LM("openai/gpt-6-sol", timeout=120)

# Jev reads TYPESAFE_API_KEY from the environment.
jev = dspy.LM("typesafe:jev-latest")

# Monty is Pydantic's Python interpreter, written in Rust. dspy.RLM runs the model's code
# in it. It starts in microseconds and has no filesystem, network or environment access,
# so sandbox code reaches the outside world only through the tools we register.
# (DSPy's default sandbox needs Deno; Monty needs nothing extra.)
dspy.configure(
    lm=frontier,
    interpreter_factory=MontyInterpreter.factory(request_timeout=30.0),
)
