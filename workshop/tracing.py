"""Send traces to Cmpnd.

Every script gives its DSPy module a program name and runs it through `run(...)`:

    agent = program("coding-agent", dspy.ReAct(...))
    pred = run(agent, request="...", history=history)

`program` wraps the module in a `cmpnd.Program`, and `run` calls it through a
`cmpnd.Client`, so each call becomes one trace under that program name on
https://platform.cmpnd.ai. Every DSPy call made inside the module, including Jev calls
in helper functions, lands as a span in the same trace.

Set CMPND_DISABLED=1 to run without Cmpnd. The scripts behave the same; they just
don't send traces.
"""

import os

import cmpnd
import dspy

from workshop.config import frontier

PROJECT_TAG = "context-fails-workshop"

_client = None
_warned = False


def tracing_enabled() -> bool:
    return os.getenv("CMPND_DISABLED", "").lower() not in ("1", "yes", "true")


def client():
    """Return the shared cmpnd.Client, or None when tracing is off or Cmpnd is unreachable."""
    global _client, _warned
    if _client is not None or not tracing_enabled():
        return _client
    try:
        # Reads CMPND_API_KEY, else the key `cmpnd login` stored.
        _client = cmpnd.Client(project_tags=PROJECT_TAG)
    except Exception as error:  # noqa: BLE001 - any failure here should not stop the workshop
        if not _warned:
            print(f"[cmpnd] tracing is off: {error}\n[cmpnd] run `uv run cmpnd login` or set CMPND_API_KEY in .env")
            _warned = True
    return _client


def program(name: str, module: dspy.Module, lm: dspy.LM = frontier) -> cmpnd.Program:
    """Give a DSPy module a program name. Its traces go to that program on Cmpnd."""
    return cmpnd.Program(name, module=module, lm=lm)


def run(named: cmpnd.Program, **inputs):
    """Run a named program, traced on Cmpnd when tracing is on."""
    sdk = client()
    if sdk is not None:
        return sdk.run_program(named, **inputs)
    with dspy.context(lm=named.lm):
        return named.module(**inputs)


def optimize(named: cmpnd.Program, optimizer, *, trainset, valset=None):
    """Compile a named program with a DSPy optimizer, recorded as an optimization run on Cmpnd.

    Returns the optimized DSPy module.
    """
    sdk = client()
    if sdk is not None:
        return sdk.optimize_program(named, optimizer, trainset=trainset, valset=valset).module
    with dspy.context(lm=named.lm):
        return optimizer.compile(named.module, trainset=trainset, valset=valset)


def flush() -> None:
    """Send any traces still waiting. Scripts call this before they exit."""
    if _client is not None:
        _client.close()
