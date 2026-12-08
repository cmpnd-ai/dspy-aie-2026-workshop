"""Send traces to Cmpnd.

Two programs in this workshop have names: the coding agent and the command gate.

    agent = program("coding-agent", dspy.ReAct(...))   # a named program
    qa = unnamed(dspy.Predict(Answer))                  # everything else
    pred = run(agent, request="...", history=history)  # run either kind

Each call to `run` becomes one trace on https://platform.cmpnd.ai, and every DSPy call
made inside the module, including Jev calls in helper functions, lands as a span in the
same trace. Every trace shows up under All Traces.

- `program` wraps the module in a `cmpnd.Program`, and `run` calls it through a
  `cmpnd.Client`, so its traces go to the program with that name.
- `unnamed` leaves the module without a name. Cmpnd files its traces under a name it
  generates from the module's class and signature, such as `Predict-9b5c34d9a478`.

Why only two names: a free Cmpnd account has room for three named programs. Programs
under a generated name don't count toward that limit, however many there are. Renaming
one in Cmpnd gives it a name a user chose, so from then on it counts.

Set CMPND_DISABLED=1 to run without Cmpnd. The scripts behave the same; they just
don't send traces.
"""

import logging
import os
import sys
from dataclasses import dataclass

import cmpnd
import dspy

from workshop.config import ROOT, frontier

PROJECT_TAG = "context-fails-workshop"


def _script() -> str:
    """The script this process runs, as a path from the repo root, such as s4_agent/fixes/prune.py."""
    path = os.path.abspath(sys.argv[0]) if sys.argv and sys.argv[0] else ""
    return os.path.relpath(path, ROOT) if path.startswith(str(ROOT)) else os.path.basename(path) or "python"


_client = None
_warned = False


class _QuietAboutUnnamed(logging.Filter):
    """Drop the SDK's one-time advice to name an unnamed module: here that's on purpose."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not str(record.msg).startswith("cmpnd: this program has no name")


logging.getLogger("cmpnd.callback").addFilter(_QuietAboutUnnamed())


@dataclass
class Unnamed:
    """A DSPy module and the LM it runs on, traced under a name Cmpnd generates."""

    module: dspy.Module
    lm: dspy.LM


def tracing_enabled() -> bool:
    return os.getenv("CMPND_DISABLED", "").lower() not in ("1", "yes", "true")


def client():
    """Return the shared cmpnd.Client, or None when tracing is off or Cmpnd is unreachable."""
    global _client, _warned
    if _client is not None or not tracing_enabled():
        return _client
    try:
        # Reads CMPND_API_KEY, else the key `cmpnd login` stored.
        # Every trace carries the script that made it, so traces of one program can be
        # told apart: cmpnd traces list --program coding-agent --label script=s4_agent/agent.py
        labels = {"script": _script()}
        _client = cmpnd.Client(project_tags=PROJECT_TAG, labels=labels)
        # Trace unnamed modules too. A named program's run records through the client
        # alone: run_program drops this global recorder for its own calls.
        cmpnd.configure(project_tags=PROJECT_TAG, labels=labels)
        cmpnd.auto_instrument()
    except Exception as error:  # noqa: BLE001 - any failure here should not stop the workshop
        _client = None
        if not _warned:
            print(f"[cmpnd] tracing is off: {error}\n[cmpnd] run `uv run cmpnd login` or set CMPND_API_KEY in .env")
            _warned = True
    return _client


def program(name: str, module: dspy.Module, lm: dspy.LM = frontier) -> cmpnd.Program:
    """Give a DSPy module a program name. Its traces go to that program on Cmpnd."""
    return cmpnd.Program(name, module=module, lm=lm)


def unnamed(module: dspy.Module, lm: dspy.LM = frontier) -> Unnamed:
    """Leave a DSPy module unnamed. Its traces go to a program under a generated name."""
    return Unnamed(module, lm)


def run(target: cmpnd.Program | Unnamed, **inputs):
    """Run a named program or an unnamed module, traced on Cmpnd when tracing is on."""
    sdk = client()
    if sdk is not None and isinstance(target, cmpnd.Program):
        return sdk.run_program(target, **inputs)
    # An unnamed module: auto_instrument records it, when tracing is on.
    with dspy.context(lm=target.lm):
        return target.module(**inputs)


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
        cmpnd.flush()
        _client.close()
