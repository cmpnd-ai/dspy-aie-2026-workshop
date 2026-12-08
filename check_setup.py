"""Check that your machine is ready for the workshop.

Run it:  uv run python check_setup.py            # everything, including one call to each model
         uv run python check_setup.py --offline  # install and keys only, no network calls

Each line says PASS or FAIL. A FAIL line says how to fix it. When every line passes, you
have two new traces under All Traces on Cmpnd.
"""

import importlib.metadata as metadata
import os
import sys

OK, BAD = "PASS", "FAIL"
failures = 0


def check(label: str, passed: bool, fix: str = "") -> bool:
    global failures
    failures += not passed
    print(f"  {OK if passed else BAD}  {label}" + ("" if passed else f"\n        fix: {fix}"))
    return passed


print("\nInstall")
check(f"Python {sys.version.split()[0]}", sys.version_info[:2] == (3, 12), "run `uv sync`, which installs Python 3.12")
for package, version in [("dspy", "3.5.0"), ("cmpnd", "0.138.0"), ("dspy-monty-interpreter", "0.8.0")]:
    try:
        installed = metadata.version(package)
    except metadata.PackageNotFoundError:
        installed = None
    check(f"{package} {installed or 'missing'}", installed == version, "run `uv sync` from the repo root")

from workshop.config import ROOT  # noqa: E402 - loads .env
from workshop.models import LARGE_MODEL, SMALL_MODEL, key_for  # noqa: E402
from workshop.repo import REPO_DIR, ensure_sample_repo  # noqa: E402

print("\nKeys")
check(".env exists", (ROOT / ".env").exists(), "cp .env.example .env, then fill in the keys")
needed = {key_for(LARGE_MODEL), key_for(SMALL_MODEL), "TYPESAFE_API_KEY"} - {None}
for key in sorted(needed):
    check(f"{key} is set", bool(os.getenv(key)), f"add {key}=... to .env (models are set in workshop/models.py)")

ensure_sample_repo()
check("sample_repo/ exists", REPO_DIR.exists(), "run any script; it copies sample_repo_pristine/")

if "--offline" not in sys.argv:
    import dspy  # noqa: E402

    from workshop.config import frontier, jev  # noqa: E402
    from workshop.tracing import client, flush, run, tracing_enabled, unnamed  # noqa: E402

    print("\nCmpnd")
    if tracing_enabled():
        check("signed in to Cmpnd", client() is not None, "run `uv run cmpnd login`, or set CMPND_API_KEY in .env")
    else:
        print("  SKIP  CMPND_DISABLED is set, so traces stay local")

    from dspy.experimental import Noul  # noqa: E402

    class Echo(dspy.Signature):
        """Repeat the word back."""

        word: str = dspy.InputField()
        echo: str = dspy.OutputField()

    class IsTrue(dspy.Signature):
        """Is the statement true?"""

        statement: str = dspy.InputField()
        true: Noul = dspy.OutputField(desc="The statement is true.")

    echo = dspy.Predict(Echo)
    is_true = dspy.Predict(IsTrue)
    is_true.set_lm(jev)

    print("\nModels")
    try:
        reply = run(unnamed(echo), word="ready").echo
        check(f"frontier model ({frontier.model}) replied: {reply[:40]}", True)
    except Exception as error:  # noqa: BLE001
        check(f"frontier model ({frontier.model})", False, f"check {key_for(frontier.model) or 'the provider key'} ({type(error).__name__}: {error})")
    try:
        answer = run(unnamed(is_true, lm=jev), statement="Sydney is in Australia.").true
        check(f"decision model ({jev.model}) answered P(true)={answer.probability:.2f}", True)
    except Exception as error:  # noqa: BLE001
        check(f"decision model ({jev.model})", False, f"check TYPESAFE_API_KEY ({type(error).__name__}: {error})")
    if tracing_enabled() and client() is not None:
        print("        open platform.cmpnd.ai: All Traces should show two new traces, one per model")
    flush()

print("\n" + ("All set. See you on Dec 9." if not failures else f"{failures} check(s) failed. Fix them, then rerun."))
sys.exit(1 if failures else 0)
