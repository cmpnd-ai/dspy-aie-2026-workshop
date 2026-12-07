"""The sample repository the coding agent works in.

`sample_repo_pristine/` is checked in and never changes. `sample_repo/` is the agent's
working copy: scripts rebuild it from the pristine copy so every run starts from the same
place, with one failing test.
"""

import shutil
import subprocess

from workshop.config import ROOT

REPO_DIR = ROOT / "sample_repo"
PRISTINE_REPO_DIR = ROOT / "sample_repo_pristine"


def reset_sample_repo() -> None:
    """Restore sample_repo/ from the pristine copy, as a git repo with one commit.

    The commit lets the agent use `git status` and `git diff` to see what it changed.
    """
    shutil.rmtree(REPO_DIR, ignore_errors=True)
    shutil.copytree(PRISTINE_REPO_DIR, REPO_DIR)
    if shutil.which("git"):
        identity = ["-c", "user.name=workshop", "-c", "user.email=workshop@example.com"]
        for args in (["init", "-q"], ["add", "-A"], [*identity, "commit", "-qm", "Starting point"]):
            subprocess.run(["git", *args], cwd=REPO_DIR, capture_output=True)


def ensure_sample_repo() -> None:
    """Create sample_repo/ if it is missing, keeping any edits already in it."""
    if not REPO_DIR.exists():
        reset_sample_repo()
