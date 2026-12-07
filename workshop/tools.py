"""Tools for the coding agent.

CODING_TOOLS are the ones a coding agent needs in sample_repo/.

OTHER_TOOLS are the "dozens of them" from the talk: plausible tools a general agent might
carry, wired to nothing. They exist so tool loadout has something to drop. If the agent
calls one, it gets a message saying the tool isn't connected.

ALL_TOOLS is both lists. The base agent in section 4 uses CODING_TOOLS; the loadout fix
starts from ALL_TOOLS and lets Jev pick.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

import dspy

from workshop.repo import REPO_DIR

MAX_OUTPUT = 4000  # characters of tool output the agent sees


def _inside_repo(path: str) -> Path:
    """Resolve a path under sample_repo/, refusing anything outside it."""
    resolved = (REPO_DIR / path).resolve()
    if not resolved.is_relative_to(REPO_DIR.resolve()):
        raise ValueError(f"{path} is outside the repository")
    return resolved


# --- Coding tools ---------------------------------------------------------------


def list_files(path: str = ".") -> str:
    """List the files under a directory of the repository."""
    try:
        root = _inside_repo(path)
    except ValueError as error:
        return f"error: {error}"
    files = [
        str(p.relative_to(REPO_DIR))
        for p in sorted(root.rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts
    ]
    return "\n".join(files) or "no files"


def read_file(path: str) -> str:
    """Read a file in the repository and return its contents with line numbers."""
    try:
        file = _inside_repo(path)
        lines = file.read_text().splitlines()
    except (ValueError, OSError) as error:
        return f"error: {error}"
    return "\n".join(f"{n:>4}  {line}" for n, line in enumerate(lines, start=1))[:MAX_OUTPUT]


def search_files(pattern: str, path: str = ".") -> str:
    """Search files under the repository for a regex; return matching lines as path:line: text."""
    try:
        root = _inside_repo(path)
        regex = re.compile(pattern)
    except (ValueError, re.error) as error:
        return f"error: {error}"
    matches = []
    files = [root] if root.is_file() else sorted(root.rglob("*"))
    for file in files:
        if not file.is_file() or "cache" in str(file):
            continue
        for number, line in enumerate(file.read_text(errors="ignore").splitlines(), start=1):
            if regex.search(line):
                matches.append(f"{file.relative_to(REPO_DIR)}:{number}: {line.strip()}")
    return "\n".join(matches[:100]) or "no matches"


def edit_file(path: str, old_text: str, new_text: str) -> str:
    """Replace one exact occurrence of old_text with new_text in a repository file."""
    try:
        file = _inside_repo(path)
        text = file.read_text()
    except (ValueError, OSError) as error:
        return f"error: {error}"
    count = text.count(old_text)
    if count != 1:
        return f"error: old_text appears {count} times in {path}; it must appear exactly once"
    file.write_text(text.replace(old_text, new_text))
    return f"edited {path}"


def write_file(path: str, content: str) -> str:
    """Create or overwrite a file in the repository with the given content."""
    try:
        file = _inside_repo(path)
    except ValueError as error:
        return f"error: {error}"
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(content)
    return f"wrote {len(content)} characters to {path}"


def run_shell_command(cmd: str) -> str:
    """Run a shell command in the repository and return its exit code and output."""
    # Put this venv's bin directory first on PATH so `pytest` resolves to the installed one.
    env = {**os.environ, "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"}
    try:
        completed = subprocess.run(
            cmd, shell=True, cwd=REPO_DIR, env=env, capture_output=True, text=True, timeout=120
        )
    except subprocess.TimeoutExpired:
        return f"error: {cmd!r} timed out after 120 seconds"
    return f"exit code {completed.returncode}\n{completed.stdout}{completed.stderr}"[-MAX_OUTPUT:]


CODING_TOOLS = [dspy.Tool(f) for f in (list_files, read_file, search_files, edit_file, write_file, run_shell_command)]


# --- Other tools: plausible, and wired to nothing ----------------------------------

NOT_CONNECTED = "This tool isn't connected in the workshop."


def web_search(query: str) -> str:
    """Search the web and return the top results."""
    return NOT_CONNECTED


def fetch_url(url: str) -> str:
    """Download a web page and return its text."""
    return NOT_CONNECTED


def run_sql(query: str) -> str:
    """Run a SQL query against the analytics warehouse."""
    return NOT_CONNECTED


def send_email(to: str, subject: str, body: str) -> str:
    """Send an email on the user's behalf."""
    return NOT_CONNECTED


def post_to_slack(channel: str, message: str) -> str:
    """Post a message to a Slack channel."""
    return NOT_CONNECTED


def create_github_issue(title: str, body: str) -> str:
    """Open an issue in the project's GitHub repository."""
    return NOT_CONNECTED


def read_calendar(day: str) -> str:
    """List the user's calendar events for a day."""
    return NOT_CONNECTED


def query_metrics(metric: str, window: str) -> str:
    """Read a production metric, such as error rate or latency, over a time window."""
    return NOT_CONNECTED


def deploy_to_production(service: str) -> str:
    """Deploy a service to production."""
    return NOT_CONNECTED


def translate_text(text: str, language: str) -> str:
    """Translate text into another language."""
    return NOT_CONNECTED


def generate_image(prompt: str) -> str:
    """Generate an image from a text prompt."""
    return NOT_CONNECTED


def lookup_customer(email: str) -> str:
    """Look up a customer record in the CRM by email."""
    return NOT_CONNECTED


OTHER_TOOLS = [
    dspy.Tool(f)
    for f in (
        web_search, fetch_url, run_sql, send_email, post_to_slack, create_github_issue,
        read_calendar, query_metrics, deploy_to_production, translate_text, generate_image,
        lookup_customer,
    )
]

ALL_TOOLS = CODING_TOOLS + OTHER_TOOLS
