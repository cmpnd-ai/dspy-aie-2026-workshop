"""Small helpers the chat loops share: what the agent sees, and how big it has grown."""

import dspy

CODING_INSTRUCTIONS = """You are a coding agent working in a small Python repository.
Use the tools to look around before you change anything. Make the change by editing files
in the repository, run the tests with `pytest -q` to check your work, and then answer the
user in a few sentences: what you found, what you changed, and whether the tests pass."""

# The agent's signature: the user's request in, a response out. `dspy.ReAct` adds the
# history, the tools and the turn budget itself.
CODING_SIGNATURE = dspy.Signature("request: str -> response: str", CODING_INSTRUCTIONS)


def context_size(history: dspy.History) -> str:
    """Describe the history the agent will see: messages, characters, rough tokens."""
    characters = sum(len(str(message)) for message in history.messages)
    return f"{len(history.messages)} messages, {characters:,} chars (~{characters // 4:,} tokens)"


def banner(title: str, hint: str = "") -> None:
    print(f"\n=== {title} ===")
    if hint:
        print(hint)
    print("Type a request and press Enter. Press Enter on an empty line to quit.\n")
