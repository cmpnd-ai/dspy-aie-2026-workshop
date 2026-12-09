"""The two models the workshop uses. Change them here and every script picks them up.

LARGE_MODEL does the agent work: it reasons, picks tools and writes code.
SMALL_MODEL reads slices of text and writes summaries for RLM.

Names use LiteLLM's "provider/model" form. Put the matching key in .env:
openai/... needs OPENAI_API_KEY, anthropic/... needs ANTHROPIC_API_KEY.
`uv run python check_setup.py` tells you which key is missing.

Jev, the decision model, is set in workshop/config.py and always needs TYPESAFE_API_KEY.
"""

# OpenAI (the default)
LARGE_MODEL = "openai/gpt-6-luna"
SMALL_MODEL = "openai/gpt-6-luna"

# Anthropic: comment out the two lines above and uncomment these.
# Claude refused dspy.RLM's action prompt in our testing, so s3_hello/rlm.py and
# s4_agent/agent_rlm.py may not work. Everything else does.
# LARGE_MODEL = "anthropic/claude-sonnet-5-5"
# SMALL_MODEL = "anthropic/claude-haiku-5-5"

# Provider prefix -> the .env key it needs. Add a line here for another provider.
API_KEYS = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
}


def key_for(model: str) -> str | None:
    """The environment variable a model's provider reads its key from."""
    return API_KEYS.get(model.split("/", 1)[0])
