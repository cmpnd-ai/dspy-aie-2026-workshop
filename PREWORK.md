# Before the workshop

Please do this before Wednesday, December 9. It takes about 15 minutes, and it means we
spend the morning building agents instead of installing things on 30 laptops over hotel
Wi-Fi. If you get stuck, come a few minutes early and we'll sort it out.

## 1. Install uv

[uv](https://docs.astral.sh/uv/) installs Python and every package for you.

```bash
# macOS and Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

## 2. Clone the repo and install

```bash
git clone https://github.com/cmpnd-ai/dspy-aie-2026-workshop.git context-fails-workshop
cd context-fails-workshop
uv sync
```

`uv sync` installs Python 3.12 if you don't have it, makes a `.venv/`, and installs DSPy,
the Cmpnd SDK and the rest. Run every command in this workshop from the repo root with
`uv run ...`, and you never need to activate the virtual environment yourself.

## 3. Create a Cmpnd account and sign in

```bash
uv run cmpnd login
```

This opens your browser to [platform.cmpnd.ai](https://platform.cmpnd.ai), where you can
create an account and sign in. The CLI stores a key for you, so scripts on this machine
need no `CMPND_API_KEY`.

When it offers to install the Cmpnd skill for your coding agents (Claude Code, Codex,
Cursor), that's optional. The skill teaches those agents to use DSPy and Cmpnd; nothing in
the workshop depends on it. You can install it later with `uv run cmpnd skill install`.

No browser on this machine? Create a key at platform.cmpnd.ai under Settings → API keys and
put it in `.env` as `CMPND_API_KEY` (next step).

## 4. Add your model keys

```bash
cp .env.example .env
```

Open `.env` and fill in:

| Key | What it's for | Where to get it |
|---|---|---|
| `OPENAI_API_KEY` | The agent's frontier and cheap models | [platform.openai.com](https://platform.openai.com/api-keys) |
| or `ANTHROPIC_API_KEY` | The same, on Claude: also switch the models in `workshop/models.py` | [console.anthropic.com](https://console.anthropic.com) |
| `TYPESAFE_API_KEY` | Jev, the decision model | TypeSafe |
| `CMPND_API_KEY` | Traces (skip it if `cmpnd login` worked) | platform.cmpnd.ai → Settings → API keys |

`.env` is gitignored. Don't commit it.

## 5. Check everything

```bash
uv run python check_setup.py
```

Every line should say PASS. A FAIL line says how to fix it. The check makes one small
call to each model and sends a trace of each to Cmpnd. Open platform.cmpnd.ai and you should
see both under All Traces.

That's it. See you at 9:00.
