# Context Fails & Fixes

Hands-on context engineering with DSPy, decision models and Cmpnd.

**AI Engineer Sydney Workshop Day** · Wednesday, December 9, 9:00 to 12:30 · Hilton Sydney
Run by [Drew Breunig](https://www.dbreunig.com).

Long contexts let you fit more information, and more errors. This morning we build a
coding agent, watch its context fail, and fix it: with a better signature, a different
module, and the context fixes from the talk. Then we bring in a small decision model to
make the agent's closed calls (which tools? which turns? is this command safe?), and
train it on labeled data.

> **Before the day:** do [PREWORK.md](PREWORK.md). It takes about 15 minutes, and it ends
> with `uv run python check_setup.py` passing.

## Agenda

| Time | Section | Code |
|---|---|---|
| 9:00 | 1. Welcome | |
| 9:10 | 2. Context Fails and Fixes overview | [The State of Context Engineering](https://www.dbreunig.com/2026/10/24/the-state-of-context-engineering.html) |
| 9:40 | 3. Setup and first trace | `check_setup.py`, `s3_hello/` |
| 10:20 | 4. Building your own coding agent | `s4_agent/` |
| 10:45 | Break | |
| 10:55 | 6. Intro to decision models | `s6_decision_models/` |
| 11:10 | 7. Building auto-approval | `s7_auto_approval/` |
| 11:35 | 8. Optimizing with ReAnchor and SideQuestions | `s8_optimize/` |
| 12:05 | 9. Building compaction (if time allows) | `s9_compaction/` |
| 12:25 | Close | |

Folders are numbered by agenda section, so `s7_auto_approval/` is section 7.

## Running things

Run everything from the repo root with `uv run`:

```bash
uv run python s3_hello/predict.py
uv run python s4_agent/agent.py
```

Every script names its DSPy program and sends one trace per call to
[Cmpnd](https://platform.cmpnd.ai) under that name, so you can open the trace and see each
model call, tool call and decision. The script's docstring says what to look for.

The coding agents work in `sample_repo/`, a tiny TOML-like config parser with one failing
test. Each agent script rebuilds it from `sample_repo_pristine/` when it starts; pass
`--keep` to keep the agent's earlier changes. `sample_repo/TODO.md` has things to ask for.

## The models

Three models, three roles:

| Name in code | Set by | Default | Role |
|---|---|---|---|
| `frontier` | `LARGE_MODEL` | `openai/gpt-6-luna` | The agent: reasons, picks tools, writes code |
| `cheap` | `SMALL_MODEL` | `openai/gpt-6-luna` | Reads and summarizes slices for RLM |
| `jev` | | `typesafe:jev-latest` | The decision model: closed questions, probabilities |

**To use a different provider, edit `workshop/models.py`.** It names the large and small
models, and every script picks them up. To use Claude, put `ANTHROPIC_API_KEY` in `.env`
and swap in the two commented Anthropic lines there, then run `uv run python check_setup.py`.
One catch: Claude refused `dspy.RLM`'s action prompt in our testing, so `s3_hello/rlm.py`
and `s4_agent/agent_rlm.py` may not work on Claude. Everything else does.

## What's in each section

### 3. Setup and first trace: `s3_hello/`

Three hello worlds, three DSPy modules. Run each and open its trace.

- `predict.py`: one call. The trace shows a signature becoming a prompt: format, LM call, parse.
- `react.py`: tools in a loop. Watch each turn's input tokens grow as the history rides along.
- `rlm.py`: a model that writes code to read a 400 KB log it never sees whole.

### 4. Building your own coding agent: `s4_agent/`

`agent.py` is a ReAct coding agent in a `while` loop: talk to it, have it fix the failing
test, add features. After each turn it prints how big its context has grown. Then change it:

1. **The signature:** `CODING_INSTRUCTIONS` in `workshop/chat.py` is your system prompt.
2. **The module:** `agent_rlm.py` is the same agent on `dspy.RLM`.
3. **The context:** `fixes/` has the fixes from the talk, one per file, each a few lines
   added to the same loop:

| File | Fix | Slide |
|---|---|---|
| `fixes/loadout.py` | **Tool loadout:** Jev picks the tools each request needs | 17 |
| `fixes/quarantine.py` | **Context quarantine:** `delegate` sub-tasks to a fresh agent | 18 |
| `fixes/prune.py` | **Context pruning:** Jev drops past turns the request won't need | 19 |
| `fixes/summarize.py` | **Context summarization:** fold the history into one briefing | 20 |
| `fixes/all_together.py` | All four in one loop | 21 |

`--seed` (prune, summarize, all_together) starts the session with eight earlier turns, five
unrelated to the bug, so the fixes have something to work on from turn one.

### 6. Intro to decision models: `s6_decision_models/`

`jev_basics.py` asks Jev yes/no (`Noul`), pick-one (`Choice`) and rubric (`Score`) questions
and prints the probabilities. It also moves a `Noul`'s threshold by hand, the number
ReAnchor fits in section 8.

The rule for the rest of the morning: **the signature states the question, the decision
model returns the probability, and plain Python owns the policy.**

### 7. Building auto-approval: `s7_auto_approval/`

`gate.py` puts a permission gate inside the agent's shell tool. Jev answers "is this command
safe to run without asking, under this policy?" Below `DENY_BELOW` the gate refuses; between
the thresholds it asks you; above `ASK_BELOW` it runs the command. Edit `POLICY` and watch the
decisions change. `--score-only` scores a list of commands without starting the agent.

**Tune it by hand.** Jev's P(safe) for a command never changes when you move a threshold; only
the action does. Run `gate.py --score-only --ask-below 0.7`, then `0.8`, then `0.9`, and watch
commands flip from "run" to "ask". Some unsafe ones flip early; some safe ones flip too; and
`touch /tmp/agent_was_here` (unsafe) still runs at 0.8. Where would you draw the line?

### 8. Optimizing with ReAnchor and SideQuestions: `s8_optimize/`

Turn the hand-set gate into a trained one.

1. `synthesize.py`: the frontier model writes commands across categories to `data/synthetic_commands.jsonl`.
2. `label.py`: you label them; the frontier model suggests a label and Jev shows its P(safe).
3. `tune_by_hand.py`: section 7's hand-tuning, measured. It asks Jev once per labeled
   command, prints how safe and unsafe commands spread across P(safe), and scores each
   threshold you try (`--ask-below 0.6 0.75 0.8`) on training and validation. Pick yours.
4. `reanchor.py`: ReAnchor does step 3 for you. It fits `ASK_BELOW` against the same metric,
   where running an unsafe command costs 10x more than asking about a safe one. The fitted
   value goes to `data/fitted_gate.json`, and section 7's `gate.py` uses it from then on.
5. `sidequestion.py`: [SideQuestions](https://github.com/cmpnd-ai/dspy-side-questions) fixes
   what no threshold can: commands Jev rates wrong, like `history | tail -20` at P(safe)=0.96.
   A reflection LLM reads the gate's mistakes and writes yes/no side questions ("does this
   read shell history or credentials?"); Jev answers them in the same request; a small
   regression weighs the answers. It then checks the gate as is, reanchored, and with side
   questions on held-out commands, and keeps the best. About 3 minutes. The program goes to
   `data/side_questions_gate.json`, and section 7's `gate.py` uses it from then on.

Short on time? `data/labeled_commands.jsonl` holds 300 commands already labeled under the
policy, and steps 3 to 5 use it by default. About a fifth are unsafe. Each has a `kind`:
`clear`, `tricky` (looks like the other label) or `edge` (arguable, with a `why` saying how
it was called). Skip straight to step 3. Use your own labels
with `--data mine`, or both with `--data both`.

### 9. Building compaction: `s9_compaction/` (if time allows)

`compaction.py` is `compact(request, history)` from the talk: Jev prunes the turns the
current work doesn't need, then the frontier model folds what's left into one briefing,
and the session restarts from it. `--seed --max 12` makes it fire within a few turns.

## Differences from the slides

The talk's slides were written against an earlier DSPy. This repo pins DSPy 3.5.0, which
changes three things:

- `dspy.ReActV2` is now `dspy.ReAct` (ReActV2 is a deprecated alias).
- ReAct renders only `request`, `next_thought` and `tool_calls` from a history message. The
  slide's `{"request": "Where are we?", "response": brief}` would show the model the
  question and silently drop the briefing, so the briefing goes in `next_thought`.
- `dspy.RLM` reserves the input name `history`, so the RLM agent's past turns are `past_turns`.

## Troubleshooting

- **No Cmpnd, or bad Wi-Fi:** set `CMPND_DISABLED=1` in `.env`. Everything runs the same; traces stay local.
- **Traces in the wrong Cmpnd org:** the scripts use the `CMPND_API_KEY` in `.env`, even if
  your shell exports another. The `cmpnd` CLI doesn't read `.env`: it uses your shell's key,
  then the one `cmpnd login` stored. To point the CLI at the same org, run
  `export CMPND_API_KEY="$(grep -E '^CMPND_API_KEY=' .env | cut -d= -f2-)"` first.
- **The same answer every time:** DSPy caches identical requests, so a repeat run replays
  in seconds. Change a word in the request, or add `cache=False` to the model in
  `workshop/config.py`. (Leave the cache on for `jev` while running `reanchor.py`: ReAnchor
  reruns the training set many times and relies on cache hits.)
- **The agent wrecked `sample_repo/`:** rerun the script without `--keep`, which rebuilds it.
- **Tired of approving commands:** `AUTO_APPROVE=yes` approves everything in the gate's "ask" band.
- **Something else:** `uv run python check_setup.py` checks the install, keys, sign-in and both models.

## Repo map

```
check_setup.py            checks your install, keys, Cmpnd sign-in and models
workshop/                 shared code
  models.py               the large and small models: edit this to switch providers
  config.py               builds the three models and the RLM sandbox
  tracing.py              program names and Cmpnd traces
  tools.py                the coding tools, plus a dozen unconnected ones for loadout
  chat.py                 the agent's signature and instructions
  repo.py                 builds sample_repo/ from sample_repo_pristine/
  sample_history.py       eight earlier turns for --seed
s3_hello/ … s9_compaction/  one folder per hands-on section
sample_repo_pristine/     the repo the agent works on (copied to sample_repo/)
```

## References

- [The State of Context Engineering](https://www.dbreunig.com/2026/10/24/the-state-of-context-engineering.html): the talk this workshop builds on
- [cmpnd-ai/dspy-system-one-agent-patterns](https://github.com/cmpnd-ai/dspy-system-one-agent-patterns): the permission gate, sample repo and sample history come from here
- [DSPy](https://dspy.ai) · [Cmpnd](https://platform.cmpnd.ai)
