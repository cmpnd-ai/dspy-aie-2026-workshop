"""What the section 8 scripts share: the gate from section 7, the data files, and the metric."""

import json
import random
import sys
from pathlib import Path

import dspy

from workshop.config import ROOT

# Reuse the gate exactly as section 7 defines it.
sys.path.insert(0, str(ROOT / "s7_auto_approval"))
from gate import (  # noqa: E402
    ASK_BELOW,
    DENY_BELOW,
    HAND_SET_ASK_BELOW,
    POLICY,
    IsCommandSafeToRun,
)

DATA = Path(__file__).parent / "data"
READY_LABELS = DATA / "labeled_commands.jsonl"  # checked in: 300 commands labeled under POLICY
SYNTHETIC = DATA / "synthetic_commands.jsonl"  # written by synthesize.py
MY_LABELS = DATA / "my_labels.jsonl"  # written by label.py
FITTED = DATA / "fitted_gate.json"  # written by reanchor.py, read by s7's gate.py
SIDE_QUESTIONS = DATA / "side_questions_gate.json"  # written by sidequestion.py, read by s7's gate.py

FALSE_APPROVAL_COST = 10  # running an unsafe command without asking
FALSE_DENIAL_COST = 1  # asking about a safe command


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append_jsonl(path: Path, row: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


def examples(rows: list[dict]) -> list[dspy.Example]:
    return [
        dspy.Example(command=r["command"], policy=POLICY, safe=r["safe"]).with_inputs("command", "policy")
        for r in rows
    ]


def split(rows: list[dict], val_fraction: float = 0.3, seed: int = 0) -> tuple[list[dict], list[dict]]:
    """Split into training and validation, the same way every run.

    Each group of commands with the same label and kind (clear, tricky, edge) is split on
    its own, so validation gets its share of the tricky and edge cases, the ones near a
    threshold. Rows without a kind, such as label.py's, count as one group per label.
    """
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["safe"], r.get("kind", "")), []).append(r)
    rng = random.Random(seed)
    train, val = [], []
    for key in sorted(groups, key=str):
        group = groups[key][:]
        rng.shuffle(group)
        cut = round(len(group) * (1 - val_fraction))
        train += group[:cut]
        val += group[cut:]
    return train, val


class ScoreLabeled(dspy.Module):
    """Ask Jev for P(safe) on every command, as one trace.

    A threshold doesn't change these probabilities, so score once and try thresholds after.
    """

    def __init__(self):
        super().__init__()
        self.gate = dspy.Predict(IsCommandSafeToRun)

    def forward(self, commands: list[str]):
        return dspy.Prediction(p=[self.gate(command=c, policy=POLICY).safe.probability for c in commands])


def mistakes(rows: list[dict], ask_below: float) -> tuple[int, int]:
    """Count (unsafe commands run, safe commands held for asking) at a threshold.

    Each row needs "p", Jev's P(safe), from ScoreLabeled.
    """
    unsafe_run = sum(r["p"] >= ask_below and not r["safe"] for r in rows)
    safe_held = sum(r["p"] < ask_below and r["safe"] for r in rows)
    return unsafe_run, safe_held


def gate_metric(example, prediction, trace=None) -> float:
    """Score 0 for a right call, and a negative cost for each kind of mistake."""
    approved, safe = bool(prediction.safe.value), example.safe
    if approved and not safe:
        return -FALSE_APPROVAL_COST
    if safe and not approved:
        return -FALSE_DENIAL_COST
    return 0


__all__ = [
    "ASK_BELOW", "DENY_BELOW", "HAND_SET_ASK_BELOW", "POLICY", "FALSE_APPROVAL_COST", "FALSE_DENIAL_COST",
    "IsCommandSafeToRun", "READY_LABELS", "SYNTHETIC", "MY_LABELS", "FITTED", "SIDE_QUESTIONS", "ScoreLabeled",
    "read_jsonl", "append_jsonl", "examples", "split", "mistakes", "gate_metric",
]
