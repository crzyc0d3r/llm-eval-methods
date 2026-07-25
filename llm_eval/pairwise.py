"""Pairwise LLM-as-Judge with position-bias mitigation.

The pairwise form feeds two outputs to a judge with a rubric and asks it to
pick the better one. It is the practical way to compare two models, prompts,
or retrieval configs when absolute scores drift.

Two known judge biases are handled explicitly:

- Position bias — judges prefer whichever answer appears first, so every
  comparison runs twice with the order swapped; only a verdict that survives
  the swap counts as a win, anything else is a tie.
- Length bias — judges prefer longer answers, so the result reports both
  lengths and flags large gaps for the caller to control for.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Tuple

from .judges import JudgeClient

_PROMPT = """Compare two candidate outputs for the same task.

TASK:
{task}

RUBRIC:
{rubric}

OPTION A:
{first}

OPTION B:
{second}

Which option better satisfies the rubric? Answer with exactly one of:
'A', 'B', or 'TIE'."""


@dataclass
class PairwiseResult:
    winner: str  # "A" | "B" | "TIE" — identities of the *original* outputs
    votes: List[Tuple[str, str]]  # (order shown, vote mapped to identity)
    position_consistent: bool
    length_gap_chars: int


def _parse_vote(text: str) -> str:
    m = re.search(r"\b(A|B|TIE)\b", text.upper())
    return m.group(1) if m else "TIE"


def compare(
    judge: JudgeClient,
    task: str,
    output_a: str,
    output_b: str,
    rubric: str = "Accuracy first, then completeness, then concision.",
) -> PairwiseResult:
    """Judge A vs B twice (both orders); disagreement between orders => TIE."""

    def ask(first: str, second: str, first_is_a: bool) -> str:
        prompt = _PROMPT.format(task=task, rubric=rubric, first=first, second=second)
        vote = _parse_vote(judge.complete(prompt, temperature=0.0).text)
        if vote == "TIE":
            return "TIE"
        picked_first = vote == "A"
        if first_is_a:
            return "A" if picked_first else "B"
        return "B" if picked_first else "A"

    v1 = ask(output_a, output_b, first_is_a=True)  # A shown in slot A
    v2 = ask(output_b, output_a, first_is_a=False)  # B shown in slot A

    if v1 == v2 and v1 != "TIE":
        winner = v1
    else:
        winner = "TIE"

    return PairwiseResult(
        winner=winner,
        votes=[("A-first", v1), ("B-first", v2)],
        position_consistent=(v1 == v2),
        length_gap_chars=abs(len(output_a) - len(output_b)),
    )
