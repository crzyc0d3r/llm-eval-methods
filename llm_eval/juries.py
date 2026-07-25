"""LLM juries: several judges, independent verdicts, one averaged score.

A jury runs several judges independently over the same output and averages
their scores into one verdict. It exists because a single judge carries a
stable bias — including a preference for outputs from its own model family.

Design consequences implemented here:
- Mix model families: correlated judges average away noise but not bias, so
  the jury report includes per-judge scores and the spread, which is the
  tell for a family-correlated jury (tiny spread, shared blind spot).
- Several small judges often beat one large judge at lower cost.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Dict, List

from .geval import GEval
from .judges import JudgeClient


@dataclass
class JuryResult:
    mean_score: float
    per_judge: Dict[str, float]
    spread: float  # max - min: near zero can mean agreement OR shared bias
    stdev: float


def jury_scores(
    judges: List[JudgeClient],
    task: str,
    criteria: str,
    output: str,
    source: str = "",
) -> JuryResult:
    """Run a G-Eval grader under each judge independently and average."""
    if not judges:
        raise ValueError("a jury needs at least one judge")
    per_judge: Dict[str, float] = {}
    for judge in judges:
        grader = GEval(task=task, criteria=criteria, judge=judge)
        result = grader.score(output, source=source)
        per_judge[getattr(judge, "name", repr(judge))] = result.weighted_score
    values = list(per_judge.values())
    return JuryResult(
        mean_score=sum(values) / len(values),
        per_judge=per_judge,
        spread=max(values) - min(values),
        stdev=statistics.pstdev(values) if len(values) > 1 else 0.0,
    )
