"""Trajectory accuracy: score the agent's path, not just its answer.

Captures the agent's sequence of tool calls (with thoughts and observations
around them) and scores that path against the expected one. An agent can
reach the right answer through the wrong path — skipping a verification
step, calling the same tool five times, or getting lucky — so path quality
and outcome quality are reported separately, never blended.

Prerequisite in real systems: tracing has to be in place first, otherwise
there is no trajectory to score.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class ToolCall:
    name: str
    args: Tuple = ()  # hashable, so calls can live in multisets

    @staticmethod
    def of(name: str, **kwargs) -> "ToolCall":
        return ToolCall(name=name, args=tuple(sorted(kwargs.items())))


def _keys(calls: List[ToolCall], match_args: bool) -> List:
    return [c if match_args else c.name for c in calls]


def exact_match(actual: List[ToolCall], expected: List[ToolCall],
                match_args: bool = True) -> bool:
    """Strictest form: same calls, same order, same arguments."""
    return _keys(actual, match_args) == _keys(expected, match_args)


def in_order_score(actual: List[ToolCall], expected: List[ToolCall],
                   match_args: bool = False) -> float:
    """Fraction of the expected path realized in order (LCS / len(expected))."""
    a = _keys(actual, match_args)
    e = _keys(expected, match_args)
    if not e:
        return 1.0
    prev = [0] * (len(e) + 1)
    for i in range(1, len(a) + 1):
        curr = [0] * (len(e) + 1)
        for j in range(1, len(e) + 1):
            if a[i - 1] == e[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev = curr
    return prev[len(e)] / len(e)


def any_order_scores(actual: List[ToolCall], expected: List[ToolCall],
                     match_args: bool = False) -> Dict[str, float]:
    """Order-free multiset precision/recall/F1 over tool calls.

    Precision punishes redundant or stray calls; recall punishes skipped
    steps; F1 balances the two.
    """
    from collections import Counter

    a = Counter(_keys(actual, match_args))
    e = Counter(_keys(expected, match_args))
    overlap = sum((a & e).values())
    precision = overlap / sum(a.values()) if a else 0.0
    recall = overlap / sum(e.values()) if e else 1.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


@dataclass
class TrajectoryReport:
    exact: bool
    in_order: float
    any_order: Dict[str, float]
    outcome_score: float  # scored separately, never averaged into the path
    notes: List[str] = field(default_factory=list)


def evaluate_trajectory(actual: List[ToolCall], expected: List[ToolCall],
                        outcome_score: float,
                        match_args: bool = False) -> TrajectoryReport:
    """Full trajectory report: path metrics plus the separate outcome score."""
    report = TrajectoryReport(
        exact=exact_match(actual, expected, match_args=match_args),
        in_order=in_order_score(actual, expected, match_args=match_args),
        any_order=any_order_scores(actual, expected, match_args=match_args),
        outcome_score=outcome_score,
    )
    if report.outcome_score >= 0.9 and report.in_order < 0.6:
        report.notes.append(
            "right answer via the wrong path — do not let outcome mask process"
        )
    if report.any_order["precision"] < report.any_order["recall"]:
        report.notes.append("redundant or stray tool calls detected")
    if report.any_order["recall"] < 1.0:
        report.notes.append("expected steps were skipped")
    return report
