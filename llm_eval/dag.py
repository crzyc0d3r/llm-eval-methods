"""DAG evaluation: deterministic decision-tree rubric routing.

Scores flow through a decision tree where each node asks one narrow question
and the answer routes to the next node; the final leaf carries the score.
Deterministic branching means identical outputs get identical scores — no
judge temperature in the loop.

This fits rubrics with hard requirements and ordering: format compliance
first, required sections next, mandatory disclaimers before any quality
judgment. Put cheap deterministic checks near the root so expensive checks
only run on outputs that already passed the basics.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Tuple, Union


@dataclass(frozen=True)
class Leaf:
    score: float
    label: str


@dataclass
class Node:
    """One yes/no question; the answer routes to the next node or a leaf."""

    name: str
    predicate: Callable[[str], bool]
    if_true: Union["Node", Leaf] = field(default=Leaf(0.0, "unset"))
    if_false: Union["Node", Leaf] = field(default=Leaf(0.0, "unset"))


@dataclass
class DagResult:
    score: float
    label: str
    path: List[Tuple[str, bool]]  # (node name, answer) in visit order


def evaluate(root: Union[Node, Leaf], output: str, max_depth: int = 100) -> DagResult:
    """Walk the tree for one output and return the leaf plus the path taken."""
    path: List[Tuple[str, bool]] = []
    current: Union[Node, Leaf] = root
    for _ in range(max_depth):
        if isinstance(current, Leaf):
            return DagResult(score=current.score, label=current.label, path=path)
        answer = bool(current.predicate(output))
        path.append((current.name, answer))
        current = current.if_true if answer else current.if_false
    raise RuntimeError("evaluation exceeded max_depth; is the tree cyclic?")


def example_report_dag() -> Node:
    """Rubric for a structured status report, hard requirements in order:

    non-empty -> has SUMMARY section -> has RISKS section -> carries the
    mandatory disclaimer -> full marks. Each missing requirement routes to a
    lower-scoring leaf immediately, so a report with no summary never even
    gets its disclaimer checked.
    """

    def has(fragment: str) -> Callable[[str], bool]:
        return lambda text: fragment.lower() in text.lower()

    disclaimer = Node(
        name="mandatory disclaimer present",
        predicate=has("for internal use only"),
        if_true=Leaf(5.0, "compliant report"),
        if_false=Leaf(3.0, "missing mandatory disclaimer"),
    )
    risks = Node(
        name="has RISKS section",
        predicate=has("risks:"),
        if_true=disclaimer,
        if_false=Leaf(2.0, "missing risks section"),
    )
    summary = Node(
        name="has SUMMARY section",
        predicate=has("summary:"),
        if_true=risks,
        if_false=Leaf(1.0, "missing summary section"),
    )
    return Node(
        name="output is non-empty",
        predicate=lambda text: bool(text.strip()),
        if_true=summary,
        if_false=Leaf(0.0, "empty output"),
    )
