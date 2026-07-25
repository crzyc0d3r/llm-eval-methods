"""Human evaluation: rubric aggregation, agreement, judge calibration.

Human annotation anchors everything else in an evaluation stack. It belongs
in two places: building the small calibration set that validates an automated
judge, and the final gate before release. Annotators score outputs across
defined dimensions, and the aggregate becomes the reference every automated
metric gets calibrated against.

Two disciplines are encoded here:
- Define the rubric before annotation, then measure inter-annotator
  agreement (Fleiss' kappa). Low agreement means the rubric is ambiguous,
  not that the annotators are wrong.
- Calibrate judges against human scores with correlation, not equality:
  a judge that tracks human rank order is usable even if its absolute
  numbers sit higher or lower.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np


def ratings_matrix(labels_per_item: Sequence[Sequence[int]],
                   categories: Sequence[int]) -> np.ndarray:
    """(n_items, n_categories) counts from per-item label lists."""
    cat_index = {c: i for i, c in enumerate(categories)}
    mat = np.zeros((len(labels_per_item), len(categories)), dtype=np.float64)
    for i, labels in enumerate(labels_per_item):
        for label in labels:
            mat[i, cat_index[label]] += 1
    return mat


def fleiss_kappa(mat: np.ndarray) -> float:
    """Fleiss' kappa for an (items x categories) count matrix.

    1.0 is perfect agreement, 0.0 is chance-level. Requires the same number
    of ratings per item.
    """
    n_raters = mat.sum(axis=1)
    if not np.all(n_raters == n_raters[0]):
        raise ValueError("every item needs the same number of ratings")
    n = float(n_raters[0])
    if n < 2:
        raise ValueError("need at least two raters")

    p_categories = mat.sum(axis=0) / mat.sum()
    p_items = ((mat * (mat - 1)).sum(axis=1)) / (n * (n - 1))
    p_bar = float(p_items.mean())
    p_e = float((p_categories**2).sum())
    if p_e >= 1.0:
        return 1.0
    return (p_bar - p_e) / (1 - p_e)


@dataclass
class Annotation:
    """One annotator's scores for one item across rubric dimensions."""

    annotator: str
    item_id: str
    scores: Dict[str, int]  # dimension -> score


def aggregate(annotations: List[Annotation]) -> Dict[str, Dict[str, float]]:
    """Mean score per item per dimension: {item_id: {dimension: mean}}."""
    sums: Dict[str, Dict[str, List[int]]] = {}
    for ann in annotations:
        item = sums.setdefault(ann.item_id, {})
        for dim, score in ann.scores.items():
            item.setdefault(dim, []).append(score)
    return {
        item_id: {dim: float(np.mean(vals)) for dim, vals in dims.items()}
        for item_id, dims in sums.items()
    }


def _ranks(values: Sequence[float]) -> np.ndarray:
    """Average ranks (ties share the mean rank), for Spearman."""
    arr = np.asarray(values, dtype=np.float64)
    order = arr.argsort()
    ranks = np.empty_like(arr)
    ranks[order] = np.arange(1, len(arr) + 1, dtype=np.float64)
    for val in np.unique(arr):
        mask = arr == val
        if mask.sum() > 1:
            ranks[mask] = ranks[mask].mean()
    return ranks


def pearson(a: Sequence[float], b: Sequence[float]) -> float:
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if x.std() == 0 or y.std() == 0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    return pearson(_ranks(a), _ranks(b))


def calibration_report(judge_scores: Sequence[float],
                       human_scores: Sequence[float]) -> Dict[str, float]:
    """How well an automated judge tracks the human calibration set."""
    if len(judge_scores) != len(human_scores):
        raise ValueError("score lists must align item-by-item")
    j = np.asarray(judge_scores, dtype=np.float64)
    h = np.asarray(human_scores, dtype=np.float64)
    return {
        "pearson": pearson(j, h),
        "spearman": spearman(j, h),
        "mean_gap": float((j - h).mean()),  # systematic offset (judge bias)
        "mean_abs_gap": float(np.abs(j - h).mean()),
    }
