"""ROUGE: recall-oriented overlap — how much of the reference is covered?

ROUGE flips BLEU's direction and measures recall: the share of the reference
that appears in the output. ROUGE-N counts n-gram overlap; ROUGE-L uses the
longest common subsequence, which tolerates reordering better than ROUGE-2.

Recall alone rewards verbosity — a candidate that dumps everything covers any
reference — so this module always reports precision and F1 alongside recall,
and multi-reference scoring takes the best F1 across references.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Sequence


@dataclass
class RougeScore:
    precision: float
    recall: float
    f1: float


def _ngrams(tokens: Sequence[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def _prf(matches: float, cand_total: float, ref_total: float) -> RougeScore:
    p = matches / cand_total if cand_total else 0.0
    r = matches / ref_total if ref_total else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return RougeScore(precision=p, recall=r, f1=f)


def rouge_n(
    candidate: Sequence[str],
    references: Sequence[Sequence[str]],
    n: int = 1,
) -> RougeScore:
    """ROUGE-N against one or more references (best F1 wins)."""
    cand_grams = _ngrams(candidate, n)
    best = RougeScore(0.0, 0.0, 0.0)
    for ref in references:
        ref_grams = _ngrams(ref, n)
        overlap = sum((cand_grams & ref_grams).values())
        score = _prf(overlap, sum(cand_grams.values()), sum(ref_grams.values()))
        if score.f1 >= best.f1:
            best = score
    return best


def _lcs_len(a: Sequence[str], b: Sequence[str]) -> int:
    """Longest common subsequence length, O(len(a) * len(b)) with two rows."""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        curr = [0] * (len(b) + 1)
        ai = a[i - 1]
        for j in range(1, len(b) + 1):
            if ai == b[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev = curr
    return prev[len(b)]


def rouge_l(
    candidate: Sequence[str],
    references: Sequence[Sequence[str]],
) -> RougeScore:
    """ROUGE-L: longest-common-subsequence based, order-tolerant."""
    best = RougeScore(0.0, 0.0, 0.0)
    for ref in references:
        lcs = _lcs_len(candidate, ref)
        score = _prf(lcs, len(candidate), len(ref))
        if score.f1 >= best.f1:
            best = score
    return best
