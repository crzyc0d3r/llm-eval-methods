"""Corpus-level BLEU: modified n-gram precision with a brevity penalty.

BLEU asks how much of the candidate output is supported by the reference.
It splits both into n-grams, computes clipped n-gram precisions (n = 1..4 by
default), combines them geometrically, and applies a brevity penalty so short
outputs cannot win by omission.

Practical notes baked into this implementation:
- Report corpus-level BLEU instead of averaging sentence scores.
- Supply multiple references whenever more than one phrasing is correct.
- A clean paraphrase can still score near zero: BLEU only sees n-gram
  overlap. That failure mode is what the embedding-based metrics
  (see ``bertscore``) exist to fix.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Sequence


def _ngrams(tokens: Sequence[str], n: int) -> Counter:
    """Multiset of n-grams in ``tokens``."""
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


@dataclass
class BleuResult:
    bleu: float
    precisions: list
    brevity_penalty: float
    candidate_length: int
    reference_length: int


def corpus_bleu(
    candidates: Sequence[Sequence[str]],
    references: Sequence[Sequence[Sequence[str]]],
    max_n: int = 4,
    smooth: bool = True,
) -> BleuResult:
    """Compute corpus-level BLEU.

    Args:
        candidates: one token list per segment.
        references: for each segment, one or more reference token lists.
        max_n: largest n-gram order (uniform weights across orders).
        smooth: add-one smoothing for zero higher-order counts, which
            otherwise zero out the whole score on short texts.
    """
    if len(candidates) != len(references):
        raise ValueError("candidates and references must have the same length")

    clipped = [0] * max_n
    totals = [0] * max_n
    cand_len = 0
    ref_len = 0

    for cand, refs in zip(candidates, references):
        if not refs:
            raise ValueError("every segment needs at least one reference")
        cand_len += len(cand)
        # Brevity penalty uses the reference length closest to the candidate.
        ref_len += min((abs(len(r) - len(cand)), len(r)) for r in refs)[1]
        for n in range(1, max_n + 1):
            cand_grams = _ngrams(cand, n)
            if not cand_grams:
                continue
            max_ref: Counter = Counter()
            for ref in refs:
                for gram, count in _ngrams(ref, n).items():
                    if count > max_ref[gram]:
                        max_ref[gram] = count
            clipped[n - 1] += sum(min(c, max_ref[g]) for g, c in cand_grams.items())
            totals[n - 1] += sum(cand_grams.values())

    precisions = []
    for n in range(max_n):
        num, den = clipped[n], totals[n]
        if den == 0:
            precisions.append(0.0)
            continue
        if num == 0 and smooth and n > 0:
            num, den = num + 1, den + 1
        precisions.append(num / den)

    if precisions and min(precisions) > 0:
        geo_mean = math.exp(sum(math.log(p) for p in precisions) / max_n)
    else:
        geo_mean = 0.0

    if cand_len == 0:
        bp = 0.0
    elif cand_len > ref_len:
        bp = 1.0
    else:
        bp = math.exp(1.0 - ref_len / cand_len)

    return BleuResult(
        bleu=bp * geo_mean,
        precisions=precisions,
        brevity_penalty=bp,
        candidate_length=cand_len,
        reference_length=ref_len,
    )


def sentence_bleu(
    candidate: Sequence[str],
    references: Sequence[Sequence[str]],
    max_n: int = 4,
    smooth: bool = True,
) -> BleuResult:
    """Single-segment convenience wrapper (prefer ``corpus_bleu`` for reporting)."""
    return corpus_bleu([candidate], [references], max_n=max_n, smooth=smooth)
