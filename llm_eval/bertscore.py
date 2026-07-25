"""BERTScore-style semantic matching with a pluggable embedder.

Embeds candidate and reference tokens, matches every candidate token to its
most similar reference token by cosine similarity (and vice versa), and
reports precision, recall, and F1 over those similarities. This is the metric
that handles the paraphrase case n-gram metrics miss.

Caveats implemented here:
- Absolute values sit in a narrow high band; scores are only meaningful
  compared across systems. Optional baseline rescaling spreads the band.
- The embedding model must match your domain and language. The bundled
  ``HashingEmbedder`` is a deterministic, dependency-free stand-in so the
  toolkit runs offline; swap in real transformer embeddings for production
  (any object with ``embed(tokens) -> ndarray`` works).
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np


class Embedder(Protocol):
    def embed(self, tokens: Sequence[str]) -> np.ndarray:  # (len(tokens), dim)
        ...


class HashingEmbedder:
    """Deterministic character-n-gram hashing embedder (offline stand-in).

    Each token is padded ("#token#"), split into character n-grams, and each
    n-gram increments a CRC32-hashed dimension. Rows are L2-normalized so dot
    products are cosine similarities. Shared subwords give related tokens
    ("sitting"/"sat" share "#s") nonzero similarity — crude next to a real
    transformer, but deterministic and dependency-free.
    """

    def __init__(self, dim: int = 256, char_n: int = 3) -> None:
        self.dim = dim
        self.char_n = char_n

    def _token_vector(self, token: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float64)
        padded = f"#{token.lower()}#"
        grams = [
            padded[i : i + self.char_n]
            for i in range(max(1, len(padded) - self.char_n + 1))
        ]
        grams.append(padded)  # whole-word feature keeps exact matches strong
        for gram in grams:
            vec[zlib.crc32(gram.encode("utf-8")) % self.dim] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def embed(self, tokens: Sequence[str]) -> np.ndarray:
        if not tokens:
            return np.zeros((0, self.dim), dtype=np.float64)
        return np.stack([self._token_vector(t) for t in tokens])


@dataclass
class BertScoreResult:
    precision: float
    recall: float
    f1: float


def bert_score(
    candidate: Sequence[str],
    reference: Sequence[str],
    embedder: Embedder | None = None,
    rescale_baseline: float | None = None,
) -> BertScoreResult:
    """Greedy soft-matching P/R/F1 between candidate and reference tokens.

    Args:
        candidate: candidate tokens.
        reference: reference tokens.
        embedder: object with ``embed(tokens) -> (n, d) ndarray`` of
            L2-normalized rows. Defaults to :class:`HashingEmbedder`.
        rescale_baseline: optional baseline ``b``; scores are mapped through
            ``(s - b) / (1 - b)`` to spread the narrow high band.
    """
    if not candidate or not reference:
        return BertScoreResult(0.0, 0.0, 0.0)
    embedder = embedder or HashingEmbedder()
    e_cand = embedder.embed(candidate)
    e_ref = embedder.embed(reference)
    sim = e_cand @ e_ref.T  # cosine similarities (rows are unit vectors)

    precision = float(sim.max(axis=1).mean())  # each candidate token's best match
    recall = float(sim.max(axis=0).mean())  # each reference token's best match

    if rescale_baseline is not None:
        b = rescale_baseline
        precision = (precision - b) / (1 - b)
        recall = (recall - b) / (1 - b)

    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return BertScoreResult(precision=precision, recall=recall, f1=f1)
