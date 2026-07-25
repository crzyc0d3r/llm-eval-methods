"""Judge clients: one interface, an offline deterministic mock, an HTTP client.

Every judge-based metric in this toolkit (G-Eval, pairwise comparison,
juries, conversation scoring) needs only ``complete(prompt) -> JudgeResponse``.

Two implementations ship here:

- :class:`MockJudge` — deterministic heuristic judge so the whole toolkit
  runs offline. Its knobs (``bias``, ``noise``, ``position_preference``,
  ``length_preference``) exist to *simulate the documented failure modes of
  real judges* — stable per-family bias, position bias, verbosity bias — so
  the mitigations (order swapping, juries, calibration) can be demonstrated
  deterministically.
- :class:`OpenAIChatJudge` — minimal stdlib-only client for any
  OpenAI-compatible chat-completions endpoint. Requests logprobs so G-Eval
  can weight scores by token probability. Run judges at low temperature.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.request
from dataclasses import dataclass
from typing import Dict, Optional, Protocol

_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "for",
    "with", "is", "are", "was", "were", "be", "been", "this", "that", "it",
    "as", "at", "by", "from", "will", "your", "you", "please",
}


@dataclass
class JudgeResponse:
    """A judge's raw reply plus (optionally) probability mass per score token."""

    text: str
    score_token_probs: Optional[Dict[int, float]] = None


class JudgeClient(Protocol):
    name: str

    def complete(self, prompt: str, temperature: float = 0.0) -> JudgeResponse:
        ...


def _content_words(text: str) -> set:
    return {
        w
        for w in re.findall(r"[a-z0-9']+", text.lower())
        if len(w) > 2 and w not in _STOPWORDS
    }


def _extract_block(prompt: str, marker: str) -> str:
    """Text after ``marker`` up to the next ALL-CAPS marker line or end."""
    idx = prompt.find(marker)
    if idx < 0:
        return ""
    rest = prompt[idx + len(marker):]
    nxt = re.search(r"\n[A-Z][A-Z ]{2,}:", rest)
    return (rest[: nxt.start()] if nxt else rest).strip()


class MockJudge:
    """Deterministic heuristic judge for offline runs, demos, and tests.

    Scoring is lexical: overlap between the OUTPUT block and the TASK /
    CRITERIA / SOURCE context, mapped to a 1-5 scale, then shifted by the
    simulated failure-mode knobs:

    Args:
        name: shown in jury breakdowns.
        bias: constant added to every score (a judge family's stable bias —
            juries average noise away, but correlated judges share this).
        noise: magnitude of seeded pseudo-noise (per-call variation).
        seed: seed for the deterministic noise hash.
        position_preference: additive nudge toward OPTION A in pairwise
            prompts (position bias; the pairwise evaluator must swap orders
            to neutralize it).
        length_preference: score bonus per 100 characters of output
            (verbosity bias; judges prefer longer answers).
    """

    def __init__(
        self,
        name: str = "mock-judge",
        bias: float = 0.0,
        noise: float = 0.0,
        seed: int = 0,
        position_preference: float = 0.0,
        length_preference: float = 0.0,
    ) -> None:
        self.name = name
        self.bias = bias
        self.noise = noise
        self.seed = seed
        self.position_preference = position_preference
        self.length_preference = length_preference

    # -- internals ---------------------------------------------------------
    def _hash01(self, text: str) -> float:
        digest = hashlib.md5(f"{self.seed}:{self.name}:{text}".encode()).hexdigest()
        return int(digest[:8], 16) / 0xFFFFFFFF

    def _quality(self, output: str, context: str) -> float:
        """Heuristic 1-5 quality: context coverage plus verbosity knob."""
        out_words = _content_words(output)
        ctx_words = _content_words(context)
        coverage = len(out_words & ctx_words) / len(ctx_words) if ctx_words else 0.5
        score = 1.0 + 4.0 * min(1.0, coverage * 1.5)
        score += self.length_preference * (len(output) / 100.0)
        return score

    # -- protocol ----------------------------------------------------------
    def complete(self, prompt: str, temperature: float = 0.0) -> JudgeResponse:
        # Route on the most specific marker first: a scoring prompt may embed
        # step text that mentions "evaluation steps", so OUTPUT TO EVALUATE
        # takes precedence, then pairwise, then step generation.
        if "OUTPUT TO EVALUATE:" in prompt:
            return self._score_output(prompt)

        # Pairwise mode: pick between OPTION A and OPTION B.
        if "OPTION A:" in prompt and "OPTION B:" in prompt:
            task = _extract_block(prompt, "TASK:") + " " + _extract_block(prompt, "RUBRIC:")
            a = _extract_block(prompt, "OPTION A:")
            b = _extract_block(prompt, "OPTION B:")
            qa = self._quality(a, task) + self.position_preference
            qb = self._quality(b, task)
            if abs(qa - qb) < 0.05:
                return JudgeResponse(text="TIE")
            return JudgeResponse(text="A" if qa > qb else "B")

        # Phase-1 G-Eval request: emit evaluation steps derived from criteria.
        if "List the evaluation steps" in prompt:
            criteria = _extract_block(prompt, "CRITERIA:")
            items = [c.strip(" -.") for c in re.split(r"[;\n]", criteria)
                     if c.strip(" -.")]
            steps = [
                f"{i}. Check that the output satisfies: {item}."
                for i, item in enumerate(items, 1)
            ]
            steps.append(f"{len(items) + 1}. Weigh the checks and assign a 1-5 score.")
            return JudgeResponse(text="\n".join(steps))

        # Unrecognized prompt shape: neutral verdict keeps callers moving.
        return JudgeResponse(text="SCORE: 3",
                             score_token_probs={2: 0.15, 3: 0.7, 4: 0.15})

    def _score_output(self, prompt: str) -> JudgeResponse:
        """Rate the OUTPUT TO EVALUATE block on the 1-5 scale."""
        output = _extract_block(prompt, "OUTPUT TO EVALUATE:")
        context = " ".join(
            _extract_block(prompt, marker)
            for marker in ("TASK:", "CRITERIA:", "SOURCE:")
        )
        raw = self._quality(output, context) + self.bias
        raw += self.noise * (2.0 * self._hash01(output) - 1.0)
        score = int(round(min(5.0, max(1.0, raw))))

        # Concentrated but not one-hot probability mass, like a real judge.
        probs: Dict[int, float] = {score: 0.7}
        if score - 1 >= 1:
            probs[score - 1] = 0.15
        if score + 1 <= 5:
            probs[score + 1] = 0.15
        total = sum(probs.values())
        probs = {k: v / total for k, v in probs.items()}
        return JudgeResponse(text=f"SCORE: {score}", score_token_probs=probs)


class OpenAIChatJudge:
    """Minimal OpenAI-compatible chat-completions judge (stdlib only).

    Reads the API key from the ``OPENAI_API_KEY`` environment variable
    (never hardcode keys) and the endpoint from ``OPENAI_BASE_URL``
    (default ``https://api.openai.com/v1``). Requests top logprobs so
    G-Eval can compute probability-weighted scores.
    """

    def __init__(self, model: str = "gpt-4o-mini", base_url: Optional[str] = None,
                 timeout: float = 60.0) -> None:
        self.name = model
        self.model = model
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL")
                         or "https://api.openai.com/v1").rstrip("/")
        self.timeout = timeout

    def complete(self, prompt: str, temperature: float = 0.0) -> JudgeResponse:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Export it (or use MockJudge for "
                "offline runs)."
            )
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "logprobs": True,
            "top_logprobs": 5,
            "max_tokens": 400,
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        choice = body["choices"][0]
        text = choice["message"]["content"]
        probs = _digit_token_probs(choice)
        return JudgeResponse(text=text, score_token_probs=probs)


def _digit_token_probs(choice: dict) -> Optional[Dict[int, float]]:
    """Probability mass over integer score tokens from a logprobs payload."""
    import math

    content = (choice.get("logprobs") or {}).get("content") or []
    for tok in content:
        if tok.get("token", "").strip() in {"1", "2", "3", "4", "5"}:
            out: Dict[int, float] = {}
            for cand in tok.get("top_logprobs", []):
                t = cand.get("token", "").strip()
                if t in {"1", "2", "3", "4", "5"}:
                    out[int(t)] = out.get(int(t), 0.0) + math.exp(cand["logprob"])
            return out or None
    return None
