"""G-Eval: judge scoring against auto-generated chain-of-thought steps.

G-Eval hands a task description and criteria to a judge model, has it
generate concrete evaluation steps (auto chain-of-thought), then scores each
output against those steps — with the final score weighted by the probability
the judge assigns to each score token, which turns a coarse 1-5 integer into
a smoother expected value.

Use it for subjective criteria with no reference answer. Criteria written as
a concrete checklist score far more consistently than adjectives ("covers
refund steps; apologizes once; under 120 words" beats "helpful and polite").
Run the judge at low temperature and calibrate against a small human-labeled
set (see ``human_eval``).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

from .judges import JudgeClient, JudgeResponse

_STEPS_PROMPT = """You are designing an evaluation.

TASK:
{task}

CRITERIA:
{criteria}

INSTRUCTIONS:
List the evaluation steps, one per line, that a careful grader should follow
to score an output for this task on a scale of {lo} to {hi}."""

_SCORE_PROMPT = """You are grading one output. Follow the evaluation steps.

TASK:
{task}

CRITERIA:
{criteria}

EVALUATION STEPS:
{steps}

SOURCE:
{source}

OUTPUT TO EVALUATE:
{output}

Respond with 'SCORE: <n>' where <n> is an integer from {lo} to {hi}."""


@dataclass
class GEvalResult:
    score: int
    weighted_score: float  # probability-weighted if logprobs were available
    steps: List[str]
    raw: str


@dataclass
class GEval:
    """A reusable grader for one (task, criteria) pair."""

    task: str
    criteria: str
    judge: JudgeClient
    scale: tuple = (1, 5)
    steps: List[str] = field(default_factory=list)

    def generate_steps(self) -> List[str]:
        """Phase 1: ask the judge to derive evaluation steps (cached)."""
        prompt = _STEPS_PROMPT.format(
            task=self.task, criteria=self.criteria,
            lo=self.scale[0], hi=self.scale[1],
        )
        resp = self.judge.complete(prompt, temperature=0.0)
        self.steps = [ln.strip() for ln in resp.text.splitlines() if ln.strip()]
        return self.steps

    def score(self, output: str, source: str = "") -> GEvalResult:
        """Phase 2: score one output against the cached steps."""
        if not self.steps:
            self.generate_steps()
        prompt = _SCORE_PROMPT.format(
            task=self.task, criteria=self.criteria,
            steps="\n".join(self.steps), source=source or "(none)",
            output=output, lo=self.scale[0], hi=self.scale[1],
        )
        resp = self.judge.complete(prompt, temperature=0.0)
        score = _parse_score(resp, self.scale)
        weighted = _weighted_score(resp, fallback=float(score))
        return GEvalResult(score=score, weighted_score=weighted,
                           steps=self.steps, raw=resp.text)


def _parse_score(resp: JudgeResponse, scale: tuple) -> int:
    m = re.search(r"SCORE:\s*(\d+)", resp.text)
    if not m:
        m = re.search(r"\b(\d+)\b", resp.text)
    if not m:
        raise ValueError(f"judge reply had no score: {resp.text!r}")
    return max(scale[0], min(scale[1], int(m.group(1))))


def _weighted_score(resp: JudgeResponse, fallback: float) -> float:
    """Expected score under the judge's token distribution, if available."""
    probs = resp.score_token_probs
    if not probs:
        return fallback
    total = sum(probs.values())
    return sum(k * p for k, p in probs.items()) / total if total else fallback
