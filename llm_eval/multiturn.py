"""Multi-turn evaluation: the whole conversation is the unit.

Per-turn scoring misses failures that only appear over time: a persona that
drifts by turn seven, a fact stated in turn two and forgotten by turn nine,
answers that are individually fine but stop engaging with what the user
asked. These checks treat the conversation as one object and score role
adherence, knowledge retention across turns, and coherence.

Run them on real conversation logs rather than synthetic two-turn exchanges —
the failure modes being measured are exactly the ones that need many turns
to show up.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Sequence

from .judges import _content_words  # shared tokenizer keeps behavior aligned


@dataclass
class Turn:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass
class RetentionProbe:
    """A fact introduced earlier that some later assistant turn must recall.

    Args:
        fact: substring that counts as recalling the fact.
        asked_at: index of the turn whose reply should contain the fact.
    """

    fact: str
    asked_at: int


def role_adherence(turns: Sequence[Turn], banned_patterns: Sequence[str]) -> Dict:
    """Share of assistant turns free of banned behavior (persona breaks etc.)."""
    assistant_turns = [(i, t) for i, t in enumerate(turns) if t.role == "assistant"]
    violations = []
    for i, turn in assistant_turns:
        for pattern in banned_patterns:
            if re.search(pattern, turn.content, flags=re.IGNORECASE):
                violations.append({"turn": i, "pattern": pattern})
    n = len(assistant_turns)
    return {
        "adherence": 1.0 - (len({v["turn"] for v in violations}) / n) if n else 1.0,
        "violations": violations,
    }


def knowledge_retention(turns: Sequence[Turn],
                        probes: Sequence[RetentionProbe]) -> Dict:
    """Fraction of probes where the probed turn actually recalls the fact."""
    results = []
    for probe in probes:
        turn = turns[probe.asked_at]
        recalled = probe.fact.lower() in turn.content.lower()
        results.append({"fact": probe.fact, "turn": probe.asked_at,
                        "recalled": recalled})
    n = len(results)
    return {
        "retention": sum(r["recalled"] for r in results) / n if n else 1.0,
        "probes": results,
    }


def coherence(turns: Sequence[Turn], min_overlap: float = 0.12) -> Dict:
    """Flags assistant replies that do not engage with the preceding user turn.

    Heuristic: content-word overlap between each user turn and the assistant
    reply that follows it. Very low overlap marks a non-sequitur. (A judge
    model can replace this check for production use; the interface stays the
    same.)
    """
    flagged = []
    considered = 0
    for i in range(1, len(turns)):
        if turns[i].role != "assistant" or turns[i - 1].role != "user":
            continue
        considered += 1
        user_words = _content_words(turns[i - 1].content)
        reply_words = _content_words(turns[i].content)
        overlap = (len(user_words & reply_words) / len(user_words)) if user_words else 1.0
        if overlap < min_overlap:
            flagged.append({"turn": i, "overlap": round(overlap, 3)})
    return {
        "coherence": 1.0 - (len(flagged) / considered) if considered else 1.0,
        "flagged": flagged,
    }


def conversation_report(turns: Sequence[Turn],
                        banned_patterns: Sequence[str] = (),
                        probes: Sequence[RetentionProbe] = ()) -> Dict:
    """Combined conversation-level report (each dimension kept visible)."""
    ra = role_adherence(turns, banned_patterns)
    kr = knowledge_retention(turns, probes)
    co = coherence(turns)
    return {
        "role_adherence": ra,
        "knowledge_retention": kr,
        "coherence": co,
        "summary": {
            "role_adherence": round(ra["adherence"], 3),
            "knowledge_retention": round(kr["retention"], 3),
            "coherence": round(co["coherence"], 3),
        },
    }
