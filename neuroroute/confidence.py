"""Stage 6: confidence check. Combines the cheapest valid signals into one 0..1 score."""
from __future__ import annotations

import re

from .tools import extract_final

HEDGES = re.compile(
    r"\b(i'?m not sure|i am not sure|not certain|cannot determine|can't determine|i don'?t know|"
    r"i(?:'m| am) unable to (?:answer|determine|find)|no information (?:about|on)|"
    r"(?:context|handbook) does not (?:say|mention|contain)|not mentioned in)\b", re.I)
SCORE_RE = re.compile(r"SCORE:\s*([01](?:\.\d+)?)", re.I)

WEIGHTS = {
    "prior": 0.5,          # calibrated P(correct) for this class and tier
    "logprob": 1.0,        # token probabilities, where the provider returns them
    "self_consistency": 1.0,
    "tool": 1.5,           # arithmetic recomputed in Python
    "grounding": 0.5,      # cites retrieved context
    "verify": 2.0,         # a different model grades the answer
    "hedge": 0.7,          # the answer itself says it is unsure
}


def logprob_conf(mean_prob: float) -> float:
    """Map geometric-mean token probability to a 0..1 confidence."""
    return max(0.0, min(1.0, (mean_prob - 0.3) / 0.65))


def answers_agree(a: str, b: str) -> bool:
    fa, fb = extract_final(a), extract_final(b)
    if fa is not None and fb is not None:
        return abs(fa - fb) <= max(1e-6, 1e-4 * abs(fa))
    ta, tb = set(re.findall(r"[a-z0-9]+", a.lower())), set(re.findall(r"[a-z0-9]+", b.lower()))
    if not ta or not tb:
        return False
    return len(ta & tb) / len(ta | tb) >= 0.5


def grounding_score(answer: str, context: list[str]) -> float:
    if not context:
        return 0.5
    cites = len(re.findall(r"\[\d+\]", answer))
    ans_words = set(re.findall(r"[a-z0-9]{4,}", answer.lower()))
    ctx_words = set(re.findall(r"[a-z0-9]{4,}", " ".join(context).lower()))
    overlap = len(ans_words & ctx_words) / max(len(ans_words), 1)
    return min(1.0, 0.35 + 0.35 * (cites > 0) + 0.4 * overlap)


def parse_verifier(text: str) -> float | None:
    m = SCORE_RE.search(text)
    return float(m.group(1)) if m else None


def combine(parts: dict[str, float]) -> float:
    total = sum(WEIGHTS[k] for k in parts)
    if not total:
        return 0.0
    return round(sum(WEIGHTS[k] * v for k, v in parts.items()) / total, 4)


def hedge_part(answer: str) -> float | None:
    return 0.25 if HEDGES.search(answer) else None
