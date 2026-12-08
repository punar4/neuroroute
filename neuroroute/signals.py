"""Stage 1: cheap signals extracted without any model call (target < 20 ms)."""
from __future__ import annotations

import re

from .schemas import RouteRequest, Signals

RISK_TERMS = [
    "fraud", "unauthorized", "unauthorised", "scam", "stolen", "hacked", "phishing", "chargeback",
    "dispute", "lawsuit", "legal", "lawyer", "sue", "police", "fir", "court", "complaint",
    "ombudsman", "compliance", "kyc", "aml", "money laundering", "frozen", "blocked account",
    "account blocked", "identity theft", "otp shared", "loan default", "medical", "diagnosis",
    "dosage", "suicide", "emergency", "tax notice", "penalty", "never made", "didn't make",
    "did not make", "don't recognise", "don't recognize", "do not recognise", "do not recognize",
    "liability", "lost money", "without permission", "without my permission",
]
MATH_WORDS = ["how many", "how much", "calculate", "total", "percent", "%", "sum", "average",
              "interest", "per month", "per day", "each", "remaining", "left", "difference"]
CODE_HINTS = ["```", "def ", "function", "class ", "stack trace", "traceback", "error:", "sql",
              "python", "javascript", "api", "regex", "exception"]
MULTI_HOP = ["compare", "difference between", " vs ", "versus", "and also", "both", "which is better",
             "pros and cons", "step by step", "explain why", "trade-off", "tradeoff"]


def _score(text: str, words: list[str], per_hit: float) -> tuple[float, list[str]]:
    hits = [w for w in words if w in text]
    return min(1.0, len(hits) * per_hit), hits


def extract(req: RouteRequest) -> Signals:
    q = req.query.strip()
    lower = f" {q.lower()} "
    numbers = re.findall(r"\d+(?:[.,]\d+)?", q)
    math_score, _ = _score(lower, MATH_WORDS, 0.25)
    math_score = min(1.0, math_score + 0.15 * min(len(numbers), 4))
    if len(numbers) < 2:
        math_score *= 0.5
    code_score, _ = _score(lower, CODE_HINTS, 0.35)
    risk_terms = [t for t in RISK_TERMS if re.search(rf"\b{re.escape(t)}\b", lower)]
    risk_score = min(1.0, len(risk_terms) * 0.45)
    multi = any(w in lower for w in MULTI_HOP) or q.count("?") >= 2
    return Signals(
        length_tokens=max(1, len(q) // 4),
        has_image=any(a.type == "image" for a in req.attachments),
        has_audio=any(a.type == "audio" for a in req.attachments),
        math_score=round(math_score, 3),
        code_score=round(code_score, 3),
        risk_score=round(risk_score, 3),
        risk_terms=risk_terms,
        multi_hop=multi,
        question_marks=q.count("?"),
    )
