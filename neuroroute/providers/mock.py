"""Deterministic offline provider so the whole system runs (and is tested) without API keys.

Bigger mock models are slower, cost more and are more confident on hard-looking requests,
which is enough to exercise routing, escalation and the UI. Mock answers are NOT real answers.
"""
from __future__ import annotations

import asyncio
import hashlib
import math
import os
import re
from typing import Any

from .base import ChatResult

LATENCY_S = {1: 0.12, 2: 0.35, 3: 0.9, 4: 1.2}
RISK_WORDS = ("fraud", "unauthori", "legal", "lawsuit", "stolen", "hacked", "scam", "police", "dispute")


def _text_of(messages: list[dict[str, Any]]) -> str:
    parts = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, str):
            parts.append(c)
        elif isinstance(c, list):
            parts.extend(p.get("text", "") for p in c if isinstance(p, dict))
    return "\n".join(parts)


def _unit(seed: str) -> float:
    return int(hashlib.sha256(seed.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def _hardness(user: str) -> float:
    q = user.split("QUESTION:")[-1].lower()
    h = min(len(q) / 600, 0.4)
    h += 0.3 * any(w in q for w in RISK_WORDS)
    h += 0.15 * bool(re.search(r"\d+.*\d+.*\d+", q))
    h += 0.15 * any(w in q for w in ("compare", "explain why", "step by step", "prove"))
    return min(h, 0.9)


class MockProvider:
    def __init__(self, tier_of: dict[str, int] | None = None):
        self.tier_of = tier_of or {}
        self.speed = float(os.getenv("NEUROROUTE_MOCK_SPEED", "1"))

    async def chat(self, model, messages, *, temperature=0.0, max_tokens=600,
                   logprobs=False, reasoning_effort=None) -> ChatResult:
        text_all = _text_of(messages)
        system = messages[0].get("content", "") if messages else ""
        tier = self.tier_of.get(model, 2)
        user = _text_of(messages[1:])
        await asyncio.sleep(LATENCY_S.get(tier, 0.5) * self.speed)
        jitter = _unit(f"{model}|{user}|{temperature}")

        if "ROLE:CLASSIFY" in system:
            h = _hardness("QUESTION: " + user)
            text = "EASY" if h < 0.2 else ("MODERATE" if h < 0.5 else "HARD")
        elif "ROLE:VERIFY" in system:
            score = 0.55 + 0.4 * jitter
            text = f"Mock verifier check.\nSCORE: {score:.2f}"
        elif "ROLE:JUDGE" in system:
            text = "Mock judge.\nVERDICT: " + ("CORRECT" if jitter > 0.3 else "INCORRECT")
        elif "ROLE:VISION" in system:
            text = "Receipt from Mock Mart, 12 Mar 2026. Items: Rice 2 x 120, Oil 1 x 300. TOTAL: 540.00"
        else:
            nums = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", user.split("QUESTION:")[-1])][:3]
            final = sum(nums) if nums else 0
            expr = " + ".join(str(int(n)) if n.is_integer() else str(n) for n in nums) or "0"
            text = f"[mock {model}] Here is a concise answer to your question."
            if "CONTEXT:" in user:
                text += " According to the handbook [1], this is covered."
            if nums:
                text += f"\nFINAL: {final:g}\nEXPR: {expr}"

        n_out = max(4, len(text) // 4)
        token_lp: list[float] = []
        if logprobs:
            p = (0.62 + 0.12 * tier) - _hardness(user) * (1.1 - 0.25 * tier) + 0.06 * (jitter - 0.5)
            p = min(max(p, 0.05), 0.99)
            token_lp = [math.log(p)] * n_out
        return ChatResult(
            text=text, model=model,
            tokens_in=max(1, len(text_all) // 4), tokens_out=n_out,
            latency_ms=LATENCY_S.get(tier, 0.5) * 1000 * max(self.speed, 0.01),
            token_logprobs=token_lp,
        )

    async def transcribe(self, model: str, audio: bytes, filename: str) -> ChatResult:
        await asyncio.sleep(0.3 * self.speed)
        return ChatResult(text="What is the daily UPI limit on my account?", model=model, latency_ms=300)
