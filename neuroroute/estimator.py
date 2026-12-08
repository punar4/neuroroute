"""Stage 3: complexity estimator.

kNN over a memory of labelled queries (label = cheapest tier that answered correctly),
blended with rule features from the signals. If the neighbours disagree, a small model
breaks the tie. Output: difficulty, domain, risk, retrieval depth, modality.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .config import DATA_DIR, Settings
from .embeddings import cosine_top_k, get_embedder
from .prompts import classify_messages
from .schemas import Estimate, Signals

LLM_SCORE = {"EASY": 0.15, "MODERATE": 0.5, "HARD": 0.85}


def load_memory(path: Path | None = None) -> list[dict]:
    """Hand-labelled seed routes plus the calibrated memory (if calibration has run)."""
    candidates = [path] if path else [DATA_DIR / "seed_routes.jsonl", DATA_DIR / "router_memory.jsonl"]
    rows: list[dict] = []
    for p in candidates:
        if p and Path(p).exists():
            rows += [json.loads(line) for line in Path(p).read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows


def tier_outcomes(row: dict, max_tier: int) -> dict[str, float]:
    """Per-tier correctness for a memory row. Calibration rows store it directly; seed rows only
    store the cheapest tier that works, so assume every tier at or above it also works."""
    if row.get("correct_by_tier"):
        return {str(k): float(v) for k, v in row["correct_by_tier"].items()}
    label = int(row.get("tier") or 0)
    return {str(t): float(label > 0 and t >= label) for t in range(1, max_tier + 1)}


class Estimator:
    def __init__(self, settings: Settings, memory: list[dict] | None = None):
        self.settings = settings
        self.embedder = get_embedder()
        self.k = int(settings.router.get("knn_k", 5))
        self.tiebreak_agreement = float(settings.router.get("tiebreak_agreement", 0.5))
        self.set_memory(memory if memory is not None else load_memory())

    def set_memory(self, memory: list[dict]) -> None:
        self.memory = memory
        texts = [m["query"] for m in memory]
        self.matrix = self.embedder.encode(texts) if texts else np.zeros((0, 1), dtype=np.float32)

    def add_example(self, query: str, vec: np.ndarray, tier: int, domain: str, retrieval: str) -> None:
        """Online learning: a solved request becomes a new neighbour."""
        self.memory.append({"query": query, "tier": tier, "domain": domain, "retrieval": retrieval})
        self.matrix = np.vstack([self.matrix, vec[None, :]]) if self.matrix.size else vec[None, :]

    def _knn(self, vec: np.ndarray):
        hits = cosine_top_k(vec, self.matrix, self.k)
        hits = [(i, s) for i, s in hits if s > 0.05]
        if not hits:
            return None
        max_t = self.settings.max_tier
        weights = np.array([max(s, 0.0) ** 2 for _, s in hits]) + 1e-9
        tiers = np.array([self.memory[i]["tier"] or max_t for i, _ in hits], dtype=float)
        knn_tier = float((weights * tiers).sum() / weights.sum())
        votes: dict[int, float] = defaultdict(float)
        dom: dict[str, float] = defaultdict(float)
        ret: dict[str, float] = defaultdict(float)
        for (i, _), w in zip(hits, weights):
            m = self.memory[i]
            votes[m["tier"] or max_t] += w
            dom[m.get("domain", "general")] += w
            ret[m.get("retrieval", "none")] += w
        agreement = max(votes.values()) / weights.sum()
        neighbors = [{"query": self.memory[i]["query"][:90], "tier": self.memory[i]["tier"],
                      "similarity": round(s, 3)} for i, s in hits]
        success: dict[str, float] = {}
        for t in range(1, max_t + 1):
            vals = [tier_outcomes(self.memory[i], max_t).get(str(t), 0.0) for i, _ in hits]
            success[str(t)] = round(float((weights * np.array(vals)).sum() / weights.sum()), 4)
        return (knn_tier, float(agreement), max(dom, key=dom.get), max(ret, key=ret.get), neighbors,
                success, float(weights.sum()))

    async def estimate(self, signals: Signals, vec: np.ndarray, classify=None) -> Estimate:
        reasons: list[str] = []
        rule = (0.45 * signals.math_score + 0.55 * signals.risk_score + 0.25 * signals.multi_hop
                + 0.3 * signals.code_score + min(signals.length_tokens / 200, 0.35))
        rule = float(min(rule, 1.0))
        method = "rules"
        knn = self._knn(vec)
        knn_tier = agreement = None
        domain, retrieval_vote, neighbors, success, weight = "general", "none", [], None, 0.0
        if knn:
            knn_tier, agreement, domain, retrieval_vote, neighbors, success, weight = knn
            knn_norm = (knn_tier - 1) / max(self.settings.max_tier - 1, 1)
            score = 0.6 * knn_norm + 0.4 * rule
            method = "knn+rules"
            reasons.append(f"kNN expects tier {knn_tier:.1f} (agreement {agreement:.0%})")
        else:
            score = rule
        if classify is not None and (agreement is None or agreement < self.tiebreak_agreement):
            label = await classify(signals)
            if label in LLM_SCORE:
                score = 0.5 * score + 0.5 * LLM_SCORE[label]
                method += "+llm-tiebreak"
                reasons.append(f"neighbours disagreed; classifier says {label}")

        risk = "high" if signals.risk_score >= 0.45 else "low"
        if risk == "high":
            score = max(score, 0.4)
            reasons.append(f"risk terms: {', '.join(signals.risk_terms[:3])}")
        if signals.math_score >= 0.5:
            reasons.append("arithmetic detected")
        difficulty = "easy" if score < 0.33 else ("moderate" if score < 0.66 else "hard")

        retrieval = "none"
        sim, bar = signals.doc_similarity, self._relevance_bar
        if sim >= bar or (retrieval_vote != "none" and sim >= 0.8 * bar):
            retrieval = "multi" if (signals.multi_hop or retrieval_vote == "multi") else "single"
            reasons.append(f"knowledge-base match {sim:.2f}")
        modality = ["text"] + (["image"] if signals.has_image else []) + (["audio"] if signals.has_audio else [])
        if signals.has_image:
            reasons.append("image attached")
        if risk == "high" and domain == "general":
            domain = "risk"
        return Estimate(
            difficulty=difficulty, difficulty_score=round(score, 3),
            knn_tier=None if knn_tier is None else round(knn_tier, 2),
            agreement=None if agreement is None else round(agreement, 2),
            domain=domain, risk=risk, retrieval=retrieval, modality=modality,
            neighbors=neighbors, knn_success=success, knn_weight=round(weight, 3),
            method=method, reasons=reasons,
        )

    _relevance_bar: float = 0.35  # set by the router from the knowledge base


async def llm_classify(provider, spec, query: str) -> str | None:
    try:
        res = await provider.chat(spec.id, classify_messages(query), temperature=0.0,
                                  max_tokens=spec.max_tokens)
    except Exception:
        return None
    word = res.text.strip().upper().split()[0] if res.text.strip() else ""
    return word.strip(".,") if word.strip(".,") in LLM_SCORE else None
