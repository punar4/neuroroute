"""Stage 4: graph planner. Turns an estimate into a DAG of nodes plus a compute budget.

The starting tier maximises expected utility:
    EU(t) = P(correct | start at t, one escalation allowed) - lambda * expected_cost(t) / cost(largest)
where P comes from the calibrated quality table and lambda from the user's budget knob.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from .config import DATA_DIR, Settings
from .schemas import Estimate, Node, Plan, Signals

# Prior P(correct) per difficulty for tiers 1..N. Replaced by measured values after calibration.
PRIOR_QUALITY = {
    "easy": [0.90, 0.95, 0.97, 0.98],
    "moderate": [0.60, 0.85, 0.92, 0.95],
    "hard": [0.30, 0.65, 0.85, 0.90],
}
EXPECTED_OUT_TOKENS = {1: 150, 2: 350, 3: 500, 4: 500}
CONTEXT_TOKENS = {"none": 0, "single": 3 * 180, "multi": 6 * 180}


KNN_PSEUDOCOUNT = 1.0   # how many "virtual neighbours" the class prior is worth


class Calibration:
    """Learned by calibrate.py: quality table, isotonic confidence maps, per-class thresholds."""

    def __init__(self, path: Path | None = None, defaults: dict | None = None):
        self.path = Path(path or DATA_DIR / "calibration.json")
        self.defaults = defaults or {}
        self.quality = {k: list(v) for k, v in PRIOR_QUALITY.items()}
        self.thresholds: dict[str, float] = {}
        self.isotonic: dict[str, list[list[float]]] = {}   # tier -> [xs, ys]
        self.meta: dict = {"source": "priors"}
        self.load()

    def load(self) -> None:
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.quality.update(data.get("quality", {}))
            self.thresholds = data.get("thresholds", {})
            self.isotonic = data.get("isotonic", {})
            self.meta = data.get("meta", {"source": str(self.path)})

    def save(self) -> None:
        self.meta["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self.path.write_text(json.dumps(
            {"quality": self.quality, "thresholds": self.thresholds, "isotonic": self.isotonic,
             "meta": self.meta}, indent=2))

    def calibrate_conf(self, tier: int, raw: float) -> float:
        """Map a raw combined score to P(correct) with the tier's isotonic curve (identity if none)."""
        curve = self.isotonic.get(str(tier))
        if not curve or len(curve[0]) < 2:
            return raw
        xs, ys = curve
        if raw <= xs[0]:
            return ys[0]
        if raw >= xs[-1]:
            return ys[-1]
        for i in range(1, len(xs)):
            if raw <= xs[i]:
                x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
                return y0 if x1 == x0 else y0 + (y1 - y0) * (raw - x0) / (x1 - x0)
        return ys[-1]

    def p(self, difficulty: str, tier: int) -> float:
        row = self.quality.get(difficulty, PRIOR_QUALITY["moderate"])
        return row[min(tier, len(row)) - 1]

    def threshold(self, difficulty: str, risk: str) -> float:
        for key in (f"{difficulty}|{risk}", f"*|{risk}"):
            if key in self.thresholds:
                return self.thresholds[key]
        if risk == "high":
            return float(self.defaults.get("high_risk_threshold", 0.8))
        return float(self.defaults.get("default_threshold", 0.7))


class Planner:
    def __init__(self, settings: Settings, calibration: Calibration):
        self.settings = settings
        self.cal = calibration

    def p_success(self, est: Estimate, tier: int) -> float:
        """P(tier answers correctly): the neighbours' record, shrunk toward the class prior.
        Few or distant neighbours -> mostly prior; many close neighbours -> mostly their record."""
        prior = self.cal.p(est.difficulty, tier)
        if not est.knn_success or str(tier) not in est.knn_success:
            return prior
        w = est.knn_weight
        return (w * est.knn_success[str(tier)] + KNN_PSEUDOCOUNT * prior) / (w + KNN_PSEUDOCOUNT)

    @staticmethod
    def cost_weight(budget: float) -> float:
        """lambda: how much one large-model-call's worth of cost is worth in probability of being right."""
        return 2.0 * (1.0 - budget) ** 2

    def escalation_worth(self, est: Estimate, signals: Signals, budget: float, conf: float, nxt: int) -> tuple[bool, str]:
        """Escalate only when the expected gain in correctness beats lambda x the next tier's cost.
        High-risk requests always escalate when unsure: a wrong answer there costs more than any call."""
        if est.risk == "high":
            return True, "high risk: escalate whenever unsure"
        top = max(s.tier for s in self.settings.tiers)
        cost_top = self.expected_cost(top, signals, est) or 1e-9
        gain = self.p_success(est, nxt) - conf
        price = self.cost_weight(budget) * self.expected_cost(nxt, signals, est) / cost_top
        if gain > price:
            return True, f"expected gain {gain:+.2f} > cost {price:.2f}"
        return False, f"expected gain {gain:+.2f} doesn't cover cost {price:.2f} at budget {budget:.2f}"

    def expected_cost(self, tier: int, signals: Signals, est: Estimate) -> float:
        spec = self.settings.tier(tier)
        tokens_in = 160 + signals.length_tokens + CONTEXT_TOKENS[est.retrieval]
        return spec.cost(tokens_in, EXPECTED_OUT_TOKENS.get(tier, 400))

    def plan(self, signals: Signals, est: Estimate, budget: float,
             force_tier: int | None = None, no_escalation: bool = False) -> Plan:
        tiers = [s.tier for s in self.settings.tiers]
        top = max(tiers)
        lam = self.cost_weight(budget)
        cost_top = self.expected_cost(top, signals, est) or 1e-9
        eu: dict[str, float] = {}
        est.p_success = {str(t): round(self.p_success(est, t), 4) for t in tiers}
        for t in tiers:
            p = est.p_success[str(t)]
            nxt = min(t + 1, top)
            p_casc = p + (1 - p) * est.p_success[str(nxt)] * 0.8 if t < top else p
            exp_cost = self.expected_cost(t, signals, est) + (1 - p) * (
                self.expected_cost(nxt, signals, est) if t < top else 0.0)
            eu[str(t)] = round(p_casc - lam * exp_cost / cost_top, 4)
        start = int(max(eu, key=eu.get))
        names = {s.tier: s.name for s in self.settings.tiers}
        odds = ", ".join(f"{names[t]} {est.p_success[str(t)]:.0%}" for t in tiers)
        reasons = [f"predicted success: {odds}",
                   f"budget {budget:.2f} -> lambda {lam:.2f}; best expected utility at tier {start}"]

        if est.risk == "high" and start < 2:
            start = 2
            reasons.append("high risk: start at tier 2 or above")
        if signals.has_image and start < 2:
            start = 2
            reasons.append("image request: start at tier 2")
        max_tier = top if budget >= 0.15 else min(start + 1, top)
        max_esc = int(self.settings.router.get("max_escalations", 2))
        if force_tier is not None:
            start = max_tier = force_tier
            reasons = [f"pinned to tier {force_tier} (baseline)"]
        if no_escalation or force_tier is not None:
            max_esc = 0

        verify = force_tier is None and (
            est.risk == "high" or (est.difficulty == "hard" and budget >= 0.5) or budget >= 0.85)
        math = signals.math_score >= 0.5
        tool_check = math
        self_consistency = math and est.difficulty == "hard"
        effort = None
        if est.difficulty == "hard":
            effort = "high" if budget >= 0.6 else "medium"
        elif est.difficulty == "easy":
            effort = "low"

        nodes: list[Node] = []
        pre: list[str] = []
        if signals.has_audio:
            nodes.append(Node(id="transcribe", type="transcribe"))
            pre.append("transcribe")
        if signals.has_image:
            nodes.append(Node(id="vision", type="vision", deps=list(pre)))
        if est.retrieval != "none":
            k = 6 if est.retrieval == "multi" else 3
            nodes.append(Node(id="retrieve", type="retrieve", params={"k": k, "mode": est.retrieval},
                              deps=list(pre)))
        gen_deps = [n.id for n in nodes]
        gen_id = f"generate_t{start}"
        nodes.append(Node(id=gen_id, type="generate", deps=gen_deps,
                          params={"tier": start, "samples": 2 if self_consistency else 1}))
        if tool_check:
            nodes.append(Node(id=f"tool_t{start}", type="tool", deps=[gen_id], params={"tool": "arithmetic", "tier": start}))
        if verify:
            nodes.append(Node(id=f"verify_t{start}", type="verify", deps=[gen_id], params={"tier": start}))

        return Plan(
            nodes=nodes, start_tier=start, max_tier=max_tier, max_escalations=max_esc,
            threshold=self.cal.threshold(est.difficulty, est.risk), verify=verify,
            self_consistency=self_consistency, tool_check=tool_check, reasoning_effort=effort,
            expected_utility=eu, reason="; ".join(reasons),
        )
