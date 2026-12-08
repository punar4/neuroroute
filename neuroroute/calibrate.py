"""Stage 8: self-calibration. Learns from measured outcomes:

1. quality table   P(correct | difficulty, tier): the planner's fallback when kNN evidence is thin
2. isotonic maps   raw confidence score -> calibrated P(correct), one monotone curve per tier
3. thresholds      per class, the lowest bar with a split-conformal guarantee: with probability
                   1 - delta, at most alpha of the answers accepted above the bar are wrong
4. kNN memory      every calibration query with its per-tier correctness

Input: tier runs written by eval/run_eval.py (one row per item x tier, with the router's raw
confidence for that attempt and the judge's verdict). Only the calibration split is used, and it
is split again by item: half A fits the isotonic curves, half B picks the thresholds, so the
guarantee is computed on data the curves never saw.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

from .config import DATA_DIR, RESULTS_DIR
from .planner import PRIOR_QUALITY, Calibration

GRID = [round(0.30 + 0.01 * i, 2) for i in range(70)]  # 0.30 .. 0.99


# ---------------------------------------------------------------- quality table
def fit_quality(runs: list[dict], max_tier: int, prior_weight: float = 2.0) -> dict[str, list[float]]:
    acc: dict[tuple[str, int], list[int]] = defaultdict(list)
    for r in runs:
        acc[(r["difficulty"], r["tier"])].append(1 if r["correct"] else 0)
    out = {}
    for diff, prior in PRIOR_QUALITY.items():
        row = []
        for t in range(1, max_tier + 1):
            xs = acc.get((diff, t), [])
            p0 = prior[min(t, len(prior)) - 1]
            row.append(round((sum(xs) + prior_weight * p0) / (len(xs) + prior_weight), 4))
        for i in range(1, len(row)):          # quality never decreases with a bigger tier
            row[i] = max(row[i], row[i - 1])
        out[diff] = row
    return out


# ---------------------------------------------------------------- isotonic regression
def isotonic_fit(xs: list[float], ys: list[float]) -> list[list[float]]:
    """Pool-adjacent-violators: the best non-decreasing step fit of ys on xs.
    Returns knots [x_centres, y_values] for linear interpolation."""
    pts = sorted(zip(xs, ys))
    blocks: list[list[float]] = []          # [sum_y, count, sum_x]
    for x, y in pts:
        blocks.append([y, 1, x])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            y2, n2, x2 = blocks.pop()
            blocks[-1][0] += y2
            blocks[-1][1] += n2
            blocks[-1][2] += x2
    kx = [round(b[2] / b[1], 4) for b in blocks]
    ky = [round(b[0] / b[1], 4) for b in blocks]
    return [kx, ky]


def fit_isotonic(runs: list[dict], max_tier: int, min_points: int = 8) -> dict[str, list[list[float]]]:
    out = {}
    for t in range(1, max_tier + 1):
        rows = [r for r in runs if r["tier"] == t]
        if len(rows) >= min_points:
            out[str(t)] = isotonic_fit([r["confidence"] for r in rows], [1.0 if r["correct"] else 0.0 for r in rows])
    return out


# ---------------------------------------------------------------- conformal thresholds
def _log_binom_cdf(k: int, n: int, p: float) -> float:
    if p <= 0:
        return 0.0
    if p >= 1:
        return 0.0 if k >= n else -math.inf
    terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
             + i * math.log(p) + (n - i) * math.log1p(-p) for i in range(k + 1)]
    m = max(terms)
    return m + math.log(sum(math.exp(t - m) for t in terms))


def clopper_pearson_upper(errors: int, n: int, delta: float) -> float:
    """Exact one-sided upper bound on the true error rate after seeing `errors` in `n`:
    the largest p with P(X <= errors | n, p) >= delta. True rate is below it w.p. >= 1 - delta."""
    if n == 0:
        return 1.0
    if errors >= n:
        return 1.0
    lo, hi = errors / n, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if _log_binom_cdf(errors, n, mid) > math.log(delta):
            lo = mid
        else:
            hi = mid
    return hi


def fit_thresholds(runs: list[dict], alpha: float = 0.1, delta: float = 0.1,
                   min_accepted: int = 5, by_difficulty: bool = False) -> dict[str, float]:
    """For each class, the lowest bar whose accepted answers have a Clopper-Pearson error bound
    <= alpha at confidence 1 - delta. Classes are risk levels (*|low, *|high) by default: with a
    calibration set of ~100 items, splitting further by difficulty leaves too few answers per class
    for the bound to mean anything. Pass by_difficulty=True once there's more data."""
    classes: dict[str, list[dict]] = defaultdict(list)
    for r in runs:
        classes[f"*|{r['risk']}"].append(r)
        if by_difficulty:
            classes[f"{r['difficulty']}|{r['risk']}"].append(r)
    out = {}
    for key, rows in classes.items():
        for tau in GRID:
            acc = [r for r in rows if r["confidence"] >= tau]
            if len(acc) < min_accepted:
                break
            errors = sum(1 for r in acc if not r["correct"])
            if clopper_pearson_upper(errors, len(acc), delta) <= alpha:
                out[key] = tau
                break
        if key not in out:
            print(f"  {key}: no bar meets alpha={alpha} with {len(rows)} runs; the default applies")
    return out


# ---------------------------------------------------------------- memory
def build_memory(runs: list[dict]) -> list[dict]:
    by_item: dict[str, list[dict]] = defaultdict(list)
    for r in runs:
        by_item[r["item_id"]].append(r)
    memory = []
    for rows in by_item.values():
        correct = sorted(r["tier"] for r in rows if r["correct"])
        first = rows[0]
        memory.append({
            "query": first["query"], "tier": correct[0] if correct else 0,
            "correct_by_tier": {str(r["tier"]): 1 if r["correct"] else 0 for r in rows},
            "domain": first.get("slice", "general"), "retrieval": first.get("retrieval", "none"),
            "source": "calibration",
        })
    return memory


# ---------------------------------------------------------------- driver
def calibrate(runs_path: Path, alpha: float = 0.1, delta: float = 0.1, max_tier: int = 3,
              out_dir: Path = DATA_DIR, seed: int = 11, by_difficulty: bool = False) -> dict:
    runs = [json.loads(l) for l in Path(runs_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    runs = [r for r in runs if r.get("split") == "calibration" and r.get("correct") is not None
            and r.get("confidence") is not None]
    if not runs:
        raise SystemExit("no calibration-split runs found; run eval/run_eval.py --tiers first")

    items = sorted({r["item_id"] for r in runs})
    random.Random(seed).shuffle(items)
    half_a = set(items[: len(items) // 2])
    runs_a = [r for r in runs if r["item_id"] in half_a]
    runs_b = [r for r in runs if r["item_id"] not in half_a]

    cal = Calibration(out_dir / "calibration.json")
    cal.quality = fit_quality(runs, max_tier)
    cal.isotonic = fit_isotonic(runs_a, max_tier)
    calibrated_b = [dict(r, confidence=cal.calibrate_conf(r["tier"], r["confidence"])) for r in runs_b]
    cal.thresholds = fit_thresholds(calibrated_b, alpha, delta, by_difficulty=by_difficulty)
    cal.meta = {"source": str(runs_path), "runs": len(runs), "alpha": alpha, "delta": delta,
                "isotonic_items": len(half_a), "threshold_items": len(items) - len(half_a)}
    cal.save()
    memory = build_memory(runs)
    (out_dir / "router_memory.jsonl").write_text(
        "\n".join(json.dumps(m) for m in memory) + "\n", encoding="utf-8")
    return {"quality": cal.quality, "thresholds": cal.thresholds,
            "isotonic_tiers": sorted(cal.isotonic), "memory": len(memory)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit NeuroRoute's quality table, confidence curves, "
                                             "conformal thresholds and kNN memory")
    ap.add_argument("--runs", default=str(RESULTS_DIR / "tier_runs.jsonl"))
    ap.add_argument("--alpha", type=float, default=0.1, help="max error rate among accepted answers")
    ap.add_argument("--delta", type=float, default=0.1, help="allowed chance the guarantee fails")
    ap.add_argument("--max-tier", type=int, default=3)
    ap.add_argument("--by-difficulty", action="store_true", help="separate bars per difficulty (needs more data)")
    args = ap.parse_args()
    print(json.dumps(calibrate(Path(args.runs), args.alpha, args.delta, args.max_tier,
                               by_difficulty=args.by_difficulty), indent=2))


if __name__ == "__main__":
    main()
