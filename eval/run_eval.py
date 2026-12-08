"""Runs the benchmark. Every model call is recorded to results/recordings.jsonl and replayed
on re-runs, so baselines are paid for once and router changes cost no new calls.

    python -m eval.run_eval --tiers                    # every item at every tier (baselines + calibration data)
    python -m neuroroute.calibrate                     # fit thresholds, quality table, kNN memory
    python -m eval.run_eval --router --split test      # NeuroRoute at several budgets, on the held-out split
    python -m eval.run_eval --router --split test --uncalibrated   # same, using priors only
    python -m eval.report                              # table + Pareto chart
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import mimetypes
import time
from pathlib import Path

from neuroroute.config import DATA_DIR, RESULTS_DIR, ROOT, get_settings
from neuroroute.estimator import load_memory
from neuroroute.planner import Calibration
from neuroroute.providers.registry import ProviderRegistry
from neuroroute.router import Router
from neuroroute.schemas import Attachment, RouteRequest
from .judge import grade

PRE_TYPES = ("transcribe", "vision", "retrieve")


def load_items(path: Path, split: str | None, slices: list[str] | None, limit: int | None) -> list[dict]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if split and split != "all":
        rows = [r for r in rows if r["split"] == split]
    if slices:
        rows = [r for r in rows if r["slice"] in slices]
    return rows[:limit] if limit else rows


def to_request(item: dict, **kw) -> RouteRequest:
    atts = []
    if item.get("image"):
        p = ROOT / item["image"]
        mime = mimetypes.guess_type(p.name)[0] or "image/png"
        atts.append(Attachment(type="image", data_url=f"data:{mime};base64,"
                               + base64.b64encode(p.read_bytes()).decode()))
    return RouteRequest(query=item["query"], attachments=atts, use_cache=False, **kw)


def answer_cost(result) -> float:
    """Cost of producing the answer alone (pre-processing + one sample), i.e. a plain baseline."""
    pre = sum(t.cost_usd for t in result.trace if t.type in PRE_TYPES)
    gen = [t for t in result.trace if t.type == "generate" and t.status == "ok"]
    if not gen:
        return pre
    g = gen[-1]
    return pre + g.cost_usd / max(int(g.detail.get("samples", 1)), 1)


async def run(args) -> None:
    settings = get_settings()
    RESULTS_DIR.mkdir(exist_ok=True)
    registry = ProviderRegistry(settings, record_path=RESULTS_DIR / "recordings.jsonl")
    # Tier runs always use priors + the seed memory, so calibration data doesn't depend on
    # an earlier calibration (no feedback loop between runs).
    use_priors = args.uncalibrated or args.tiers
    calibration = Calibration(path=Path("/nonexistent"), defaults=settings.router) if use_priors else None
    memory = load_memory(DATA_DIR / "seed_routes.jsonl") if use_priors else None
    router = Router(settings, registry=registry, use_store=False, online_learning=False,
                    calibration=calibration, memory=memory)
    judge_spec = settings.roles.get("judge", settings.roles["verifier"])
    judge_provider = registry.for_spec(judge_spec)
    items = load_items(Path(args.data), args.split, args.slices, args.limit)
    sem = asyncio.Semaphore(args.concurrency)
    out_path = RESULTS_DIR / ("tier_runs.jsonl" if args.tiers else "router_runs.jsonl")
    done_keys: set[str] = set()
    if out_path.exists() and not args.fresh:
        for l in out_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                done_keys.add(r["key"])
    elif args.fresh and out_path.exists():
        out_path.unlink()

    jobs = []
    tag = "priors" if args.uncalibrated else "calibrated"
    for item in items:
        if args.tiers:
            for spec in settings.tiers:
                jobs.append((item, {"force_tier": spec.tier}, f"{item['id']}|tier{spec.tier}"))
        else:
            for b in args.budgets:
                jobs.append((item, {"budget": b}, f"{item['id']}|{tag}|b{b}"))
    jobs = [j for j in jobs if j[2] not in done_keys]
    print(f"{len(items)} items, {len(jobs)} runs to do ({len(done_keys)} already done)")

    lock = asyncio.Lock()
    progress = {"n": 0}

    async def one(item, kw, key):
        async with sem:
            t0 = time.perf_counter()
            try:
                result = await router.route(to_request(item, **kw))
                correct, why = await grade(item, result.answer, judge_provider, judge_spec)
                err = None
            except Exception as exc:
                result, correct, why, err = None, None, "", str(exc)[:300]
            row = {
                "key": key, "item_id": item["id"], "split": item["split"], "slice": item["slice"],
                "query": item["query"], "scoring": item["scoring"], "error": err,
                "correct": correct, "judge_note": why,
                "wall_ms": round((time.perf_counter() - t0) * 1000, 1),
            }
            if result is not None:
                row.update({
                    "answer": result.answer[:600], "status": result.status, "confidence": result.confidence,
                    "parts": result.confidence_parts, "tier": result.tier_used, "escalations": result.escalations,
                    "cost": result.cost_usd, "answer_cost": answer_cost(result),
                    "latency_ms": result.latency_ms,
                    "overhead_ms": result.routing_overhead_ms,
                    "difficulty": result.estimate.difficulty if result.estimate else None,
                    "risk": result.estimate.risk if result.estimate else None,
                    "retrieval": result.estimate.retrieval if result.estimate else None,
                    "path": [t.id for t in result.trace],
                })
                if "force_tier" in kw:
                    row["tier"] = kw["force_tier"]
                else:
                    row["budget"] = kw["budget"]
                    row["system"] = f"NeuroRoute ({tag})"
            async with lock:
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                progress["n"] += 1
                if progress["n"] % 10 == 0 or progress["n"] == len(jobs):
                    print(f"  {progress['n']}/{len(jobs)} done")

    await asyncio.gather(*(one(*j) for j in jobs))
    rec = [c for c in registry._clients.values() if hasattr(c, "hits")]
    if rec:
        print(f"recordings: {sum(c.hits for c in rec)} replayed, {sum(c.misses for c in rec)} new calls")
    print(f"wrote {out_path}")
    await registry.aclose()


def main() -> None:
    ap = argparse.ArgumentParser(description="NeuroRoute benchmark runner")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--tiers", action="store_true", help="run every item at every fixed tier")
    mode.add_argument("--router", action="store_true", help="run NeuroRoute at several budgets")
    ap.add_argument("--data", default=str(DATA_DIR / "eval.jsonl"))
    ap.add_argument("--split", default="all", choices=["all", "calibration", "test"])
    ap.add_argument("--slices", nargs="*")
    ap.add_argument("--budgets", type=float, nargs="*", default=[0.1, 0.3, 0.5, 0.7, 0.9])
    ap.add_argument("--uncalibrated", action="store_true", help="use prior thresholds and the seed memory")
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--fresh", action="store_true", help="discard previous results for this mode")
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
