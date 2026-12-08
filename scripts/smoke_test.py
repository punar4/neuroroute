"""Live smoke test: four requests that should take different different pathways.

    python scripts/smoke_test.py            # uses your .env keys (live mode)

Prints each request's pathway, tier, confidence, cost, tokens and latency, so you can check the
model IDs in config/models.yaml work before running the full benchmark.
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neuroroute.config import get_settings  # noqa: E402
from neuroroute.router import Router  # noqa: E402
from neuroroute.schemas import RouteRequest  # noqa: E402

REQUESTS = [
    ("easy", "Hi! Are you open on Sundays?"),
    ("handbook", "How long does a refund take for an international card payment, and is there a fee?"),
    ("high risk", "I see a card payment of 8,400 I never made, from 5 days ago. What's my liability?"),
    ("math", "I put 2,000 a month into Savings Pot for 6 months and withdraw 3,500. How much is left?"),
]


async def main() -> None:
    s = get_settings()
    print(f"mode: {s.mode}   tiers: {', '.join(t.id for t in s.tiers)}\n")
    router = Router(use_store=False)
    for label, q in REQUESTS:
        r = await router.route(RouteRequest(query=q, use_cache=False))
        errors = [f"{t.id}: {t.detail.get('error')}" for t in r.trace if t.status == "error"]
        print(f"[{label}] {q}")
        print(f"  path: {' -> '.join(t.id for t in r.trace)}")
        print(f"  {r.status}, tier {r.tier_used}, confidence {r.confidence:.2f}, "
              f"${r.cost_usd * 1000:.4f} per 1K, {r.latency_ms:.0f} ms")
        tin, tout = sum(t.tokens_in for t in r.trace), sum(t.tokens_out for t in r.trace)
        print(f"  tokens: {tin} in, {tout} out   routing overhead {r.routing_overhead_ms or 0:.0f} ms   "
              f"always-large would cost ${r.baseline_large_cost_usd * 1000:.4f} per 1K")
        print(f"  answer: {r.answer[:160]!r}")
        for e in errors:
            print(f"  ERROR {e}")
        print()
    await router.registry.aclose()


if __name__ == "__main__":
    asyncio.run(main())