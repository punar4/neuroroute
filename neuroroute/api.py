"""HTTP API: OpenAI-compatible endpoint, streaming route events for the UI, feedback, stats."""
from __future__ import annotations

import asyncio
import json
import os
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from .config import RESULTS_DIR, ROOT, get_settings
from .router import Router
from .schemas import Attachment, RouteRequest

PRESETS = {"neuroroute-eco": 0.15, "neuroroute-auto": 0.5, "neuroroute-max": 0.9}


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.router = Router()
    yield
    await app.state.router.registry.aclose()


app = FastAPI(title="NeuroRoute", version="0.2.0",
              description="Self-optimizing AI inference router", lifespan=lifespan)

# --- CORS: lets a separately hosted frontend (e.g. a Lovable app) call this API ----------
# NEUROROUTE_CORS_ORIGINS is a comma-separated list of allowed origins; empty = same-origin only.
_cors_origins = [o.strip() for o in os.getenv("NEUROROUTE_CORS_ORIGINS", "").split(",") if o.strip()]
if _cors_origins:
    from fastapi.middleware.cors import CORSMiddleware
    app.add_middleware(CORSMiddleware, allow_origins=_cors_origins,
                       allow_methods=["GET", "POST"], allow_headers=["*"])

# --- protection for a public demo: free-tier quotas are easy to burn -------------------
RATE_LIMIT_PER_MIN = int(os.getenv("NEUROROUTE_RATE_LIMIT", "30"))
_hits: dict[str, deque] = defaultdict(deque)


def rate_limited(request: Request) -> None:
    """Sliding-window limit on routed requests per client IP (0 disables)."""
    if RATE_LIMIT_PER_MIN <= 0:
        return
    ip = request.headers.get("x-forwarded-for", request.client.host if request.client else "?").split(",")[0]
    now, window = time.monotonic(), _hits[ip]
    while window and now - window[0] > 60:
        window.popleft()
    if len(window) >= RATE_LIMIT_PER_MIN:
        raise HTTPException(429, f"Rate limit: {RATE_LIMIT_PER_MIN} requests per minute. Try again shortly.")
    window.append(now)


def api_key_required(request: Request) -> None:
    """If NEUROROUTE_API_KEY is set, programmatic endpoints need it (Bearer or x-api-key)."""
    key = os.getenv("NEUROROUTE_API_KEY")
    if not key:
        return
    sent = request.headers.get("x-api-key") or request.headers.get("authorization", "").removeprefix("Bearer ").strip()
    if sent != key:
        raise HTTPException(401, "Missing or wrong API key.")


def router_of(request: Request) -> Router:
    return request.app.state.router


@app.get("/results/pareto.png", include_in_schema=False)
async def pareto_png():
    path = RESULTS_DIR / "pareto.png"
    if not path.exists():
        raise HTTPException(404, "No chart yet. Run python -m eval.report.")
    return FileResponse(path)


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/healthz")
async def healthz(request: Request):
    r = router_of(request)
    return {"ok": True, "mode": r.s.mode, "kb_chunks": len(r.kb.chunks),
            "memory": len(r.estimator.memory), "embedder": getattr(r.embedder, "name", "?"),
            "calibration": r.cal.meta}


@app.get("/v1/config")
async def config(request: Request):
    s = router_of(request).s
    return {"mode": s.mode,
            "tiers": [{"tier": t.tier, "name": t.name, "id": t.id, "provider": t.provider,
                       "price_in": t.price_in, "price_out": t.price_out} for t in s.tiers],
            "roles": {k: {"id": v.id, "provider": v.provider} for k, v in s.roles.items()},
            "router": s.router}


@app.post("/v1/route", dependencies=[Depends(api_key_required), Depends(rate_limited)])
async def route(req: RouteRequest, request: Request):
    return (await router_of(request).route(req)).model_dump()


@app.post("/v1/route/stream", dependencies=[Depends(rate_limited)])
async def route_stream(req: RouteRequest, request: Request):
    """Server-sent events: start, signals, estimate, plan, node_start/node_end, confidence,
    escalate, final. The UI draws the pathway graph from these as they arrive."""
    queue: asyncio.Queue = asyncio.Queue()

    async def emit(ev: dict) -> None:
        await queue.put(ev)

    async def worker():
        try:
            await router_of(request).route(req, emit)
        except Exception as exc:  # surface errors to the UI instead of hanging
            await queue.put({"event": "error", "message": str(exc)[:500]})
        finally:
            await queue.put(None)

    task = asyncio.create_task(worker())

    async def stream():
        try:
            while True:
                ev = await queue.get()
                if ev is None:
                    break
                yield f"data: {json.dumps(ev, default=str)}\n\n"
        finally:
            task.cancel()

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


class ChatBody(BaseModel):
    model: str = "neuroroute-auto"
    messages: list[dict[str, Any]]
    neuroroute: dict[str, Any] | None = None   # {"budget": 0.3, "max_latency_ms": 2000}
    temperature: float | None = None
    max_tokens: int | None = None


@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [{"id": k, "object": "model", "owned_by": "neuroroute",
                                        "budget": v} for k, v in PRESETS.items()]}


@app.post("/v1/chat/completions", dependencies=[Depends(api_key_required), Depends(rate_limited)])
async def chat_completions(body: ChatBody, request: Request):
    """Drop-in OpenAI-compatible endpoint. Pick a preset model name or pass neuroroute.budget."""
    user_msgs = [m for m in body.messages if m.get("role") == "user"]
    if not user_msgs:
        raise HTTPException(400, "at least one user message is required")
    if len(json.dumps(body.messages)) > 8_000_000:
        raise HTTPException(413, "request too large")
    content = user_msgs[-1].get("content")
    text, attachments = "", []
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        for part in content:
            if part.get("type") == "text":
                text += part.get("text", "")
            elif part.get("type") == "image_url":
                attachments.append(Attachment(type="image", data_url=part["image_url"]["url"]))
    if not text.strip() and not attachments:
        raise HTTPException(400, "the last user message is empty")
    opts = body.neuroroute or {}
    budget = float(opts.get("budget", PRESETS.get(body.model, 0.5)))
    result = await router_of(request).route(RouteRequest(
        query=text, attachments=attachments, budget=budget,
        max_latency_ms=opts.get("max_latency_ms")))
    tin = sum(t.tokens_in for t in result.trace)
    tout = sum(t.tokens_out for t in result.trace)
    payload = {
        "id": f"chatcmpl-{result.request_id}", "object": "chat.completion", "created": int(time.time()),
        "model": body.model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": result.answer},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": tin, "completion_tokens": tout, "total_tokens": tin + tout},
        "neuroroute": {
            "request_id": result.request_id, "status": result.status, "tier": result.tier_used,
            "confidence": result.confidence, "escalations": result.escalations,
            "cost_usd": result.cost_usd, "always_large_cost_usd": result.baseline_large_cost_usd,
            "latency_ms": result.latency_ms, "path": [t.id for t in result.trace],
        },
    }
    headers = {"x-neuroroute-tier": str(result.tier_used), "x-neuroroute-status": result.status,
               "x-neuroroute-cost-usd": f"{result.cost_usd:.8f}"}
    return JSONResponse(payload, headers=headers)


class Feedback(BaseModel):
    request_id: str
    good: bool


@app.post("/v1/feedback")
async def feedback(fb: Feedback, request: Request):
    status = await router_of(request).feedback(fb.request_id, fb.good)
    if status != "ok":
        raise HTTPException(404, "unknown request_id")
    return {"ok": True}


@app.get("/v1/stats")
async def stats(request: Request):
    r = router_of(request)
    data = r.store.stats() if r.store else {}
    data["cache_entries"] = len(r.cache)
    data["memory"] = len(r.estimator.memory)
    return data


@app.get("/v1/recent")
async def recent(request: Request, limit: int = 20):
    r = router_of(request)
    return r.store.recent(limit) if r.store else []


@app.get("/v1/benchmark")
async def benchmark():
    path = RESULTS_DIR / "benchmark.json"
    if not path.exists():
        return {"available": False}
    data = json.loads(path.read_text(encoding="utf-8"))
    data["available"] = True
    return data
