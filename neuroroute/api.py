"""HTTP API: OpenAI-compatible endpoint, streaming route events for the UI, feedback, stats.

Access model (see docs/SECURITY.md)
- Public, no credentials: the web page, /healthz, /v1/config, /v1/models, /v1/stats (totals
  only), /v1/benchmark, POST /v1/session.
- Caller credentials (a session token from POST /v1/session, or an API key): every endpoint that
  spends model credits or touches stored requests. Callers only ever see, rate or delete their
  own requests.
- Admin key (x-admin-key): the full request log, the feedback review queue, internal config,
  spend counters and pinned-tier routing. Closed when NEUROROUTE_ADMIN_KEY is unset.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    StreamingResponse,
)
from pydantic import BaseModel, Field

from .config import RESULTS_DIR, ROOT
from .router import Router
from .schemas import MAX_ATTACHMENT_MB, MAX_QUERY_CHARS, Attachment, RouteRequest
from .security import (
    client_ip,
    constant_time_equal,
    issue_session,
    limit,
    limiter,
    owner_of,
    public_error,
    session_from,
    session_ttl_s,
    spend,
)

log = logging.getLogger("neuroroute.api")
logging.basicConfig(level=os.getenv("NEUROROUTE_LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")

PRESETS = {"neuroroute-eco": 0.15, "neuroroute-auto": 0.5, "neuroroute-max": 0.9}
MAX_BODY_BYTES = int(float(os.getenv("NEUROROUTE_MAX_BODY_MB", "8")) * 1024 * 1024)


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def route_limit() -> int:
    return _int_env("NEUROROUTE_RATE_LIMIT", 30)


def feedback_enabled() -> bool:
    """Public feedback can be switched off entirely (NEUROROUTE_FEEDBACK=0)."""
    return os.getenv("NEUROROUTE_FEEDBACK", "1") == "1"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.router = Router()
    yield
    await app.state.router.registry.aclose()


app = FastAPI(title="NeuroRoute", version="0.3.0",
              description="Self-optimizing AI inference router", lifespan=lifespan,
              docs_url="/docs", redoc_url=None)


# ------------------------------------------------------------------------------ middleware
_HOSTS = [h.strip() for h in os.getenv("NEUROROUTE_ALLOWED_HOSTS", "").split(",") if h.strip()]
if _HOSTS:   # reject forged Host headers (cf. the 2026 "BadHost" gateway bypasses)
    from starlette.middleware.trustedhost import TrustedHostMiddleware
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=_HOSTS)

_CORS = [o.strip() for o in os.getenv("NEUROROUTE_CORS_ORIGINS", "").split(",") if o.strip()]
if _CORS:
    from fastapi.middleware.cors import CORSMiddleware
    app.add_middleware(CORSMiddleware, allow_origins=_CORS, allow_methods=["GET", "POST", "DELETE"],
                       allow_headers=["content-type", "authorization", "x-api-key", "x-session-token"],
                       allow_credentials=False)


def _inline_script_hashes(html: str) -> str:
    """CSP hashes for the page's inline <script> blocks, so 'unsafe-inline' isn't needed."""
    out = []
    for body in re.findall(r"<script>(.*?)</script>", html, re.DOTALL):
        out.append("'sha256-" + base64.b64encode(hashlib.sha256(body.encode()).digest()).decode() + "'")
    return " ".join(out)


_INDEX_PATH = ROOT / "web" / "index.html"
_INDEX_HTML = _INDEX_PATH.read_text(encoding="utf-8") if _INDEX_PATH.exists() else ""
CSP = (
    "default-src 'self'; "
    f"script-src 'self' {_inline_script_hashes(_INDEX_HTML)}; "
    "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "font-src 'self' https://cdn.jsdelivr.net data:; "
    "img-src 'self' data: blob:; "
    "connect-src 'self'; "
    "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
)


@app.middleware("http")
async def guard(request: Request, call_next):
    """Body-size limit and security headers on every response."""
    length = request.headers.get("content-length")
    if length is not None:
        try:
            too_big = int(length) > MAX_BODY_BYTES
        except ValueError:
            return JSONResponse({"error": "bad_request", "message": "Invalid Content-Length."}, 400)
        if too_big:
            return JSONResponse({"error": "too_large",
                                 "message": f"Request body over {MAX_BODY_BYTES // (1024 * 1024)} MB."}, 413)
    elif request.method in ("POST", "PUT", "PATCH") and "chunked" in request.headers.get("transfer-encoding", ""):
        return JSONResponse({"error": "length_required", "message": "Send a Content-Length."}, 411)
    response = await call_next(request)
    h = response.headers
    h.setdefault("X-Content-Type-Options", "nosniff")
    h.setdefault("Referrer-Policy", "no-referrer")
    h.setdefault("X-Frame-Options", "DENY")
    h.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    h.setdefault("Cross-Origin-Opener-Policy", "same-origin")
    if request.url.path == "/":
        h["Content-Security-Policy"] = CSP
    else:
        h.setdefault("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'")
    if request.url.scheme == "https" or os.getenv("NEUROROUTE_HSTS") == "1" \
            or request.headers.get("x-forwarded-proto") == "https":
        h.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
    return response


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    ref = uuid.uuid4().hex[:10]
    log.exception("unhandled error ref=%s path=%s", ref, request.url.path)
    return JSONResponse({"error": "internal_error", "ref": ref,
                         "message": "Something went wrong. Quote this reference if you report it."}, 500)


@app.exception_handler(RequestValidationError)
async def invalid(request: Request, exc: RequestValidationError):
    # Field names and messages only; never echo the submitted values back.
    errors = [{"field": ".".join(str(p) for p in e.get("loc", [])[1:]), "message": e.get("msg", "")}
              for e in exc.errors()][:10]
    return JSONResponse({"error": "invalid_request", "details": errors}, 422)


# ------------------------------------------------------------------------------ callers
@dataclass(frozen=True)
class Caller:
    kind: Literal["session", "api_key", "admin"]
    owner: str            # hashed id that scopes stored requests
    spend_key: str


def _api_keys() -> list[str]:
    return [k.strip() for k in os.getenv("NEUROROUTE_API_KEY", "").split(",") if k.strip()]


def _sent_key(request: Request) -> str:
    return request.headers.get("x-api-key") or request.headers.get("authorization", "").removeprefix("Bearer ").strip()


def is_admin(request: Request) -> bool:
    key = os.getenv("NEUROROUTE_ADMIN_KEY", "")
    return bool(key) and constant_time_equal(request.headers.get("x-admin-key", ""), key)


def admin_required(request: Request) -> None:
    if not is_admin(request):
        raise HTTPException(401, "Admin key required.")


def caller_required(request: Request) -> Caller:
    """A session token or an API key; admins are callers too."""
    if is_admin(request):
        return Caller("admin", owner_of("admin"), "admin")
    sent = _sent_key(request)
    if sent:
        for k in _api_keys():
            if constant_time_equal(sent, k):
                kid = hashlib.sha256(k.encode()).hexdigest()[:16]
                return Caller("api_key", owner_of("key:" + kid), "key:" + kid)
    s = session_from(request)
    if s:
        return Caller("session", owner_of(s.sid), "s:" + s.sid)
    raise HTTPException(401, "Missing credentials: send a session token (POST /v1/session) "
                             "or an API key.", headers={"WWW-Authenticate": "Bearer"})


def router_of(request: Request) -> Router:
    return request.app.state.router


def _prepare(req: RouteRequest, who: Caller, request: Request) -> RouteRequest:
    """Rate limits, spend checks and admin-only options, applied before any model call."""
    limit(request, "route", route_limit())
    if not limiter.hit(f"route-c:{who.owner}", route_limit()):
        raise HTTPException(429, "Too many requests for this session or key.", headers={"Retry-After": "60"})
    if (req.force_tier is not None or req.no_escalation) and who.kind != "admin":
        raise HTTPException(403, "force_tier and no_escalation are admin-only.")
    spend.check(who.spend_key)
    if spend.remaining_fraction() < 0.2:          # near the daily cap: cheapest path only
        req = req.model_copy(update={"budget": min(req.budget, 0.1), "no_escalation": True})
    return req


# ------------------------------------------------------------------------------ public
@app.get("/", include_in_schema=False)
async def index():
    return HTMLResponse(_INDEX_HTML)


@app.get("/results/pareto.png", include_in_schema=False)
async def pareto_png():
    path = RESULTS_DIR / "pareto.png"
    if not path.exists():
        raise HTTPException(404, "No chart yet.")
    return FileResponse(path)


@app.get("/healthz")
async def healthz():
    return {"ok": True}


@app.get("/v1/config")
async def config(request: Request):
    """Public display fields only. Internal settings are at /v1/admin/config."""
    s = router_of(request).s
    return {"mode": "demo" if s.mode == "mock" else "live",
            "tiers": [{"tier": t.tier, "name": t.name} for t in s.tiers],
            "feedback_enabled": feedback_enabled(),
            "limits": {"requests_per_minute": route_limit(), "max_attachment_mb": MAX_ATTACHMENT_MB,
                       "max_query_chars": MAX_QUERY_CHARS, "session_ttl_s": session_ttl_s()},
            "privacy": {"retention_days": float(os.getenv("NEUROROUTE_RETENTION_DAYS", "7"))}}


@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [{"id": k, "object": "model", "owned_by": "neuroroute",
                                        "budget": v} for k, v in PRESETS.items()]}


@app.post("/v1/session")
async def new_session(request: Request):
    """A short-lived, signed token for the web page (or a quick curl test)."""
    limit(request, "session", _int_env("NEUROROUTE_SESSION_RATE_LIMIT", 10))
    token, s = issue_session()
    return {"token": token, "expires_at": int(s.exp)}


@app.get("/v1/stats")
async def stats(request: Request):
    """Aggregate totals only: no request text, ids or per-user data."""
    r = router_of(request)
    data = r.store.stats() if r.store else {}
    data["cache_entries"] = r.cache_size()
    data["memory"] = len(r.estimator.memory)
    return data


@app.get("/v1/benchmark")
async def benchmark():
    path = RESULTS_DIR / "benchmark.json"
    if not path.exists():
        return {"available": False}
    data = json.loads(path.read_text(encoding="utf-8"))
    data["available"] = True
    return data


# ------------------------------------------------------------------------------ callers
@app.post("/v1/route")
async def route(req: RouteRequest, request: Request, who: Caller = Depends(caller_required)):
    req = _prepare(req, who, request)
    result = await router_of(request).route(req, owner=who.owner)
    spend.charge(who.spend_key, result.cost_usd)
    return result.model_dump()


@app.post("/v1/route/stream")
async def route_stream(req: RouteRequest, request: Request, who: Caller = Depends(caller_required)):
    """Server-sent events: start, signals, estimate, plan, node_start/node_end, confidence,
    escalate, stop, final, error. The UI draws the pathway graph from these as they arrive.
    Closing the connection cancels the work, so no provider call outlives its client."""
    req = _prepare(req, who, request)
    queue: asyncio.Queue = asyncio.Queue()

    async def emit(ev: dict) -> None:
        await queue.put(ev)

    async def worker():
        try:
            result = await router_of(request).route(req, emit, owner=who.owner)
            spend.charge(who.spend_key, result.cost_usd)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            ref = uuid.uuid4().hex[:10]
            log.exception("route_stream failed ref=%s", ref)
            await queue.put({"event": "error", "code": public_error(exc), "ref": ref,
                             "message": "Routing failed. Quote this reference if you report it."})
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
            if not task.done():
                task.cancel()

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# --- OpenAI-compatible chat, with a strict schema (malformed input is a 422, never a 500) ----
class TextPart(BaseModel):
    type: Literal["text"]
    text: str = Field(max_length=MAX_QUERY_CHARS)


class ImageURL(BaseModel):
    url: str = Field(max_length=8_000_000, description="A base64 data URL; remote URLs are rejected")


class ImagePart(BaseModel):
    type: Literal["image_url"]
    image_url: ImageURL


class Message(BaseModel):
    role: Literal["system", "user", "assistant", "tool", "developer"]
    content: str | list[TextPart | ImagePart] | None = Field(None)


class NeuroOptions(BaseModel):
    budget: float | None = Field(None, ge=0.0, le=1.0)
    max_latency_ms: int | None = Field(None, ge=100, le=120_000)


class ChatBody(BaseModel):
    model: str = Field("neuroroute-auto", max_length=64)
    messages: list[Message] = Field(min_length=1, max_length=50)
    neuroroute: NeuroOptions | None = None
    temperature: float | None = Field(None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(None, ge=1, le=16_384)
    stream: bool = False


@app.post("/v1/chat/completions")
async def chat_completions(body: ChatBody, request: Request, who: Caller = Depends(caller_required)):
    """Drop-in OpenAI-compatible endpoint. Pick a preset model name or pass neuroroute.budget."""
    if body.model not in PRESETS:
        raise HTTPException(400, f"Unknown model. Use one of: {', '.join(PRESETS)}.")
    if body.stream:
        raise HTTPException(400, "stream=true is not supported yet; use /v1/route/stream.")
    user_msgs = [m for m in body.messages if m.role == "user"]
    if not user_msgs:
        raise HTTPException(400, "At least one user message is required.")
    content = user_msgs[-1].content
    text, attachments = "", []
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        for part in content:
            if isinstance(part, TextPart):
                text += part.text
            else:
                try:
                    attachments.append(Attachment(type="image", data_url=part.image_url.url))
                except ValueError:
                    raise HTTPException(400, "Images must be base64 data URLs (PNG, JPEG, WebP or GIF).") from None
    if len(text) > MAX_QUERY_CHARS:
        raise HTTPException(413, f"The message is over {MAX_QUERY_CHARS} characters.")
    if not text.strip() and not attachments:
        raise HTTPException(400, "The last user message is empty.")
    opts = body.neuroroute or NeuroOptions()
    budget = opts.budget if opts.budget is not None else PRESETS[body.model]
    req = _prepare(RouteRequest(query=text, attachments=attachments, budget=budget,
                                max_latency_ms=opts.max_latency_ms), who, request)
    result = await router_of(request).route(req, owner=who.owner)
    spend.charge(who.spend_key, result.cost_usd)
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
    request_id: str = Field(min_length=6, max_length=64, pattern=r"^[a-f0-9]+$")
    good: bool


@app.post("/v1/feedback")
async def feedback(fb: Feedback, request: Request, who: Caller = Depends(caller_required)):
    """One vote per request, only on the caller's own requests. Votes wait for admin review
    before they change the router (unless online learning is on for a trusted deployment)."""
    if not feedback_enabled():
        raise HTTPException(403, "Feedback is paused on this deployment.")
    limit(request, "feedback", _int_env("NEUROROUTE_FEEDBACK_RATE_LIMIT", 20))
    state = await router_of(request).feedback(fb.request_id, fb.good,
                                              owner=None if who.kind == "admin" else who.owner)
    if state in ("not_found", "not_owner"):      # same answer for both: ids can't be probed
        raise HTTPException(404, "Unknown request id.")
    if state == "already_voted":
        raise HTTPException(409, "This answer already has feedback.")
    return {"ok": True, "review": "applied" if router_of(request).online_learning else "pending"}


@app.get("/v1/my/requests")
async def my_requests(request: Request, n: int = Query(20, alias="limit", ge=1, le=200),
                      who: Caller = Depends(caller_required)):
    r = router_of(request)
    return r.store.recent(n, owner=who.owner) if r.store else []


@app.delete("/v1/my/requests/{request_id}")
async def delete_my_request(request_id: str, request: Request, who: Caller = Depends(caller_required)):
    r = router_of(request)
    if not (r.store and re.fullmatch(r"[a-f0-9]{6,64}", request_id)
            and await asyncio.to_thread(r.store.delete, request_id, who.owner)):
        raise HTTPException(404, "Unknown request id.")
    return {"ok": True}


# ------------------------------------------------------------------------------ admin
@app.get("/v1/recent", dependencies=[Depends(admin_required)])
async def recent(request: Request, n: int = Query(20, alias="limit", ge=1, le=200)):
    """The full request log holds other people's questions, so it is admin-only."""
    r = router_of(request)
    return r.store.recent(n) if r.store else []


@app.get("/v1/admin/reviews", dependencies=[Depends(admin_required)])
async def reviews(request: Request, n: int = Query(50, alias="limit", ge=1, le=500)):
    r = router_of(request)
    return r.store.pending_reviews(n) if r.store else []


class ReviewDecision(BaseModel):
    approve: bool


@app.post("/v1/admin/reviews/{request_id}", dependencies=[Depends(admin_required)])
async def review(request_id: str, decision: ReviewDecision, request: Request):
    if not router_of(request).apply_review(request_id, decision.approve):
        raise HTTPException(404, "No feedback for that request id.")
    log.info("audit: admin %s feedback on %s from %s", "approved" if decision.approve else "rejected",
             request_id[:16], client_ip(request))
    return {"ok": True}


@app.get("/v1/admin/config", dependencies=[Depends(admin_required)])
async def admin_config(request: Request):
    r = router_of(request)
    s = r.s
    return {"mode": s.mode,
            "tiers": [{"tier": t.tier, "name": t.name, "id": t.id, "provider": t.provider,
                       "price_in": t.price_in, "price_out": t.price_out} for t in s.tiers],
            "roles": {k: {"id": v.id, "provider": v.provider} for k, v in s.roles.items()},
            "router": s.router, "online_learning": r.online_learning,
            "kb_chunks": len(r.kb.chunks), "memory": len(r.estimator.memory),
            "embedder": getattr(r.embedder, "name", "?"), "calibration": r.cal.meta}


@app.get("/v1/admin/spend", dependencies=[Depends(admin_required)])
async def admin_spend():
    return spend.snapshot()
