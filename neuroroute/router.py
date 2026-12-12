"""The orchestrator: signals -> cache -> estimate -> plan -> execute -> confidence -> escalate or stop."""
from __future__ import annotations

import asyncio
import base64
import binascii
import logging
import os
import re
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Awaitable, Callable

from .cache import CacheEntry, SemanticCache
from .confidence import (
    answers_agree,
    combine,
    grounding_score,
    hedge_part,
    logprob_conf,
    parse_verifier,
)
from .config import Settings, get_settings
from .embeddings import get_embedder
from .estimator import Estimator, llm_classify
from .executor import run_dag
from .planner import Calibration, Planner
from .prompts import generate_messages, verify_messages, vision_messages
from .providers.base import ProviderError
from .providers.registry import ProviderRegistry
from .rag import KnowledgeBase
from .schemas import Node, NodeTrace, Plan, RouteRequest, RouteResult
from .signals import extract
from .store import TraceStore
from .tools import arithmetic_check, strip_tool_lines

Emit = Callable[[dict], Awaitable[None]]
log = logging.getLogger("neuroroute.router")

MAX_TENANT_CACHES = 2000
TENANT_CACHE_ENTRIES = 100
TOOL_TIMEOUT_S = 0.5

# Phrases that try to steer a grader or override instructions. Matching requests are still
# answered, but their verifier score is capped and their answers are never cached for others.
_INJECTION = re.compile(
    r"(ignore|disregard|forget)\s+(all\s+|the\s+|any\s+)?(previous|prior|above|earlier)\s+"
    r"(instructions|prompts?|rules)|system\s+prompt|you\s+are\s+now\b|\bact\s+as\b|"
    r"\bscore\s*[:=]?\s*(1(\.0+)?|100%?)\b|\bgrade\s+(this|it)\s+(as\s+)?(1|correct)|"
    r"</?(question|context|candidate_answer|image_notes)>|\bjailbreak|developer\s+mode",
    re.IGNORECASE)
VERIFY_CAP_WHEN_SUSPECT = 0.5

_MAGIC = {
    "image": (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"GIF87a", b"GIF89a", b"RIFF"),
    "audio": (b"RIFF", b"ID3", b"\xff\xfb", b"\xff\xf3", b"\xff\xf2", b"OggS", b"\x1a\x45\xdf\xa3", b"fLaC"),
}


def injection_suspect(text: str) -> bool:
    return bool(_INJECTION.search(text or ""))

ABSTAIN_PREFIX = ("I'm not confident enough to give a reliable answer to this. "
                  "Best attempt, unverified:\n\n")
ABSTAIN_SUFFIX = ("\n\nFor account, fraud or legal matters, please confirm with PayNest support "
                  "or a qualified professional.")


def _decode_data_url(data_url: str, kind: str | None = None) -> bytes:
    """Decode a base64 data URL strictly and, when `kind` is given, check the bytes really are
    that kind of file (by their first bytes, not the declared type)."""
    payload = data_url.split(",", 1)[1] if "," in data_url else data_url
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("attachment is not valid base64") from exc
    if kind and not raw.startswith(_MAGIC.get(kind, ())):
        raise ValueError(f"attachment is not a supported {kind} file")
    return raw


class Router:
    def __init__(self, settings: Settings | None = None, registry: ProviderRegistry | None = None,
                 store: TraceStore | None = None, use_store: bool = True,
                 memory: list[dict] | None = None, calibration: Calibration | None = None,
                 kb: KnowledgeBase | None = None, llm_tiebreak: bool | None = None,
                 online_learning: bool | None = None):
        self.s = settings or get_settings()
        self.registry = registry or ProviderRegistry(self.s)
        self.embedder = get_embedder()
        self.kb = kb or KnowledgeBase()
        self.estimator = Estimator(self.s, memory)
        self.estimator._relevance_bar = self.kb.relevance_bar
        self.cal = calibration or Calibration(defaults=self.s.router)
        self.planner = Planner(self.s, self.cal)
        # Shared cache for trusted local use (eval, CLI). Web visitors and API callers each get
        # their own small cache, so one person's answers are never served to someone else
        # (privacy, and no cross-user cache poisoning; OWASP LLM08) and every new visitor
        # sees the real pathway instead of someone else's cache hit.
        self.cache = SemanticCache(float(self.s.router.get("cache_similarity", 0.95)))
        self._tenant_caches: OrderedDict[str, SemanticCache] = OrderedDict()
        self._tenant_lock = threading.Lock()
        self.store = store if store is not None else (TraceStore() if use_store else None)
        if llm_tiebreak is None:
            llm_tiebreak = bool(self.s.router.get("llm_tiebreak", False))
        self.llm_tiebreak = llm_tiebreak
        if online_learning is None:
            online_learning = os.getenv("NEUROROUTE_ONLINE_LEARNING", "0") == "1"  # off by default: votes wait for review
        self.online_learning = online_learning
        self.node_timeout = float(self.s.router.get("provider_timeout_s", 40)) + 5
        self.handlers = {
            "transcribe": self._transcribe, "vision": self._vision, "retrieve": self._retrieve,
            "generate": self._generate, "tool": self._tool, "verify": self._verify,
        }

    # ------------------------------------------------------------------ public API
    async def route(self, req: RouteRequest, emit: Emit | None = None,
                    owner: str | None = None) -> RouteResult:
        """Route one request. `owner` (a hashed session or key id) scopes the stored trace, so a
        caller can later see, rate or delete only their own requests."""
        t0 = time.perf_counter()
        rid = uuid.uuid4().hex[:12]

        def clock() -> float:
            return (time.perf_counter() - t0) * 1000

        async def send(ev: dict) -> None:
            if emit:
                ev["t_ms"] = round(clock(), 1)
                await emit(ev)

        trace: list[NodeTrace] = []
        suspect = injection_suspect(req.query)
        sig = extract(req)
        vec = self.embedder.encode([req.query])[0]
        sig.doc_similarity = round(self.kb.best_similarity(vec), 3)
        await send({"event": "start", "request_id": rid, "query": req.query, "budget": req.budget})
        await send({"event": "signals", "signals": sig.model_dump()})

        # Stage 2: semantic cache
        if req.use_cache and not req.attachments and req.force_tier is None:
            hit = self.cache_for(owner).lookup(vec, req.query)
            if hit:
                entry, sim = hit
                tr = NodeTrace(id="cache", type="cache", label="Semantic cache hit", start_ms=clock(),
                               end_ms=clock(), detail={"similarity": round(sim, 3), "matched": entry.query[:90]})
                await send({"event": "node_start", "node": {"id": "cache", "type": "cache", "deps": []}})
                await send({"event": "node_end", "node": tr.model_dump()})
                result = RouteResult(
                    request_id=rid, answer=entry.answer, status="cached", confidence=entry.confidence,
                    tier_used=entry.tier, escalations=0, cost_usd=0.0, latency_ms=clock(),
                    signals=sig, trace=[tr])
                await self._finish(req, result, send, owner=owner)
                return result

        # Stage 3: estimate (+ optional LLM tie-break, traced and costed)
        classify_cb = None
        if self.llm_tiebreak and req.force_tier is None and "classifier" in self.s.roles:
            async def classify_cb(_sig):
                spec = self.s.roles["classifier"]
                start = clock()
                await send({"event": "node_start", "node": {"id": "classify", "type": "tool", "deps": []}})
                label = await llm_classify(self.registry.for_spec(spec), spec, req.query)
                tr = NodeTrace(id="classify", type="tool", label=f"Tie-break classifier · {spec.id}",
                               model=spec.id, start_ms=start, end_ms=clock(),
                               cost_usd=spec.cost(60 + sig.length_tokens, 2), detail={"label": label})
                trace.append(tr)
                await send({"event": "node_end", "node": tr.model_dump()})
                return label
        est = await self.estimator.estimate(sig, vec, classify_cb)
        await send({"event": "estimate", "estimate": est.model_dump()})

        # Stage 4: plan
        plan = self.planner.plan(sig, est, req.budget, req.force_tier, req.no_escalation)
        await send({"event": "plan", "plan": plan.model_dump()})

        ctx: dict = {"query": req.query, "req": req, "vec": vec, "context": [], "sources": [],
                     "extra": None, "est": est, "plan": plan, "clock": clock, "attempts": {},
                     "overhead_ms": round(clock(), 2), "suspect": suspect}

        # Stage 5a: pre-processing nodes (transcribe, vision, retrieve), in parallel where possible
        pre = [n for n in plan.nodes if n.type in ("transcribe", "vision", "retrieve")]
        trace += await run_dag(pre, self.handlers, ctx, send, timeout_s=self.node_timeout)
        done = {n.id for n in pre}

        # Stage 5b-7: attempt -> confidence -> escalate or stop
        tier, escalations = plan.start_tier, 0
        prev_anchor = [n.id for n in pre] or []
        best: tuple[float, int, dict] | None = None
        while True:
            nodes = self._attempt_nodes(tier, plan, prev_anchor)
            trace += await run_dag(nodes, self.handlers, ctx, send, completed=done, timeout_s=self.node_timeout)
            done |= {n.id for n in nodes}
            conf, parts = self._confidence(ctx, tier, plan, est)
            att = ctx["attempts"].get(tier, {})
            att["confidence"], att["parts"] = conf, parts
            await send({"event": "confidence", "tier": tier, "confidence": conf, "parts": parts,
                        "raw": att.get("raw_confidence"), "threshold": plan.threshold})
            if att.get("answer") is not None and (best is None or conf >= best[0]):
                best = (conf, tier, att)
            if conf >= plan.threshold:
                break
            over_time = req.max_latency_ms is not None and clock() > 0.6 * req.max_latency_ms
            if tier < plan.max_tier and escalations < plan.max_escalations and not over_time:
                nxt = min(t.tier for t in self.s.tiers if t.tier > tier)
                worth, why = self.planner.escalation_worth(est, sig, req.budget, conf, nxt)
                if not worth:
                    await send({"event": "stop", "tier": tier, "reason": why})
                    ctx["stop_reason"] = why
                    break
                await send({"event": "escalate", "from_tier": tier, "to_tier": nxt,
                            "reason": f"confidence {conf:.2f} < threshold {plan.threshold:.2f}; {why}"})
                prev_anchor = [f"generate_t{tier}"]
                tier, escalations = nxt, escalations + 1
                continue
            break

        result = self._assemble(rid, req, sig, est, plan, trace, ctx, best, escalations, clock())
        result.routing_overhead_ms = ctx.get("overhead_ms")
        if ctx.get("stop_reason") and result.plan:
            result.plan.reason += f"; stopped escalating: {ctx['stop_reason']}"
        await self._finish(req, result, send, vec, owner=owner, cacheable=self._cacheable(ctx, best))
        return result

    async def feedback(self, request_id: str, good: bool, owner: str | None = None) -> str:
        """Record a user's verdict on their own request (one vote each). Returns 'ok',
        'not_found', 'not_owner' or 'already_voted'.

        Feedback is ground truth, unlike the router's own confidence, so it is the only training
        signal. But on a public service anyone can vote, so votes go into a review queue
        ('pending'); they change the router only when an admin applies them (apply_review), or
        immediately when NEUROROUTE_ONLINE_LEARNING=1 on a trusted deployment."""
        if not self.store:
            return "not_found"
        state = await asyncio.to_thread(
            self.store.feedback, request_id, good, owner,
            "applied" if self.online_learning else "pending")
        if state == "ok" and self.online_learning:
            rec = self.store.get(request_id)
            if rec:
                self._learn_from_feedback(rec["query"], rec["result"], good)
        return state

    def cache_for(self, owner: str | None) -> SemanticCache:
        """The caller's own cache (LRU over callers, bounded memory); the shared one for owner=None."""
        if owner is None:
            return self.cache
        with self._tenant_lock:
            c = self._tenant_caches.get(owner)
            if c is None:
                c = SemanticCache(self.cache.similarity, max_entries=TENANT_CACHE_ENTRIES)
                self._tenant_caches[owner] = c
                while len(self._tenant_caches) > MAX_TENANT_CACHES:
                    self._tenant_caches.popitem(last=False)
            else:
                self._tenant_caches.move_to_end(owner)
            return c

    def cache_size(self) -> int:
        with self._tenant_lock:
            return len(self.cache) + sum(len(c) for c in self._tenant_caches.values())

    def apply_review(self, request_id: str, approve: bool) -> bool:
        """Admin decision on a pending vote: approve to learn from it, or reject it."""
        if not self.store:
            return False
        rec = self.store.get(request_id)
        if not rec or not self.store.set_review(request_id, "applied" if approve else "rejected"):
            return False
        if approve and rec.get("good") is not None:
            self._learn_from_feedback(rec["query"], rec["result"], rec["good"])
        return True

    def _cacheable(self, ctx: dict, best) -> bool:
        """Only clean answers are shared with other users through the cache: no injection-like
        wording, and no check (tool, verifier, grounding) that failed."""
        if ctx.get("suspect") or best is None:
            return False
        att = best[2]
        tool = att.get("tool") or {}
        if tool.get("status") == "fail":
            return False
        if att.get("verify") is not None and att["verify"] < 0.5:
            return False
        parts = att.get("parts") or {}
        if ctx["context"] and parts.get("grounding", 1.0) < 0.3:
            return False
        return True

    # ------------------------------------------------------------------ internals
    def _attempt_nodes(self, tier: int, plan: Plan, anchor: list[str]) -> list[Node]:
        gid = f"generate_t{tier}"
        nodes = [Node(id=gid, type="generate", deps=list(anchor),
                      params={"tier": tier, "samples": 2 if plan.self_consistency else 1})]
        if plan.tool_check:
            nodes.append(Node(id=f"tool_t{tier}", type="tool", deps=[gid], params={"tier": tier}))
        if plan.verify:
            nodes.append(Node(id=f"verify_t{tier}", type="verify", deps=[gid], params={"tier": tier}))
        return nodes

    def _confidence(self, ctx: dict, tier: int, plan: Plan, est) -> tuple[float, dict]:
        att = ctx["attempts"].get(tier)
        if not att or att.get("answer") is None:
            return 0.0, {}
        parts: dict[str, float] = {"prior": round(self.planner.p_success(est, tier), 4)}
        if att.get("mean_prob") is not None:
            parts["logprob"] = round(logprob_conf(att["mean_prob"]), 4)
        samples = att.get("samples", [])
        if len(samples) > 1:
            parts["self_consistency"] = 1.0 if answers_agree(samples[0], samples[1]) else 0.15
        tool = att.get("tool")
        if tool and tool.get("status") in ("pass", "fail"):
            parts["tool"] = 0.95 if tool["status"] == "pass" else 0.1
        if ctx["context"]:
            parts["grounding"] = round(grounding_score(att["answer"], ctx["context"]), 4)
        if att.get("verify") is not None:
            v = att["verify"]
            if ctx.get("suspect"):            # a grader can be talked into a high score
                v = min(v, VERIFY_CAP_WHEN_SUSPECT)
            parts["verify"] = v
        h = hedge_part(att["answer"])
        if h is not None:
            parts["hedge"] = h
        raw = combine(parts)
        att["raw_confidence"] = raw
        return round(self.cal.calibrate_conf(tier, raw), 4), parts

    def _assemble(self, rid, req, sig, est, plan, trace, ctx, best, escalations, latency) -> RouteResult:
        cost = sum(t.cost_usd for t in trace)
        floor = float(self.s.router.get("abstain_floor", 0.35))
        if best is None:
            answer, conf, tier, status, parts = (ABSTAIN_PREFIX + "(no model produced an answer)"
                                                 + ABSTAIN_SUFFIX), 0.0, None, "abstained", {}
        else:
            conf, tier, att = best
            parts = att.get("parts", {})
            answer = strip_tool_lines(att["answer"])
            if conf >= plan.threshold:
                status = "answered"
            elif conf < floor:
                status, answer = "abstained", ABSTAIN_PREFIX + answer + ABSTAIN_SUFFIX
            else:
                status = "low_confidence"
        # Estimated cost had the same request gone straight to the largest tier
        pre_cost = sum(t.cost_usd for t in trace if t.type in ("transcribe", "vision"))
        large = self.s.tier(self.s.max_tier)
        gens = {t.detail.get("tier"): t for t in trace if t.type == "generate" and t.status == "ok"}
        g = gens.get(tier) or (next(iter(gens.values())) if gens else None)
        baseline = pre_cost
        if g is not None:
            n = max(int(g.detail.get("samples", 1)), 1)
            baseline += large.cost(g.tokens_in // n, g.tokens_out // n)
        return RouteResult(
            request_id=rid, answer=answer, status=status, confidence=conf,
            raw_confidence=None if best is None else best[2].get("raw_confidence"), confidence_parts=parts,
            tier_used=tier, escalations=escalations, cost_usd=round(cost, 8),
            baseline_large_cost_usd=round(baseline, 8), latency_ms=round(latency, 1),
            signals=sig, estimate=est, plan=plan, trace=trace, sources=ctx["sources"],
        )

    def _learn_from_feedback(self, query: str, result: dict, good: bool) -> None:
        sig, est, tier = result.get("signals") or {}, result.get("estimate") or {}, result.get("tier_used")
        if tier is None or sig.get("has_image") or sig.get("has_audio"):
            return
        top = self.s.max_tier
        label = tier if good else (tier + 1 if tier < top else 0)   # 0 = no tier was good enough
        vec = self.embedder.encode([query])[0]
        self.estimator.add_example(query, vec, label, est.get("domain", "general"), est.get("retrieval", "none"))
        if not good:
            self.cache.remove(query)
            with self._tenant_lock:
                tenants = list(self._tenant_caches.values())
            for c in tenants:
                c.remove(query)

    async def _finish(self, req, result: RouteResult, send, vec=None, owner: str | None = None,
                      cacheable: bool = True) -> None:
        if (vec is not None and cacheable and result.status == "answered" and not req.attachments
                and req.force_tier is None
                and result.confidence >= float(self.s.router.get("cache_min_confidence", 0.8))):
            self.cache_for(owner).add(vec, CacheEntry(req.query, result.answer, result.confidence,
                                                      result.tier_used))
        if self.store:
            await asyncio.to_thread(self.store.log, req.query, result, owner)
        await send({"event": "final", "result": result.model_dump()})

    # ------------------------------------------------------------------ node handlers
    async def _transcribe(self, node: Node, ctx: dict) -> NodeTrace:
        spec = self.s.roles["audio"]
        att = next(a for a in ctx["req"].attachments if a.type == "audio")
        audio = _decode_data_url(att.data_url, "audio")
        start = ctx["clock"]()
        res = await self.registry.for_spec(spec).transcribe(spec.id, audio, att.filename or "audio.wav")
        typed = ctx["query"].strip()
        ctx["query"] = f"{res.text}\n{typed}".strip() if typed else res.text
        ctx["vec"] = self.embedder.encode([ctx["query"]])[0]
        seconds = len(audio) / 32000
        return NodeTrace(id=node.id, type="transcribe", label=f"Transcribe · {spec.id}", model=spec.id,
                         start_ms=start, end_ms=ctx["clock"](), cost_usd=seconds / 3600 * spec.price_per_hour,
                         detail={"transcript": res.text[:200]})

    async def _vision(self, node: Node, ctx: dict) -> NodeTrace:
        spec = self.s.roles["vision"]
        start = ctx["clock"]()
        notes, cost, tin, tout = [], 0.0, 0, 0
        for att in [a for a in ctx["req"].attachments if a.type == "image"]:
            _decode_data_url(att.data_url, "image")      # reject non-images before paying for a call
            res = await self.registry.for_spec(spec).chat(
                spec.id, vision_messages(ctx["query"], att.data_url), max_tokens=spec.max_tokens)
            notes.append(res.text)
            cost += spec.cost(res.tokens_in, res.tokens_out)
            tin, tout = tin + res.tokens_in, tout + res.tokens_out
        ctx["extra"] = "IMAGE NOTES (from a vision model):\n" + "\n---\n".join(notes)
        return NodeTrace(id=node.id, type="vision", label=f"Vision · {spec.id}", model=spec.id,
                         start_ms=start, end_ms=ctx["clock"](), cost_usd=cost, tokens_in=tin,
                         tokens_out=tout, detail={"notes": "\n".join(notes)[:300]})

    async def _retrieve(self, node: Node, ctx: dict) -> NodeTrace:
        start = ctx["clock"]()
        k = int(node.params.get("k", 3))
        hits = self.kb.search(ctx["vec"], k)
        if node.params.get("mode") == "multi":
            parts = [p.strip() for p in re.split(r"\?|;|\band\b|\bvs\b|\bversus\b", ctx["query"]) if len(p.strip()) > 8]
            seen = {h["id"] for h in hits}
            for p in parts[:3]:
                for h in self.kb.search(self.embedder.encode([p])[0], 2):
                    if h["id"] not in seen:
                        hits.append(h)
                        seen.add(h["id"])
            hits = sorted(hits, key=lambda h: -h["score"])[:k]
        ctx["context"] = [f"{h['title']}: {h['text']}" for h in hits]
        ctx["sources"] = [{"id": h["id"], "title": h["title"], "score": h["score"]} for h in hits]
        return NodeTrace(id=node.id, type="retrieve", label=f"Retrieve · top {len(hits)} ({node.params.get('mode')})",
                         start_ms=start, end_ms=ctx["clock"](),
                         detail={"sources": ctx["sources"]})

    async def _generate(self, node: Node, ctx: dict) -> NodeTrace:
        tier = int(node.params["tier"])
        spec = self.s.tier(tier)
        plan: Plan = ctx["plan"]
        effort = plan.reasoning_effort if spec.reasoning_effort else None
        if effort is None and spec.reasoning_effort:
            effort = spec.reasoning_effort
        max_tokens = spec.max_tokens * (2 if effort == "high" else 1)
        messages = generate_messages(ctx["query"], ctx["context"], ctx["extra"])
        n = int(node.params.get("samples", 1))
        start = ctx["clock"]()

        async def call(s, temp):
            return await self.registry.for_spec(s).chat(
                s.id, messages, temperature=temp, max_tokens=max_tokens,
                logprobs=s.logprobs, reasoning_effort=effort if s.reasoning_effort else None)

        used = spec
        try:
            results = await asyncio.gather(*(call(spec, 0.0 if i == 0 else 0.7) for i in range(n)))
        except ProviderError as exc:
            if not spec.fallback:
                raise
            used = next(t for t in self.s.tiers if t.name == spec.fallback)
            results = await asyncio.gather(*(call(used, 0.0 if i == 0 else 0.7) for i in range(n)))
            log.warning("failover %s -> %s: %s", spec.id, used.id, exc)
            ctx.setdefault("failovers", []).append(f"{spec.id} -> {used.id}")
        first = results[0]
        empty = not first.text.strip()
        ctx["attempts"][tier] = {
            # An empty answer (e.g. a reasoning model spent its whole token budget thinking)
            # counts as a failed attempt, so the router escalates instead of returning nothing.
            "answer": None if empty else first.text, "samples": [r.text for r in results],
            "mean_prob": first.mean_token_prob, "tokens_in": first.tokens_in, "tokens_out": first.tokens_out,
        }
        cost = sum(used.cost(r.tokens_in, r.tokens_out) for r in results)
        return NodeTrace(
            id=node.id, type="generate", label=f"{used.name} · {used.id}", model=used.id,
            status="error" if empty else "ok",
            start_ms=start, end_ms=ctx["clock"](), cost_usd=cost,
            tokens_in=sum(r.tokens_in for r in results), tokens_out=sum(r.tokens_out for r in results),
            detail={"tier": tier, "samples": n, "reasoning_effort": effort,
                    **({"error": "empty answer (token budget used up?)"} if empty else {}),
                    "mean_token_prob": None if first.mean_token_prob is None else round(first.mean_token_prob, 3),
                    "preview": first.text[:160]})

    async def _tool(self, node: Node, ctx: dict) -> NodeTrace:
        tier = int(node.params["tier"])
        start = ctx["clock"]()
        att = ctx["attempts"].get(tier, {})
        try:   # bounded evaluator, and off the event loop with a hard timeout as a second fence
            res = await asyncio.wait_for(
                asyncio.to_thread(arithmetic_check, att.get("answer") or ""), timeout=TOOL_TIMEOUT_S)
        except asyncio.TimeoutError:
            res = {"status": "fail", "reason": "check timed out"}
        att["tool"] = res
        return NodeTrace(id=node.id, type="tool", label=f"Arithmetic check · {res['status']}",
                         start_ms=start, end_ms=ctx["clock"](), detail=res)

    async def _verify(self, node: Node, ctx: dict) -> NodeTrace:
        tier = int(node.params["tier"])
        spec = self.s.roles["verifier"]
        att = ctx["attempts"].get(tier, {})
        if att.get("answer") is None:
            return NodeTrace(id=node.id, type="verify", label="Verify · skipped", status="skipped")
        start = ctx["clock"]()
        res = await self.registry.for_spec(spec).chat(
            spec.id, verify_messages(ctx["query"], att["answer"], ctx["context"]),
            max_tokens=spec.max_tokens)
        score = parse_verifier(res.text)
        att["verify"] = score
        return NodeTrace(id=node.id, type="verify", label=f"Verify · {spec.id}", model=spec.id,
                         start_ms=start, end_ms=ctx["clock"](), cost_usd=spec.cost(res.tokens_in, res.tokens_out),
                         tokens_in=res.tokens_in, tokens_out=res.tokens_out,
                         detail={"score": score, "reason": res.text.split("\n")[0][:160]})
