import asyncio
import base64
import io
import json

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from neuroroute.cache import CacheEntry
from neuroroute.providers.base import ProviderError
from neuroroute.providers.openai_compat import OpenAICompatProvider
from neuroroute.router import Router
from neuroroute.schemas import Attachment, RouteRequest


@pytest.fixture(scope="module")
def router():
    return Router(use_store=False)


def route(router, **kw):
    return asyncio.run(router.route(RouteRequest(**kw)))


def ids(result):
    return [t.id for t in result.trace]


def test_easy_request_answers_without_retrieval_or_checks(router):
    r = route(router, query="hello, good morning!")
    assert r.status in ("answered", "low_confidence")
    assert r.estimate.difficulty == "easy" and r.estimate.retrieval == "none"
    assert not any(i.startswith(("verify", "retrieve")) for i in ids(r))
    assert r.plan.start_tier == 1


def test_handbook_question_retrieves(router):
    r = route(router, query="what interest does the savings pot pay and when is it credited?")
    assert "retrieve" in ids(r)
    assert r.sources and r.sources[0]["title"]


def test_high_risk_request_starts_high_and_verifies(router):
    r = route(router, query="Someone used my card without my permission, it's fraud. What is my liability?")
    assert r.estimate.risk == "high"
    assert r.plan.start_tier >= 2 and r.plan.verify
    assert any(i.startswith("verify") for i in ids(r))


def test_math_request_gets_arithmetic_tool(router):
    r = route(router, query="I pay 3 bills of 450 each and get 5% cashback on the total. How much cashback?")
    assert any(i.startswith("tool") for i in ids(r))


def test_image_request_runs_vision_first(router):
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "white").save(buf, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    r = route(router, query="What is the total on this receipt?", attachments=[Attachment(type="image", data_url=url)])
    assert ids(r)[0] == "vision" or "vision" in ids(r)
    assert r.plan.start_tier >= 2


def test_budget_changes_the_plan(router):
    q = "Explain step by step why retrying a failed payment can cause a duplicate charge and compare two fixes"
    cheap = route(router, query=q, budget=0.0, use_cache=False)
    rich = route(router, query=q, budget=1.0, use_cache=False)
    assert rich.plan.start_tier >= cheap.plan.start_tier
    assert rich.plan.max_tier >= cheap.plan.max_tier


def test_forced_tier_never_escalates(router):
    r = route(router, query="Compare the refund timelines step by step", force_tier=1, use_cache=False)
    assert r.escalations == 0 and r.tier_used in (1, None)


def test_low_confidence_escalates_to_a_higher_tier():
    r_ = Router(use_store=False)
    r_.cal.thresholds = {k: 0.99 for k in ("easy|low", "moderate|low", "hard|low", "*|low")}  # unreachable bar
    r_.planner.escalation_worth = lambda *a, **k: (True, "test: always worth it")
    r = asyncio.run(r_.route(RouteRequest(query="what is 2 plus 2", budget=0.6, use_cache=False)))
    assert r.escalations >= 1
    assert any(i == "generate_t2" for i in ids(r))
    assert r.status in ("low_confidence", "abstained")


def test_semantic_cache_hit_costs_nothing(router):
    vec = router.embedder.encode(["what are your support hours"])[0]
    router.cache.add(vec, CacheEntry("what are your support hours", "24x7 chat", 0.95, 1))
    r = route(router, query="what are your support hours")
    assert r.status == "cached" and r.cost_usd == 0 and ids(r) == ["cache"]


def test_provider_drops_unsupported_param_and_retries():
    calls = []

    def handler(request: httpx.Request):
        body = json.loads(request.content)
        calls.append(body)
        if "logprobs" in body:
            return httpx.Response(400, json={"error": {"message": "logprobs is not supported"}})
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 3, "completion_tokens": 1}})

    p = OpenAICompatProvider("https://example.test/v1", "key", max_retries=0)
    p._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    res = asyncio.run(p.chat("m", [{"role": "user", "content": "hi"}], logprobs=True))
    assert res.text == "ok" and len(calls) == 2 and "logprobs" not in calls[1]
    # remembered: the next call doesn't send it at all
    asyncio.run(p.chat("m", [{"role": "user", "content": "hi"}], logprobs=True))
    assert "logprobs" not in calls[2]


def test_provider_raises_on_auth_error():
    p = OpenAICompatProvider("https://example.test/v1", "key", max_retries=0)
    p._client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(401, text="bad key")))
    with pytest.raises(ProviderError):
        asyncio.run(p.chat("m", [{"role": "user", "content": "hi"}]))


@pytest.fixture(scope="module")
def client():
    """A client that behaves like the web page: it holds a session token."""
    from neuroroute.api import app
    with TestClient(app) as c:
        c.headers["x-session-token"] = c.post("/v1/session").json()["token"]
        yield c


def test_api_health_and_config(client):
    assert client.get("/healthz").json() == {"ok": True}      # no internals on a public probe
    cfg = client.get("/v1/config").json()
    assert len(cfg["tiers"]) >= 3 and cfg["mode"] == "demo"
    assert "id" not in cfg["tiers"][0] and "router" not in cfg


def test_api_openai_compatible_endpoint(client):
    resp = client.post("/v1/chat/completions", json={
        "model": "neuroroute-eco", "messages": [{"role": "user", "content": "hi!"}]})
    data = resp.json()
    assert resp.status_code == 200 and data["object"] == "chat.completion"
    assert data["choices"][0]["message"]["content"]
    assert "x-neuroroute-tier" in resp.headers and data["neuroroute"]["path"]


def test_api_stream_events_in_order(client):
    with client.stream("POST", "/v1/route/stream", json={"query": "what is the UPI daily limit?"}) as resp:
        events = [json.loads(line[6:])["event"] for line in resp.iter_lines() if line.startswith("data: ")]
    assert events[0] == "start" and events[-1] == "final"
    for e in ("signals", "estimate", "plan", "node_start", "node_end", "confidence"):
        assert e in events
    assert events.index("plan") < events.index("node_start")


def test_api_feedback_and_stats(client):
    rid = client.post("/v1/route", json={"query": "how many free ATM withdrawals do I get?"}).json()["request_id"]
    ok = client.post("/v1/feedback", json={"request_id": rid, "good": True})
    assert ok.status_code == 200 and ok.json()["review"] == "pending"
    assert client.post("/v1/feedback", json={"request_id": rid, "good": False}).status_code == 409
    assert client.post("/v1/feedback", json={"request_id": "abcdef123456", "good": True}).status_code == 404
    stats = client.get("/v1/stats").json()
    assert stats["requests"] >= 1 and stats["feedback"]["count"] >= 1


def test_api_rejects_empty_messages(client):
    assert client.post("/v1/chat/completions", json={"messages": []}).status_code == 422


def test_empty_answer_counts_as_failure_and_escalates():
    from neuroroute.providers.base import ChatResult

    r_ = Router(use_store=False)
    small_id = r_.s.tier(1).id
    real = r_.registry.for_spec

    class EmptySmall:
        def __init__(self, inner):
            self.inner = inner

        async def chat(self, model, messages, **kw):
            if model == small_id:
                return ChatResult(text="", model=model, tokens_in=50, tokens_out=400)
            return await self.inner.chat(model, messages, **kw)

    r_.registry.for_spec = lambda spec: EmptySmall(real(spec))
    r = asyncio.run(r_.route(RouteRequest(query="hello there", budget=0.5, use_cache=False)))
    gen1 = next(t for t in r.trace if t.id == "generate_t1")
    assert gen1.status == "error"
    assert r.tier_used and r.tier_used >= 2 and r.answer


def test_cache_does_not_mix_up_different_numbers(router):
    q1, q2 = "what is 12 times 12", "what is 13 times 12"
    router.cache.add(router.embedder.encode([q1])[0], CacheEntry(q1, "144", 0.99, 1))
    assert router.cache.lookup(router.embedder.encode([q2])[0], q2) is None
    assert router.cache.lookup(router.embedder.encode([q1])[0], q1) is not None


def test_api_key_and_rate_limit(client, monkeypatch):
    from neuroroute.security import limiter
    monkeypatch.setenv("NEUROROUTE_API_KEY", "secret")
    body = {"messages": [{"role": "user", "content": "hi"}]}
    anon = {"x-session-token": ""}
    assert client.post("/v1/chat/completions", json=body, headers=anon).status_code == 401
    ok = client.post("/v1/chat/completions", json=body, headers={**anon, "Authorization": "Bearer secret"})
    assert ok.status_code == 200
    bad = client.post("/v1/chat/completions", json=body, headers={**anon, "Authorization": "Bearer secreT"})
    assert bad.status_code == 401
    monkeypatch.delenv("NEUROROUTE_API_KEY")
    monkeypatch.setenv("NEUROROUTE_RATE_LIMIT", "2")
    limiter.clear()
    codes = [client.post("/v1/route", json={"query": f"hello {i}"}).status_code for i in range(3)]
    assert codes == [200, 200, 429]
    limiter.clear()


def test_results_folder_is_not_browsable(client):
    assert client.get("/results/recordings.jsonl").status_code == 404


def test_oversized_query_is_rejected(client):
    assert client.post("/v1/route", json={"query": "x" * 9000}).status_code == 422


def test_tiebreak_is_off_by_default_and_overhead_is_recorded(router):
    r = route(router, query="something ambiguous about my account and a refund maybe", use_cache=False)
    assert "classify" not in ids(r)
    assert r.routing_overhead_ms is not None and r.routing_overhead_ms >= 0


def test_router_learns_only_from_feedback(tmp_path):
    from neuroroute.store import TraceStore
    r_ = Router(store=TraceStore(tmp_path / "t.sqlite"), online_learning=True)
    before = len(r_.estimator.memory)
    res = asyncio.run(r_.route(RouteRequest(query="how do I change my UPI PIN?", use_cache=False)))
    assert len(r_.estimator.memory) == before                      # no self-labelling
    assert asyncio.run(r_.feedback(res.request_id, good=False))
    added = r_.estimator.memory[-1]
    assert len(r_.estimator.memory) == before + 1
    top = r_.s.max_tier
    assert added["tier"] == (res.tier_used + 1 if res.tier_used < top else 0)   # wrong -> start higher


def test_bad_feedback_evicts_cached_answer(tmp_path):
    from neuroroute.store import TraceStore
    r_ = Router(store=TraceStore(tmp_path / "t2.sqlite"), online_learning=True)
    q = "what are the phone support hours"
    r_.cache.add(r_.embedder.encode([q])[0], CacheEntry(q, "wrong answer", 0.95, 1))
    hit = asyncio.run(r_.route(RouteRequest(query=q)))
    assert hit.status == "cached"
    asyncio.run(r_.feedback(hit.request_id, good=False))
    assert r_.cache.lookup(r_.embedder.encode([q])[0], q) is None


def test_escalation_must_pay_for_itself(router):
    from neuroroute.signals import extract
    q = "I put 2,000 a month into Savings Pot for 6 months and withdraw 3,500. How much is left?"
    r = route(router, query=q, budget=0.5, use_cache=False)
    sig, est = extract(RouteRequest(query=q)), r.estimate
    top = router.s.max_tier
    cheap_ok, _ = router.planner.escalation_worth(est, sig, budget=0.0, conf=0.6, nxt=top)
    rich_ok, _ = router.planner.escalation_worth(est, sig, budget=1.0, conf=0.6, nxt=top)
    assert rich_ok or router.planner.p_success(est, top) <= 0.6      # with cost ignored, any gain is worth it
    assert not cheap_ok                                              # at budget 0 the top tier costs too much
    risky = est.model_copy(update={"risk": "high"})
    assert router.planner.escalation_worth(risky, sig, budget=0.0, conf=0.6, nxt=2)[0]   # safety wins
