"""Security tests, named after the finding IDs in docs/SECURITY.md. Each fails on the pre-hardening code."""
import json

import pytest
from fastapi.testclient import TestClient

from neuroroute import security



@pytest.fixture(scope="module")
def app_client():
    from neuroroute.api import app
    with TestClient(app) as c:
        yield c


def new_session(c) -> dict:
    return {"x-session-token": c.post("/v1/session").json()["token"]}


def route_id(c, headers, q="how many free ATM withdrawals do I get?") -> str:
    r = c.post("/v1/route", json={"query": q, "use_cache": False}, headers=headers)
    assert r.status_code == 200, r.text
    return r.json()["request_id"]


def test_s1_request_log_is_admin_only(app_client, monkeypatch):
    alice = new_session(app_client)
    route_id(app_client, alice, "my secret question about my account")
    assert app_client.get("/v1/recent").status_code == 401                    # no admin key set
    monkeypatch.setenv("NEUROROUTE_ADMIN_KEY", "adm1n-key")
    assert app_client.get("/v1/recent", headers={"x-admin-key": "wrong"}).status_code == 401
    assert app_client.get("/v1/recent", headers={"x-admin-key": "adm1n-key"}).status_code == 200


def test_s1_callers_see_only_their_own_requests(app_client):
    alice, bob = new_session(app_client), new_session(app_client)
    rid = route_id(app_client, alice, "alice private question")
    mine = app_client.get("/v1/my/requests", headers=alice).json()
    assert any(r["id"] == rid for r in mine)
    theirs = app_client.get("/v1/my/requests", headers=bob).json()
    assert all(r["id"] != rid for r in theirs)
    assert app_client.get("/v1/my/requests").status_code == 401


def test_s1_stats_are_aggregate_only(app_client):
    s = app_client.get("/v1/stats").json()
    assert "query" not in json.dumps(s) and "id" not in s


def test_s2_feedback_only_on_own_request_once(app_client):
    alice, bob = new_session(app_client), new_session(app_client)
    rid = route_id(app_client, alice)
    assert app_client.post("/v1/feedback", json={"request_id": rid, "good": False}, headers=bob).status_code == 404
    assert app_client.post("/v1/feedback", json={"request_id": rid, "good": False}).status_code == 401
    assert app_client.post("/v1/feedback", json={"request_id": rid, "good": True}, headers=alice).status_code == 200
    assert app_client.post("/v1/feedback", json={"request_id": rid, "good": False}, headers=alice).status_code == 409


def test_s2_feedback_switch(app_client, monkeypatch):
    alice = new_session(app_client)
    rid = route_id(app_client, alice)
    monkeypatch.setenv("NEUROROUTE_FEEDBACK", "0")
    assert app_client.post("/v1/feedback", json={"request_id": rid, "good": True}, headers=alice).status_code == 403
    assert app_client.get("/v1/config").json()["feedback_enabled"] is False


@pytest.mark.parametrize("path,body", [
    ("/v1/route", {"query": "hi"}),
    ("/v1/route/stream", {"query": "hi"}),
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
])
def test_s3_inference_needs_credentials(app_client, path, body):
    assert app_client.post(path, json=body).status_code == 401


def test_s5_spend_caps(app_client, monkeypatch):
    security.spend.reset()
    monkeypatch.setenv("NEUROROUTE_SESSION_BUDGET_USD", "0.000001")
    alice = new_session(app_client)
    first = app_client.post("/v1/route", json={"query": "hello", "use_cache": False}, headers=alice)
    assert first.status_code == 200
    if first.json()["cost_usd"] > 0:     # mock models have list prices, so this spends something
        again = app_client.post("/v1/route", json={"query": "hello again", "use_cache": False}, headers=alice)
        assert again.status_code == 429
    monkeypatch.setenv("NEUROROUTE_SESSION_BUDGET_USD", "0")
    monkeypatch.setenv("NEUROROUTE_DAILY_BUDGET_USD", "0.000001")
    security.spend.charge("someone", 1.0)
    blocked = app_client.post("/v1/route", json={"query": "hi"}, headers=new_session(app_client))
    assert blocked.status_code == 503
    security.spend.reset()


def test_s8_force_tier_is_admin_only(app_client, monkeypatch):
    alice = new_session(app_client)
    body = {"query": "hi", "force_tier": 3}
    assert app_client.post("/v1/route", json=body, headers=alice).status_code == 403
    monkeypatch.setenv("NEUROROUTE_ADMIN_KEY", "adm1n-key")
    assert app_client.post("/v1/route", json=body, headers={"x-admin-key": "adm1n-key"}).status_code == 200


@pytest.mark.parametrize("body", [
    {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]},
    {"messages": [{"role": "user", "content": "hi"}], "neuroroute": {"budget": 5}},
    {"messages": [{"role": "hacker", "content": "hi"}]},
    {"messages": "hi"},
])
def test_s10_malformed_chat_is_422_not_500(app_client, body):
    r = app_client.post("/v1/chat/completions", json=body, headers=new_session(app_client))
    assert r.status_code == 422 and "hi" not in r.text.replace("chat", "")


def test_s10_remote_image_urls_are_rejected(app_client):
    body = {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "what is this"},
        {"type": "image_url", "image_url": {"url": "http://169.254.169.254/latest/meta-data"}}]}]}
    assert app_client.post("/v1/chat/completions", json=body, headers=new_session(app_client)).status_code == 400


def test_s11_large_bodies_rejected_early(app_client):
    big = "x" * (9 * 1024 * 1024)
    r = app_client.post("/v1/route", content=big, headers={"content-type": "application/json"})
    assert r.status_code == 413


def test_s12_delete_endpoint(app_client):
    alice, bob = new_session(app_client), new_session(app_client)
    rid = route_id(app_client, alice)
    assert app_client.delete(f"/v1/my/requests/{rid}", headers=bob).status_code == 404
    assert app_client.delete(f"/v1/my/requests/{rid}", headers=alice).status_code == 200


def test_s13_internal_config_is_admin_only(app_client, monkeypatch):
    assert app_client.get("/v1/admin/config").status_code == 401
    monkeypatch.setenv("NEUROROUTE_ADMIN_KEY", "adm1n-key")
    full = app_client.get("/v1/admin/config", headers={"x-admin-key": "adm1n-key"}).json()
    assert "router" in full and full["tiers"][0]["id"]


def test_s18_security_headers(app_client):
    page = app_client.get("/")
    csp = page.headers["content-security-policy"]
    assert "frame-ancestors 'none'" in csp and "'unsafe-inline'" not in csp.split("script-src")[1].split(";")[0]
    assert page.headers["x-content-type-options"] == "nosniff"
    assert app_client.get("/healthz").headers["x-frame-options"] == "DENY"


def test_unhandled_errors_hide_details(monkeypatch):
    from neuroroute import api

    def broken(*a, **k):
        raise RuntimeError("database password is hunter2")

    with TestClient(api.app, raise_server_exceptions=False) as c:
        monkeypatch.setattr(api.spend, "check", broken)
        r = c.post("/v1/route", json={"query": "hi"}, headers=new_session(c))
        assert r.status_code == 500 and "hunter2" not in r.text and r.json()["ref"]
