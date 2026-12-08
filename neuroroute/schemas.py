"""Typed data that flows through the pipeline."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

NodeType = Literal["cache", "transcribe", "vision", "retrieve", "generate", "tool", "verify"]


MAX_QUERY_CHARS = 8000
MAX_ATTACHMENT_CHARS = 7_000_000   # ~5 MB of base64


class Attachment(BaseModel):
    type: Literal["image", "audio"]
    data_url: str = Field(max_length=MAX_ATTACHMENT_CHARS,
                          description="base64 data URL, e.g. data:image/png;base64,....")
    filename: str | None = Field(None, max_length=200)


class RouteRequest(BaseModel):
    query: str = Field(max_length=MAX_QUERY_CHARS)
    attachments: list[Attachment] = Field(default_factory=list, max_length=4)
    budget: float = Field(0.5, ge=0.0, le=1.0,
                          description="0 = cheapest acceptable, 1 = best quality regardless of cost")
    max_latency_ms: int | None = None
    use_cache: bool = True
    force_tier: int | None = Field(None, description="Pin one tier (used for baselines)")
    no_escalation: bool = False


class Signals(BaseModel):
    length_tokens: int
    has_image: bool
    has_audio: bool
    math_score: float
    code_score: float
    risk_score: float
    risk_terms: list[str]
    multi_hop: bool
    doc_similarity: float = 0.0     # best match against the knowledge base
    question_marks: int = 0


class Estimate(BaseModel):
    difficulty: Literal["easy", "moderate", "hard"]
    difficulty_score: float
    knn_tier: float | None = None
    agreement: float | None = None
    domain: str
    risk: Literal["low", "high"]
    retrieval: Literal["none", "single", "multi"]
    modality: list[str]
    neighbors: list[dict[str, Any]] = []
    knn_success: dict[str, float] | None = None   # tier -> share of similar past queries it got right
    knn_weight: float = 0.0                       # how much evidence that rests on (sum of weights)
    p_success: dict[str, float] = {}              # tier -> P(correct), knn blended with the class prior
    method: str
    reasons: list[str] = []


class Node(BaseModel):
    id: str
    type: NodeType
    params: dict[str, Any] = {}
    deps: list[str] = []


class Plan(BaseModel):
    nodes: list[Node]
    start_tier: int
    max_tier: int
    max_escalations: int
    threshold: float
    verify: bool
    self_consistency: bool
    tool_check: bool
    reasoning_effort: str | None
    expected_utility: dict[str, float] = {}
    reason: str = ""


class NodeTrace(BaseModel):
    id: str
    type: NodeType
    label: str
    model: str | None = None
    status: Literal["ok", "error", "skipped"] = "ok"
    start_ms: float = 0.0
    end_ms: float = 0.0
    cost_usd: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    deps: list[str] = []
    detail: dict[str, Any] = {}


class RouteResult(BaseModel):
    request_id: str
    answer: str
    status: Literal["answered", "abstained", "cached", "low_confidence"]
    confidence: float                       # calibrated P(correct) when calibration exists
    raw_confidence: float | None = None     # the combined score before calibration
    confidence_parts: dict[str, float] = {}
    tier_used: int | None
    escalations: int
    cost_usd: float
    baseline_large_cost_usd: float = 0.0   # estimated cost of sending this to the largest tier
    latency_ms: float
    routing_overhead_ms: float | None = None   # time spent deciding the path, before any model call
    signals: Signals | None = None
    estimate: Estimate | None = None
    plan: Plan | None = None
    trace: list[NodeTrace] = []
    sources: list[dict[str, Any]] = []
