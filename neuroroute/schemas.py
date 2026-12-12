"""Typed data that flows through the pipeline."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

NodeType = Literal["cache", "transcribe", "vision", "retrieve", "generate", "tool", "verify"]


import os
import re

MAX_QUERY_CHARS = 8000
# Attachments are decoded in memory, so the public limit is deliberately small; raise it with
# NEUROROUTE_MAX_ATTACHMENT_MB on a deployment with more RAM.
MAX_ATTACHMENT_MB = float(os.getenv("NEUROROUTE_MAX_ATTACHMENT_MB", "3"))
MAX_ATTACHMENT_CHARS = int(MAX_ATTACHMENT_MB * 1024 * 1024 * 4 / 3) + 64   # base64 overhead
MAX_ATTACHMENTS = 2
_DATA_URL = {
    "image": re.compile(r"^data:image/(png|jpeg|jpg|webp|gif);base64,[A-Za-z0-9+/=\s]+$"),
    "audio": re.compile(r"^data:audio/(wav|x-wav|wave|mpeg|mp3|webm|ogg|flac);base64,[A-Za-z0-9+/=\s]+$"),
}


class Attachment(BaseModel):
    type: Literal["image", "audio"]
    data_url: str = Field(max_length=MAX_ATTACHMENT_CHARS,
                          description="base64 data URL, e.g. data:image/png;base64,.... "
                                      "Remote URLs are not accepted.")
    filename: str | None = Field(None, max_length=200)

    @model_validator(mode="after")
    def _check_data_url(self):
        if not _DATA_URL[self.type].match(self.data_url[:64] + "A" if len(self.data_url) > 64 else self.data_url):
            raise ValueError(f"{self.type} attachments must be a base64 data URL of a supported type")
        return self


class RouteRequest(BaseModel):
    query: str = Field(max_length=MAX_QUERY_CHARS)
    attachments: list[Attachment] = Field(default_factory=list, max_length=MAX_ATTACHMENTS)
    budget: float = Field(0.5, ge=0.0, le=1.0,
                          description="0 = cheapest acceptable, 1 = best quality regardless of cost")
    max_latency_ms: int | None = Field(None, ge=100, le=120_000)
    use_cache: bool = True
    force_tier: int | None = Field(None, ge=1, le=10,
                                   description="Pin one tier (benchmarks; admin-only over HTTP)")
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
