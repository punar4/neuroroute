"""Async client for any OpenAI-compatible endpoint (Groq, Gemini, Anthropic compat, vLLM...)."""
from __future__ import annotations

import asyncio
import random
import time
from typing import Any

import httpx

from .base import ChatResult, ProviderError

RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}


class OpenAICompatProvider:
    def __init__(self, base_url: str, api_key: str | None, timeout_s: float = 40.0, max_retries: int = 3):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.max_retries = max_retries
        self._client = httpx.AsyncClient(timeout=timeout_s)
        # (model, param) pairs the endpoint rejected; we stop sending them
        self._unsupported: set[tuple[str, str]] = set()

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            raise ProviderError(f"missing API key for {self.base_url}")
        return {"Authorization": f"Bearer {self.api_key}"}

    async def _post(self, path: str, **kwargs: Any) -> dict[str, Any]:
        delay = 1.0
        for attempt in range(self.max_retries + 1):
            try:
                resp = await self._client.post(f"{self.base_url}{path}", headers=self._headers(), **kwargs)
            except httpx.TransportError as exc:
                if attempt == self.max_retries:
                    raise ProviderError(f"network error: {exc}") from exc
            else:
                if resp.status_code < 400:
                    return resp.json()
                if resp.status_code not in RETRY_STATUS or attempt == self.max_retries:
                    raise ProviderError(f"{resp.status_code}: {resp.text[:300]}", status=resp.status_code)
                retry_after = resp.headers.get("retry-after")
                if retry_after:
                    try:
                        delay = max(delay, float(retry_after))
                    except ValueError:
                        pass
            await asyncio.sleep(delay + random.random() * 0.3)
            delay = min(delay * 2, 20)
        raise ProviderError("unreachable")

    async def chat(self, model, messages, *, temperature=0.0, max_tokens=600,
                   logprobs=False, reasoning_effort=None) -> ChatResult:
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if logprobs and (model, "logprobs") not in self._unsupported:
            body["logprobs"] = True
        if reasoning_effort and (model, "reasoning_effort") not in self._unsupported:
            body["reasoning_effort"] = reasoning_effort
        t0 = time.perf_counter()
        try:
            data = await self._post("/chat/completions", json=body)
        except ProviderError as exc:
            # Some endpoints reject optional params: drop the offending one and retry once.
            dropped = [p for p in ("logprobs", "reasoning_effort")
                       if p in body and exc.status in (400, 422) and p.split("_")[0] in str(exc).lower()]
            if not dropped:
                raise
            for p in dropped:
                body.pop(p)
                self._unsupported.add((model, p))
            data = await self._post("/chat/completions", json=body)
        latency = (time.perf_counter() - t0) * 1000
        choice = data["choices"][0]
        text = choice["message"].get("content") or ""
        lp: list[float] = []
        content_lp = (choice.get("logprobs") or {}).get("content") or []
        for tok in content_lp:
            if isinstance(tok, dict) and tok.get("logprob") is not None:
                lp.append(float(tok["logprob"]))
        usage = data.get("usage") or {}
        return ChatResult(
            text=text.strip(),
            model=model,
            tokens_in=int(usage.get("prompt_tokens", 0)),
            tokens_out=int(usage.get("completion_tokens", 0)),
            latency_ms=latency,
            token_logprobs=lp,
            raw={"finish_reason": choice.get("finish_reason")},
        )

    async def transcribe(self, model: str, audio: bytes, filename: str) -> ChatResult:
        t0 = time.perf_counter()
        data = await self._post(
            "/audio/transcriptions",
            data={"model": model, "response_format": "json"},
            files={"file": (filename or "audio.wav", audio)},
        )
        return ChatResult(text=data.get("text", "").strip(), model=model,
                          latency_ms=(time.perf_counter() - t0) * 1000)

    async def aclose(self) -> None:
        await self._client.aclose()
