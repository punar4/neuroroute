"""Security primitives for the public API: sessions, client identity, rate limits, spend caps.

Everything here is process-local by default. Set NEUROROUTE_REDIS_URL to share rate limits and
spend counters across instances (the `redis` package is then required).

Design notes
- Session tokens are stateless, HMAC-SHA256-signed, short-lived and bound to a random session id.
  The web page gets one from POST /v1/session; nothing secret is ever shipped in the page.
- Client identity for rate limiting never trusts a client-supplied header unless the deployment
  says how many proxies sit in front of the app (NEUROROUTE_TRUSTED_PROXY_HOPS). Then the address
  is read from the right-hand end of X-Forwarded-For, which only those proxies can write.
- Spend caps bound the money an anonymous visitor or a script can burn: a global daily cap and a
  per-session daily cap, both in USD at list prices.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass

from fastapi import HTTPException, Request

log = logging.getLogger("neuroroute.security")


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def constant_time_equal(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


# ---------------------------------------------------------------------------------- sessions
_SECRET = os.getenv("NEUROROUTE_SESSION_SECRET") or secrets.token_hex(32)
if not os.getenv("NEUROROUTE_SESSION_SECRET"):
    log.info("NEUROROUTE_SESSION_SECRET not set: using a random per-process secret "
             "(sessions end when the process restarts)")


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


@dataclass(frozen=True)
class Session:
    sid: str          # random id; used to scope requests, feedback and spend
    exp: float


def session_ttl_s() -> int:
    return _env_int("NEUROROUTE_SESSION_TTL_S", 3600)


def issue_session(secret: str | None = None) -> tuple[str, Session]:
    s = Session(sid=secrets.token_hex(12), exp=time.time() + session_ttl_s())
    body = _b64(json.dumps({"sid": s.sid, "exp": int(s.exp)}, separators=(",", ":")).encode())
    sig = _b64(hmac.new((secret or _SECRET).encode(), body.encode(), hashlib.sha256).digest())
    return f"{body}.{sig}", s


def verify_session(token: str, secret: str | None = None) -> Session | None:
    if not token or token.count(".") != 1 or len(token) > 512:
        return None
    body, sig = token.split(".")
    good = _b64(hmac.new((secret or _SECRET).encode(), body.encode(), hashlib.sha256).digest())
    if not constant_time_equal(sig, good):
        return None
    try:
        data = json.loads(_unb64(body))
        s = Session(sid=str(data["sid"]), exp=float(data["exp"]))
    except (ValueError, KeyError, TypeError):
        return None
    return s if s.exp > time.time() else None


def session_from(request: Request) -> Session | None:
    return verify_session(request.headers.get("x-session-token", ""))


def owner_of(sid: str | None) -> str | None:
    """What the trace store keeps: a hash of the session id, never the token."""
    return hashlib.sha256(sid.encode()).hexdigest()[:32] if sid else None


# --------------------------------------------------------------------------- client identity
def client_ip(request: Request) -> str:
    """The caller's address. X-Forwarded-For is only read when NEUROROUTE_TRUSTED_PROXY_HOPS
    says how many proxies we sit behind (Render: 1), and then from the right-hand end, which a
    client cannot forge; the left-hand values are whatever the client sent."""
    hops = _env_int("NEUROROUTE_TRUSTED_PROXY_HOPS", 0)
    peer = request.client.host if request.client else "unknown"
    if hops <= 0:
        return peer
    chain = [p.strip() for p in request.headers.get("x-forwarded-for", "").split(",") if p.strip()]
    if len(chain) >= hops:
        return chain[-hops]
    return peer


# ------------------------------------------------------------------------------ rate limiting
class SlidingWindowLimiter:
    """Per-key sliding window with bounded memory: at most `max_keys` keys, oldest evicted,
    idle keys expire. Safe against a flood of distinct keys (spoofed or real)."""

    def __init__(self, max_keys: int = 10_000):
        self.max_keys = max_keys
        self._hits: OrderedDict[str, deque] = OrderedDict()
        self._lock = threading.Lock()

    def hit(self, key: str, limit: int, window_s: float = 60.0) -> bool:
        """Record a hit; False if the key is over its limit."""
        if limit <= 0:
            return True
        now = time.monotonic()
        with self._lock:
            q = self._hits.pop(key, None) or deque()
            while q and now - q[0] > window_s:
                q.popleft()
            allowed = len(q) < limit
            if allowed:
                q.append(now)
            self._hits[key] = q                     # most recently used goes last
            while len(self._hits) > self.max_keys:
                self._hits.popitem(last=False)
            return allowed

    def __len__(self) -> int:
        return len(self._hits)

    def clear(self) -> None:
        with self._lock:
            self._hits.clear()


class RedisLimiter:
    """Fixed-window limiter shared across instances (approximate, but never unbounded)."""

    def __init__(self, url: str):
        import redis  # optional dependency
        self.r = redis.Redis.from_url(url)

    def hit(self, key: str, limit: int, window_s: float = 60.0) -> bool:
        if limit <= 0:
            return True
        bucket = f"nr:rl:{key}:{int(time.time() // window_s)}"
        n = self.r.incr(bucket)
        if n == 1:
            self.r.expire(bucket, int(window_s) + 1)
        return n <= limit

    def clear(self) -> None:   # tests only; shared counters expire on their own
        pass


def _make_limiter():
    url = os.getenv("NEUROROUTE_REDIS_URL")
    if url:
        try:
            return RedisLimiter(url)
        except Exception:  # fall back rather than crash; logged
            log.exception("Redis unavailable; using the in-process rate limiter")
    return SlidingWindowLimiter()


limiter = _make_limiter()


def limit(request: Request, bucket: str, per_min: int) -> None:
    if not limiter.hit(f"{bucket}:{client_ip(request)}", per_min):
        raise HTTPException(429, f"Too many requests. The limit is {per_min} per minute.",
                            headers={"Retry-After": "60"})


# ---------------------------------------------------------------------------------- spend cap
class SpendGuard:
    """Daily USD caps at list prices: one global, one per session or API key. Counters reset at
    UTC midnight. Checked before a request runs and charged with its real cost afterwards."""

    def __init__(self):
        self._lock = threading.Lock()
        self._day = self._today()
        self._total = 0.0
        self._by_key: OrderedDict[str, float] = OrderedDict()

    @staticmethod
    def _today() -> str:
        return time.strftime("%Y-%m-%d", time.gmtime())

    @staticmethod
    def global_cap() -> float:
        return _env_float("NEUROROUTE_DAILY_BUDGET_USD", 5.0)

    @staticmethod
    def key_cap() -> float:
        return _env_float("NEUROROUTE_SESSION_BUDGET_USD", 0.25)

    def _roll(self) -> None:
        today = self._today()
        if today != self._day:
            self._day, self._total, self._by_key = today, 0.0, OrderedDict()

    def check(self, key: str) -> None:
        with self._lock:
            self._roll()
            if self.global_cap() > 0 and self._total >= self.global_cap():
                raise HTTPException(503, "The daily usage budget for this service is used up. "
                                         "Please try again tomorrow.", headers={"Retry-After": "3600"})
            if self.key_cap() > 0 and self._by_key.get(key, 0.0) >= self.key_cap():
                raise HTTPException(429, "Your daily usage budget is used up. Please try again tomorrow.")

    def remaining_fraction(self) -> float:
        with self._lock:
            self._roll()
            cap = self.global_cap()
            return 1.0 if cap <= 0 else max(0.0, 1 - self._total / cap)

    def charge(self, key: str, usd: float) -> None:
        with self._lock:
            self._roll()
            self._total += max(usd, 0.0)
            self._by_key[key] = self._by_key.pop(key, 0.0) + max(usd, 0.0)
            while len(self._by_key) > 100_000:
                self._by_key.popitem(last=False)

    def reset(self) -> None:
        with self._lock:
            self._total, self._by_key = 0.0, OrderedDict()

    def snapshot(self) -> dict:
        with self._lock:
            self._roll()
            return {"day": self._day, "spent_usd": round(self._total, 6),
                    "global_cap_usd": self.global_cap(), "per_key_cap_usd": self.key_cap()}


class RedisSpendGuard(SpendGuard):
    """Same caps, counters shared across instances (INCRBYFLOAT on per-day keys)."""

    def __init__(self, url: str):
        super().__init__()
        import redis  # optional dependency
        self.r = redis.Redis.from_url(url)

    def _k(self, key: str = "") -> str:
        return f"nr:spend:{self._today()}:{key or '_total'}"

    def check(self, key: str) -> None:
        total = float(self.r.get(self._k()) or 0)
        mine = float(self.r.get(self._k(key)) or 0)
        if self.global_cap() > 0 and total >= self.global_cap():
            raise HTTPException(503, "The daily usage budget for this service is used up. "
                                     "Please try again tomorrow.", headers={"Retry-After": "3600"})
        if self.key_cap() > 0 and mine >= self.key_cap():
            raise HTTPException(429, "Your daily usage budget is used up. Please try again tomorrow.")

    def remaining_fraction(self) -> float:
        cap = self.global_cap()
        return 1.0 if cap <= 0 else max(0.0, 1 - float(self.r.get(self._k()) or 0) / cap)

    def charge(self, key: str, usd: float) -> None:
        pipe = self.r.pipeline()
        for k in (self._k(), self._k(key)):
            pipe.incrbyfloat(k, max(usd, 0.0))
            pipe.expire(k, 2 * 86400)
        pipe.execute()

    def reset(self) -> None:
        pass

    def snapshot(self) -> dict:
        return {"day": self._today(), "spent_usd": round(float(self.r.get(self._k()) or 0), 6),
                "global_cap_usd": self.global_cap(), "per_key_cap_usd": self.key_cap(), "shared": True}


def _make_spend() -> SpendGuard:
    url = os.getenv("NEUROROUTE_REDIS_URL")
    if url:
        try:
            return RedisSpendGuard(url)
        except Exception:
            log.exception("Redis unavailable; using the in-process spend counters")
    return SpendGuard()


spend = _make_spend()


# ----------------------------------------------------------------------------- redaction
_SECRETISH = ("gsk_", "sk-", "AIza", "Bearer ", "api_key", "apikey", "authorization")


def public_error(exc: BaseException) -> str:
    """What a client may see about a failure: its kind, never its text (provider error bodies
    can echo account details, headers or prompts)."""
    name = type(exc).__name__
    if isinstance(exc, ValueError):
        return "invalid_input"
    if name in ("TimeoutError", "CancelledError"):
        return "timeout"
    if "Provider" in name:
        return "provider_error"
    return "internal_error"


def redact(text: str) -> str:
    out = text
    for marker in _SECRETISH:
        idx = out.find(marker)
        while idx != -1:
            out = out[:idx] + "[redacted]" + out[idx + len(marker) + 40:]
            idx = out.find(marker)
    return out
