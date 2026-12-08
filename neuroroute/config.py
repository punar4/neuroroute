"""Loads the model registry (config/models.yaml) and environment settings."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = Path(os.getenv("NEUROROUTE_CONFIG", ROOT / "config" / "models.yaml"))
DATA_DIR = Path(os.getenv("NEUROROUTE_DATA", ROOT / "data"))
RESULTS_DIR = ROOT / "results"


def load_dotenv(path: Path = ROOT / ".env") -> None:
    """Minimal .env loader (KEY=VALUE lines). Existing env vars win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass
class ModelSpec:
    name: str
    provider: str
    id: str
    tier: int = 0
    price_in: float = 0.0          # USD per 1M input tokens
    price_out: float = 0.0         # USD per 1M output tokens
    logprobs: bool = False
    reasoning_effort: str | None = None
    max_tokens: int = 600
    fallback: str | None = None
    price_per_hour: float = 0.0    # audio models

    def cost(self, tokens_in: int, tokens_out: int) -> float:
        return (tokens_in * self.price_in + tokens_out * self.price_out) / 1_000_000


@dataclass
class Settings:
    providers: dict[str, dict[str, Any]]
    tiers: list[ModelSpec]
    roles: dict[str, ModelSpec]
    router: dict[str, Any]
    mode: str = "mock"             # "live" or "mock"
    raw: dict[str, Any] = field(default_factory=dict)

    def tier(self, n: int) -> ModelSpec:
        for spec in self.tiers:
            if spec.tier == n:
                return spec
        raise KeyError(f"no tier {n}")

    @property
    def max_tier(self) -> int:
        return max(s.tier for s in self.tiers)

    def api_key(self, provider: str) -> str | None:
        env = self.providers.get(provider, {}).get("api_key_env")
        return os.getenv(env) if env else None


def _spec(name: str, d: dict[str, Any]) -> ModelSpec:
    known = {k: v for k, v in d.items() if k in ModelSpec.__dataclass_fields__ and k != "name"}
    return ModelSpec(name=name, **known)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    load_dotenv()
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    tiers = sorted((_spec(t["name"], t) for t in raw["tiers"]), key=lambda s: s.tier)
    roles = {name: _spec(name, d) for name, d in raw.get("roles", {}).items()}
    mode = os.getenv("NEUROROUTE_MODE", "").lower()
    if mode not in ("live", "mock"):
        mode = "live" if os.getenv("GROQ_API_KEY") else "mock"
    return Settings(
        providers=raw["providers"], tiers=tiers, roles=roles,
        router=raw.get("router", {}), mode=mode, raw=raw,
    )
