"""Lists the model IDs a provider in config/models.yaml offers to your API key.

    python scripts/list_models.py nebius            # every model
    python scripts/list_models.py nebius llama      # only IDs containing "llama"
"""
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from neuroroute.config import get_settings  # noqa: E402

s = get_settings()
name = sys.argv[1]
needle = sys.argv[2].lower() if len(sys.argv) > 2 else ""
cfg = s.providers[name]
r = httpx.get(cfg["base_url"].rstrip("/") + "/models",
              headers={"Authorization": f"Bearer {s.api_key(name)}"}, timeout=30)
r.raise_for_status()
for m in sorted(x["id"] for x in r.json().get("data", [])):
    if needle in m.lower():
        print(m)
