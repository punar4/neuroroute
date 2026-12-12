"""Tests run fully offline: mock models, hashing embedder, a throwaway data dir."""
import os
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_tmp = Path(tempfile.mkdtemp(prefix="neuroroute-test-"))
for name in ("handbook.md", "seed_routes.jsonl"):
    shutil.copy(ROOT / "data" / name, _tmp / name)

os.environ["NEUROROUTE_MODE"] = "mock"
os.environ["NEUROROUTE_MOCK_SPEED"] = "0"
os.environ["NEUROROUTE_EMBEDDER"] = "hash"
os.environ["NEUROROUTE_DATA"] = str(_tmp)
os.environ["NEUROROUTE_ONLINE_LEARNING"] = "0"
os.environ.pop("NEUROROUTE_RECORD", None)
os.environ["NEUROROUTE_RATE_LIMIT"] = "1000"          # tests share one client address
os.environ["NEUROROUTE_SESSION_RATE_LIMIT"] = "1000"
os.environ["NEUROROUTE_SESSION_BUDGET_USD"] = "0"     # 0 = no cap; the spend tests set their own
os.environ["NEUROROUTE_DAILY_BUDGET_USD"] = "0"
os.environ.pop("NEUROROUTE_ADMIN_KEY", None)
os.environ.pop("NEUROROUTE_API_KEY", None)
