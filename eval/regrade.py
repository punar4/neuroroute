"""Checks benchmark runs for grading gaps and, if asked, re-grades the LLM-judged rows.

    python -m eval.regrade                      # report: correct / wrong / ungraded per slice
    python -m eval.regrade --apply              # re-grade every judged row with the judge in models.yaml
    python -m eval.regrade --apply --only-missing   # re-grade only rows the judge failed on
    python -m eval.regrade --drop-errors        # delete rows that crashed (e.g. 429), so run_eval redoes them

Model answers are not re-run: the stored answer (first 600 characters) is graded again, so this
costs one judge call per row. A backup of the original file is written next to it (.bak).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from neuroroute.config import DATA_DIR, RESULTS_DIR, get_settings
from neuroroute.providers.registry import ProviderRegistry

from .judge import llm_judge


def load_rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def report(rows: list[dict]) -> None:
    by_slice: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        c = by_slice[r["slice"]]
        c["runs"] += 1
        if r.get("error"):
            c["run_error"] += 1
        elif r.get("correct") is True:
            c["correct"] += 1
        elif r.get("correct") is False:
            c["wrong"] += 1
        else:
            c["ungraded"] += 1
    print(f"{'slice':<16}{'runs':>6}{'correct':>9}{'wrong':>7}{'ungraded':>10}{'run_error':>11}")
    for s, c in sorted(by_slice.items()):
        print(f"{s:<16}{c['runs']:>6}{c['correct']:>9}{c['wrong']:>7}{c['ungraded']:>10}{c['run_error']:>11}")
    # accuracy per tier, and answers that came back empty (a provider failure the router absorbed)
    by_tier: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        t = r["key"].split("|")[-1]
        c = by_tier[f"{r['slice']}/{t}"]
        c["runs"] += 1
        c["correct"] += r.get("correct") is True
        c["empty"] += not (r.get("answer") or "").strip() and not r.get("error")
    print(f"\n{'slice/tier':<26}{'runs':>6}{'correct':>9}{'empty answers':>15}")
    for k, c in sorted(by_tier.items()):
        print(f"{k:<26}{c['runs']:>6}{c['correct']:>9}{c['empty']:>15}")
    errs = [r["error"] for r in rows if r.get("error")][:3]
    notes = [r.get("judge_note", "") for r in rows if not r.get("error") and r.get("correct") is None][:3]
    for e in errs:
        print(f"  run error sample: {e[:160]!r}")
    for n in notes:
        print(f"  ungraded sample (judge said): {n[:160]!r}")


async def regrade(rows: list[dict], only_missing: bool, concurrency: int) -> int:
    settings = get_settings()
    registry = ProviderRegistry(settings, record_path=RESULTS_DIR / "recordings.jsonl")
    spec = settings.roles["judge"]
    provider = registry.for_spec(spec)
    items = {json.loads(l)["id"]: json.loads(l) for l in
             (DATA_DIR / "eval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [r for r in rows if r.get("scoring") == "judge" and r.get("answer") is not None
            and not r.get("error") and (not only_missing or r.get("correct") is None)]
    print(f"re-grading {len(todo)} rows with {spec.provider}/{spec.id}")
    sem = asyncio.Semaphore(concurrency)
    done = {"n": 0}

    async def one(r: dict) -> None:
        item = items.get(r["item_id"])
        if item is None:
            return
        async with sem:
            try:
                ok, why = await llm_judge(provider, spec, item["query"], item["reference"], r["answer"])
            except Exception as exc:  # keep going; the row stays ungraded
                ok, why = None, f"judge error: {str(exc)[:150]}"
        r["correct"], r["judge_note"] = ok, why
        done["n"] += 1
        if done["n"] % 20 == 0:
            print(f"  {done['n']}/{len(todo)} re-graded")

    await asyncio.gather(*(one(r) for r in todo))
    await registry.aclose()
    return len(todo)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--file", default=str(RESULTS_DIR / "tier_runs.jsonl"))
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--only-missing", action="store_true")
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--drop-errors", action="store_true",
                    help="remove crashed rows; model answers replay from recordings on the re-run")
    ap.add_argument("--drop-tier", type=int, help="also remove every row of this tier (e.g. after changing its model)")
    args = ap.parse_args()
    path = Path(args.file)
    rows = load_rows(path)
    print(f"{path.name}: before")
    report(rows)
    if args.drop_errors or args.drop_tier:
        shutil.copy(path, path.with_suffix(path.suffix + ".bak"))
        kept = [r for r in rows if not r.get("error")
                and not (args.drop_tier and r["key"].endswith(f"|tier{args.drop_tier}"))]
        path.write_text("\n".join(json.dumps(r) for r in kept) + "\n", encoding="utf-8")
        print(f"\nremoved {len(rows) - len(kept)} rows; re-run the same run_eval command to redo them")
        return
    if not args.apply:
        return
    shutil.copy(path, path.with_suffix(path.suffix + ".bak"))
    asyncio.run(regrade(rows, args.only_missing, args.concurrency))
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    print(f"\n{path.name}: after")
    report(rows)


if __name__ == "__main__":
    main()