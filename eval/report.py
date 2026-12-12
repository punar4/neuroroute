"""Turns run logs into results/benchmark.json, results/table.md and results/pareto.png.

Every number is computed on the held-out test split only.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

from neuroroute.config import RESULTS_DIR

COLORS = {1: "#1F8A70", 2: "#C98500", 3: "#B4236B", 4: "#6A3FB5"}
INK, INK2, RULE = "#1D2A35", "#55636F", "#C9D1D8"


def read(path: Path, split: str) -> list[dict]:
    if not path.exists():
        return []
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [r for r in rows if r.get("split") == split and r.get("error") is None]


def pct(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    i = min(int(round(q * (len(xs) - 1))), len(xs) - 1)
    return xs[i]


def summarize(name: str, rows: list[dict], cost_key: str = "cost") -> dict:
    n = len(rows)
    lat = [r["latency_ms"] for r in rows]
    return {
        "name": name, "n": n,
        "accuracy": sum(1 for r in rows if r["correct"]) / n if n else 0.0,
        "avg_cost_usd": statistics.fmean(r[cost_key] for r in rows) if n else 0.0,
        "p50_latency_ms": pct(lat, 0.5), "p95_latency_ms": pct(lat, 0.95),
        "escalation_rate": (sum(1 for r in rows if r.get("escalations")) / n) if n and "budget" in rows[0] else None,
        "p50_overhead_ms": (pct([r["overhead_ms"] for r in rows if r.get("overhead_ms") is not None], 0.5)
                            if n and "budget" in rows[0] else None),
        "abstain_rate": (sum(1 for r in rows if r.get("status") == "abstained") / n) if n else 0.0,
    }


def build(split: str = "test") -> dict:
    tiers = read(RESULTS_DIR / "tier_runs.jsonl", split)
    router = read(RESULTS_DIR / "router_runs.jsonl", split)
    if not tiers:
        raise SystemExit("no tier runs for this split; run: python -m eval.run_eval --tiers")
    names = {1: "Always small", 2: "Always medium", 3: "Always large", 4: "Always frontier"}
    by_tier: dict[int, list[dict]] = defaultdict(list)
    for r in tiers:
        by_tier[r["tier"]].append(r)
    systems = [dict(summarize(names.get(t, f"Always tier {t}"), rows, "answer_cost"), tier=t)
               for t, rows in sorted(by_tier.items())]

    # Random router (uniform over tiers): expected accuracy and cost
    systems.append({"name": "Random router", "n": systems[0]["n"],
                    "accuracy": statistics.fmean(s["accuracy"] for s in systems),
                    "avg_cost_usd": statistics.fmean(s["avg_cost_usd"] for s in systems),
                    "p50_latency_ms": statistics.fmean(s["p50_latency_ms"] for s in systems),
                    "p95_latency_ms": max(s["p95_latency_ms"] for s in systems),
                    "escalation_rate": None, "abstain_rate": 0.0})

    # Oracle: the cheapest tier that was correct for each item
    by_item: dict[str, list[dict]] = defaultdict(list)
    for r in tiers:
        by_item[r["item_id"]].append(r)
    oracle_rows = []
    for rows in by_item.values():
        ok = sorted((r for r in rows if r["correct"]), key=lambda r: r["answer_cost"])
        pick = ok[0] if ok else min(rows, key=lambda r: r["tier"])
        oracle_rows.append(pick)
    systems.append(dict(summarize("Oracle (cheapest correct tier)", oracle_rows, "answer_cost"), oracle=True))

    curves: dict[str, list[dict]] = {}
    groups: dict[tuple[str, float], list[dict]] = defaultdict(list)
    for r in router:
        groups[(r["system"], r["budget"])].append(r)
    for (system, budget), rows in sorted(groups.items()):
        s = summarize(f"{system} @ budget {budget:g}", rows)
        s["budget"] = budget
        curves.setdefault(system, []).append(s)

    main_name = "NeuroRoute (calibrated)" if "NeuroRoute (calibrated)" in curves else next(iter(curves), None)
    headline, by_slice, hero, ci_out = "", {}, None, None
    large = next((s for s in systems if s.get("tier") == max(by_tier)), None)
    if main_name:
        hero = min(curves[main_name], key=lambda s: abs(s["budget"] - 0.5))
        systems.append(dict(hero, name=f"{main_name}, budget {hero['budget']:g}", hero=True))
        if large and large["accuracy"] and large["avg_cost_usd"]:
            kept = hero["accuracy"] / large["accuracy"] * 100
            saved = (1 - hero["avg_cost_usd"] / large["avg_cost_usd"]) * 100
            over = hero.get("p50_overhead_ms")
            headline = (f"On {hero['n']} held-out requests, NeuroRoute kept {kept:.0f}% of the large model's accuracy "
                        f"({hero['accuracy'] * 100:.1f}% vs {large['accuracy'] * 100:.1f}%) at "
                        f"{'a ' + format(saved, '.0f') + '% lower' if saved >= 0 else format(-saved, '.0f') + '% higher'} "
                        f"cost per request" + (f", deciding each route in {over:.1f} ms (p50)." if over is not None else "."))
        hero_rows = groups[(main_name, hero["budget"])]
        if large:
            ci = bootstrap_ci(hero_rows, by_tier[max(by_tier)])
            if ci:
                headline += (f" 95% bootstrap intervals: accuracy kept {ci['kept_pct'][0]:.0f} to {ci['kept_pct'][1]:.0f}%, "
                             f"cost saved {ci['saved_pct'][0]:.0f} to {ci['saved_pct'][1]:.0f}%.")
                ci_out = ci
        tmp: dict[str, list[dict]] = defaultdict(list)
        for r in hero_rows:
            tmp[r["slice"]].append(r)
        for sl, rows in sorted(tmp.items()):
            dist: dict[str, int] = defaultdict(int)
            for r in rows:
                dist[str(r["tier"]) if r.get("tier") else r.get("status", "none")] += 1
            by_slice[sl] = {"n": len(rows), "accuracy": sum(1 for r in rows if r["correct"]) / len(rows),
                            "avg_cost_usd": statistics.fmean(r["cost"] for r in rows), "final_tier": dict(dist)}

    judge_failures = sum(1 for r in tiers + router if r.get("correct") is None)
    return {"split": split, "headline": headline, "systems": systems, "curves": curves, "by_slice": by_slice,
            "ci95": ci_out, "judge_failures": judge_failures,
            "note": ("Baselines answer with one model call (plus the same retrieval or vision step). NeuroRoute's "
                     "cost includes its checks and escalations. Costs are list-price equivalents; accuracy is "
                     "exact match for numeric items and an LLM judge for the rest.")}


def bootstrap_ci(hero_rows: list[dict], large_rows: list[dict], n_boot: int = 2000, seed: int = 0) -> dict | None:
    """Resample test items with replacement; 95% intervals for accuracy kept and cost saved
    versus the large model. Paired by item, so both systems see the same resampled questions."""
    h = {r["item_id"]: r for r in hero_rows}
    l = {r["item_id"]: r for r in large_rows}
    ids = sorted(set(h) & set(l))
    if len(ids) < 10:
        return None
    rng = random.Random(seed)
    kept, saved = [], []
    for _ in range(n_boot):
        sample = [rng.choice(ids) for _ in ids]
        acc_h = sum(1 for i in sample if h[i]["correct"]) / len(sample)
        acc_l = sum(1 for i in sample if l[i]["correct"]) / len(sample)
        cost_h = sum(h[i]["cost"] for i in sample)
        cost_l = sum(l[i]["answer_cost"] for i in sample)
        if acc_l > 0:
            kept.append(acc_h / acc_l * 100)
        if cost_l > 0:
            saved.append((1 - cost_h / cost_l) * 100)
    q = lambda xs: (sorted(xs)[int(0.025 * len(xs))], sorted(xs)[int(0.975 * len(xs)) - 1]) if xs else (0, 0)
    return {"kept_pct": q(kept), "saved_pct": q(saved), "items": len(ids), "resamples": n_boot}


def plot(data: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    fig, ax = plt.subplots(figsize=(9, 5.4), dpi=160)
    fig.patch.set_facecolor("#F6F8F9")
    ax.set_facecolor("#F6F8F9")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(RULE)
    ax.tick_params(colors=INK2)
    ax.grid(True, color=RULE, linewidth=0.6, alpha=0.7)
    ax.set_xscale("log")

    def xy(s):
        return s["avg_cost_usd"] * 1000, s["accuracy"] * 100

    shown = [s for s in data["systems"] if not s.get("hero")]
    for s in shown:
        x, y = xy(s)
        if "tier" in s:
            ax.scatter(x, y, s=90, color=COLORS.get(s["tier"], INK2), zorder=3)
        elif s.get("oracle"):
            ax.scatter(x, y, s=140, marker="*", color=INK, zorder=3)
        else:
            ax.scatter(x, y, s=70, marker="D", color=INK2, zorder=3)

    # Labels: systems that land on (almost) the same point share one label instead of printing
    # on top of each other, and labels near the right edge go to the left of their point.
    groups: list[list[dict]] = []
    for s in shown:
        x, y = xy(s)
        for g in groups:
            gx, gy = xy(g[0])
            if abs(np.log10(x) - np.log10(gx)) < 0.03 and abs(y - gy) < 0.8:
                g.append(s)
                break
        else:
            groups.append([s])
    xs_all = [xy(s)[0] for s in data["systems"]] + [xy(p)[0] for pts in data["curves"].values() for p in pts]
    right_edge = np.log10(max(xs_all)) if xs_all else 0.0
    for g in groups:
        x, y = xy(g[0])
        label = " = ".join(s["name"] for s in g)
        near_right = right_edge - np.log10(x) < 0.25
        ax.annotate(label, (x, y), textcoords="offset points", xytext=(-10, -4) if near_right else (10, -4),
                    ha="right" if near_right else "left", fontsize=9, color=INK2)
    styles = {"NeuroRoute (calibrated)": ("-", INK), "NeuroRoute (priors)": ("--", INK2)}
    for name, pts in data["curves"].items():
        pts = sorted(pts, key=lambda s: s["avg_cost_usd"])
        ls, col = styles.get(name, ("-", INK))
        ax.plot([xy(s)[0] for s in pts], [xy(s)[1] for s in pts], ls, color=col, linewidth=2.2,
                marker="o", markersize=5, label=name, zorder=4)
        last = None
        for s in pts:
            x, y = xy(s)
            if last is None or abs(np.log10(x) - np.log10(last[0])) > 0.09 or abs(y - last[1]) > 1.5:
                ax.annotate(f"budget {s['budget']:g}", (x, y), textcoords="offset points", xytext=(-6, 8),
                            fontsize=8, color=col)
                last = (x, y)
    fmt = FuncFormatter(lambda v, _: f"${v:.3g}")
    ax.xaxis.set_major_formatter(fmt)
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Cost per 1,000 requests (USD, list-price equivalent, log scale)", color=INK)
    ax.set_ylabel("Accuracy on held-out requests (%)", color=INK)
    title = "NeuroRoute against fixed-model baselines"
    ax.set_title(title, loc="left", color=INK, fontsize=13, fontweight="bold")
    if data["curves"]:
        ax.legend(frameon=False, loc="upper right", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def table_md(data: dict) -> str:
    lines = ["| System | Accuracy | Cost / 1K requests | p50 latency | p95 latency | Escalated | Abstained |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for s in data["systems"]:
        esc = "" if s.get("escalation_rate") is None else f"{s['escalation_rate'] * 100:.0f}%"
        name = f"**{s['name']}**" if s.get("hero") else s["name"]
        lines.append(f"| {name} | {s['accuracy'] * 100:.1f}% | ${s['avg_cost_usd'] * 1000:.4f} | "
                     f"{s['p50_latency_ms']:.0f} ms | {s['p95_latency_ms']:.0f} ms | {esc} | "
                     f"{s['abstain_rate'] * 100:.0f}% |")
    if data["by_slice"]:
        lines += ["", "| Slice (NeuroRoute, budget 0.5) | Items | Accuracy | Cost / 1K | Final tier counts |",
                  "| --- | ---: | ---: | ---: | --- |"]
        for sl, d in data["by_slice"].items():
            tiers = ", ".join(f"{k}: {v}" for k, v in sorted(d["final_tier"].items()))
            lines.append(f"| {sl} | {d['n']} | {d['accuracy'] * 100:.0f}% | ${d['avg_cost_usd'] * 1000:.4f} | {tiers} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    data = build(args.split)
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "benchmark.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    (RESULTS_DIR / "table.md").write_text(table_md(data), encoding="utf-8")
    plot(data, RESULTS_DIR / "pareto.png")
    print(data["headline"] or "(no router runs yet)")
    if data["judge_failures"]:
        print(f"warning: {data['judge_failures']} answers could not be graded (judge reply had no verdict); "
              "they count as wrong. Check the judge model and its quota.")
    print(table_md(data))


if __name__ == "__main__":
    main()
