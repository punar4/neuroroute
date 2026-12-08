"""Builds data/eval.jsonl: 150 items across 6 slices, split 2:1 into calibration and test.

    python -m eval.build_dataset            # fetches 40 GSM8K test items from Hugging Face
    python -m eval.build_dataset --no-gsm8k # offline: skips GSM8K

Each row: id, slice, query, reference, scoring ("exact"|"judge"), answer (number, for exact),
image (path or null), split ("calibration"|"test").
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import httpx

from neuroroute.config import DATA_DIR
from .items import EASY, HANDBOOK, HARD, HIGH_RISK

GSM8K_URL = "https://datasets-server.huggingface.co/rows"
IMG_DIR = DATA_DIR / "eval_images"


def fetch_gsm8k(n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    offsets = sorted(rng.sample(range(0, 1300), n))
    rows = []
    with httpx.Client(timeout=30) as client:
        for off in offsets:
            r = client.get(GSM8K_URL, params={"dataset": "openai/gsm8k", "config": "main",
                                              "split": "test", "offset": off, "length": 1})
            r.raise_for_status()
            row = r.json()["rows"][0]["row"]
            ans = float(row["answer"].split("####")[-1].strip().replace(",", ""))
            rows.append({"query": row["question"], "answer": ans, "gsm8k_index": off})
    return rows


def make_receipts(n: int, seed: int) -> list[dict]:
    """Synthetic shop receipts with known totals (Pillow)."""
    from PIL import Image, ImageDraw, ImageFont

    IMG_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    shops = ["GREEN BASKET MART", "CITY PHARMACY", "CHAI POINT CAFE", "SHARMA ELECTRICALS", "DAILY FRESH",
             "BOOK NOOK", "METRO STATIONERS", "SPICE ROUTE KITCHEN", "QUICKFIX HARDWARE", "BLUE LEAF GROCERS"]
    goods = [("Basmati rice 5kg", 640), ("Sunflower oil 1L", 185), ("Toor dal 1kg", 162), ("Milk 1L", 34),
             ("Notebook A4", 75), ("Paracetamol strip", 30), ("LED bulb 9W", 120), ("Masala chai", 60),
             ("Paneer tikka", 260), ("Extension cord", 450), ("Bread loaf", 45), ("Ball pens x5", 50)]
    try:
        font = ImageFont.truetype("DejaVuSansMono.ttf", 16)
        big = ImageFont.truetype("DejaVuSansMono-Bold.ttf", 20)
    except OSError:
        font = big = ImageFont.load_default()
    items = []
    for i in range(n):
        lines = rng.sample(goods, rng.randint(2, 5))
        qty = [rng.randint(1, 3) for _ in lines]
        subtotal = sum(p * q for (_, p), q in zip(lines, qty))
        gst = round(subtotal * 0.05, 2) if i % 2 == 0 else 0.0
        total = round(subtotal + gst, 2)
        img = Image.new("RGB", (420, 140 + 30 * (len(lines) + 5)), "white")
        d = ImageDraw.Draw(img)
        d.text((30, 25), shops[i % len(shops)], fill="black", font=big)
        d.text((30, 60), f"{rng.randint(1, 28):02d} Nov 2026   {rng.randint(9, 21)}:{rng.randint(10, 59)}",
               fill="black", font=font)
        y = 100
        for (name, price), q in zip(lines, qty):
            d.text((30, y), f"{name} x{q}", fill="black", font=font)
            d.text((300, y), f"{price * q:.2f}", fill="black", font=font)
            y += 30
        d.text((30, y + 10), "Subtotal", fill="black", font=font)
        d.text((300, y + 10), f"{subtotal:.2f}", fill="black", font=font)
        if gst:
            d.text((30, y + 40), "GST 5%", fill="black", font=font)
            d.text((300, y + 40), f"{gst:.2f}", fill="black", font=font)
        d.text((30, y + 75), "TOTAL", fill="black", font=big)
        d.text((290, y + 75), f"{total:.2f}", fill="black", font=big)
        path = IMG_DIR / f"receipt_{i:02d}.png"
        img.save(path)
        items.append({"query": "What is the total amount paid on this receipt, in rupees?",
                      "answer": total, "image": str(path.relative_to(DATA_DIR.parent))})
    return items


def build(include_gsm8k: bool = True, seed: int = 7) -> list[dict]:
    rows: list[dict] = []
    for q, ref in EASY:
        rows.append({"slice": "easy", "query": q, "reference": ref, "scoring": "judge"})
    for q, ref in HANDBOOK:
        rows.append({"slice": "handbook", "query": q, "reference": ref, "scoring": "judge"})
    for q, ref in HIGH_RISK:
        rows.append({"slice": "high_risk", "query": q, "reference": ref, "scoring": "judge"})
    for q, ans in HARD:
        rows.append({"slice": "hard_reasoning", "query": q, "reference": str(ans), "scoring": "exact", "answer": ans})
    if include_gsm8k:
        try:
            for r in fetch_gsm8k(40, seed):
                rows.append({"slice": "math", "query": r["query"], "reference": str(r["answer"]),
                             "scoring": "exact", "answer": r["answer"], "source": f"gsm8k/test/{r['gsm8k_index']}"})
        except Exception as exc:  # offline: keep going without GSM8K
            print(f"warning: GSM8K fetch failed ({exc}); continuing without the math slice")
    for r in make_receipts(10, seed):
        rows.append({"slice": "image", "query": r["query"], "reference": str(r["answer"]),
                     "scoring": "exact", "answer": r["answer"], "image": r["image"]})

    # stratified 2:1 split, seeded so it never changes between runs
    rng = random.Random(seed)
    by_slice: dict[str, list[dict]] = {}
    for r in rows:
        by_slice.setdefault(r["slice"], []).append(r)
    for slice_rows in by_slice.values():
        rng.shuffle(slice_rows)
        cut = round(len(slice_rows) * 2 / 3)
        for i, r in enumerate(slice_rows):
            r["split"] = "calibration" if i < cut else "test"
    out = []
    for i, r in enumerate(rows):
        slug = re.sub(r"[^a-z0-9]+", "-", r["query"].lower())[:30].strip("-")
        out.append({"id": f"{r['slice']}-{i:03d}-{slug}", **r})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-gsm8k", action="store_true")
    ap.add_argument("--out", default=str(DATA_DIR / "eval.jsonl"))
    args = ap.parse_args()
    rows = build(include_gsm8k=not args.no_gsm8k)
    Path(args.out).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    counts: dict[str, int] = {}
    for r in rows:
        counts[f"{r['slice']}/{r['split']}"] = counts.get(f"{r['slice']}/{r['split']}", 0) + 1
    print(f"wrote {len(rows)} items to {args.out}")
    print(json.dumps(dict(sorted(counts.items())), indent=2))


if __name__ == "__main__":
    main()
