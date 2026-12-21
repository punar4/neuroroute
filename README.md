<div align="center">

# NeuroRoute

### Every AI request gets its own pathway: cheap where it can be, careful where it must be.

[![tests](https://github.com/punar4/neuroroute/actions/workflows/ci.yml/badge.svg)](https://github.com/punar4/neuroroute/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![OpenAI-compatible API](https://img.shields.io/badge/API-OpenAI--compatible-black)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

[**Live demo**](https://neuroroute.punar4.workers.dev) &nbsp;|&nbsp; [**Demo video**](https://youtu.be/tJ1UqWVmnC8) &nbsp;|&nbsp; [For judges](#for-judges-a-60-second-tour) &nbsp;|&nbsp; [Results](#results-49-held-out-requests-budget-05) &nbsp;|&nbsp; [How it works](#how-it-works) &nbsp;|&nbsp; [Quickstart](#quickstart) &nbsp;|&nbsp; [API](#drop-in-openai-compatible-api)

<a href="https://youtu.be/tJ1UqWVmnC8"><img src="https://img.youtube.com/vi/tJ1UqWVmnC8/hqdefault.jpg" alt="Watch the NeuroRoute demo" width="640"></a>

<sub>Built for SNH'26 (SpectoV National Hackathon), AI track, problem <b>SNH-AI-02: Self-Optimizing AI Inference Architecture</b></sub>

</div>

---

> **In simple words:** NeuroRoute is a smart dispatcher for AI. Easy questions go to a small, fast, cheap model; hard or risky ones get a bigger model plus a second opinion, the way a hospital triages patients instead of sending everyone to the senior surgeon.

## For judges: a 60-second tour

1. **Try it live** at [neuroroute.punar4.workers.dev](https://neuroroute.punar4.workers.dev) (free hosting: the first load after a quiet spell takes about a minute; the hosted version uses the lightweight embedder to fit in 512 MB), or **watch** the [demo video](https://youtu.be/tJ1UqWVmnC8).
2. **Check the requirements** in the two tables below: every decision and every expected output from SNH-AI-02, with where it lives in the code.
3. **See the evidence** in [Results](#results-49-held-out-requests-budget-05): a held-out benchmark against fixed pipelines, with honest limits.
4. **Run it yourself with no API keys** (simulated models, about a minute):
   ```bash
   git clone https://github.com/punar4/neuroroute && cd neuroroute
   python -m pip install -r requirements-dev.txt && python -m pytest -q && python -m uvicorn neuroroute.api:app --port 8000
   ```
   Then open http://localhost:8000.

## At a glance

| | |
| --- | --- |
| **93.9%** accuracy on 49 held-out requests | vs **73.5%** for always using the large model |
| **67% lower cost** than always-large | 95% bootstrap interval: 57% to 78% |
| **1.4 ms** to decide each route | before any model call |
| **0 model calls** for repeated questions | semantic cache |
| **81 tests**, Docker, CI | runs fully offline in mock mode |

## What it decides, for every request

The problem statement asks a system to decide seven things per input. NeuroRoute decides all seven:

| Decision | How NeuroRoute makes it |
| --- | --- |
| Which model should run? | kNN over past outcomes predicts each tier's chance of success; the planner picks the best quality-per-cost tier |
| Is retrieval needed? | a `retrieve` step joins only for knowledge-base questions (top 3 passages, 6 for multi-part ones) |
| Is vision or audio needed? | `vision` and `transcribe` steps join when an image or voice note is attached |
| Should a tool run? | a Python arithmetic check recomputes the maths in an answer |
| Should another model verify? | high-risk requests get a checker from a different model family |
| How much budget to spend? | a budget knob sets how heavily cost is weighed (λ) |
| When to stop? | a calibrated confidence bar: stop, escalate a tier, or abstain honestly |

## Expected output from SNH-AI-02, point by point

| The problem asks teams to demonstrate | Where it is in NeuroRoute |
| --- | --- |
| At least 3 computational components/models | 3 model tiers (gpt-oss-20b, gpt-oss-120b, Hermes 4 405B), plus a vision model, a cross-family verifier, speech-to-text, embeddings and a Python tool (`config/models.yaml`) |
| Dynamic routing | per-request estimator and graph planner (`neuroroute/estimator.py`, `neuroroute/planner.py`) |
| Confidence estimation | 7 signals, isotonic calibration, conformal thresholds (`neuroroute/confidence.py`, `neuroroute/calibrate.py`) |
| Cost/latency tracking | cost, latency and routing overhead on every response, plus the Usage tab and `/v1/stats` (`neuroroute/router.py`, `neuroroute/store.py`) |
| Automatic escalation | escalates a tier only when the expected gain is worth the cost, or abstains (`neuroroute/router.py`) |
| Measurable improvement over a fixed pipeline | vs always-large: +20 points accuracy at 67% lower cost on held-out data ([Results](#results-49-held-out-requests-budget-05)) |

<!-- RESULTS:START -->
## Results (49 held-out requests, budget 0.5)

**Against the large model:** NeuroRoute answered **93.9%** correctly versus **73.5%** for always using the large tier, at **67% lower cost** per request (95% bootstrap interval for the saving: 57% to 78%). Deciding each route took **1.4 ms** (median), before any model call.

**Against the best single model:** on this benchmark the cheapest tier (gpt-oss-20b) was also the most accurate, at 95.9%, so "always small" is the best fixed policy here and NeuroRoute does not beat it: it is 2 points less accurate and costs more ($0.18 vs $0.10 per 1K requests). The extra spend is on purpose for high-risk questions (a second model checks them) and on images and some handbook questions, where it chose the medium tier. That choice did not pay off on this data and is the first thing to tune.

**What this shows:** price and size did not predict quality. The large tier (Hermes 4 405B) cost more than 5 times as much per request as the small one and scored 22 points lower. A rule such as "hard question, biggest model" would have paid more for worse answers. NeuroRoute learned this from measured outcomes and sent 37 of 49 requests to the small model, escalating only 4%.

| System | Accuracy | Cost / 1K requests | Escalated |
| --- | ---: | ---: | ---: |
| Always small (gpt-oss-20b) | 95.9% | $0.10 | |
| Always medium (gpt-oss-120b) | 79.6% | $0.19 | |
| Always large (Hermes 4 405B) | 73.5% | $0.57 | |
| Random router | 83.0% | $0.29 | |
| Oracle (cheapest correct tier) | 95.9% | $0.10 | |
| **NeuroRoute (calibrated), budget 0.5** | **93.9%** | **$0.18** | 4% |

| Slice (NeuroRoute) | Items | Accuracy | Cost / 1K | Final tier |
| --- | ---: | ---: | ---: | --- |
| Easy chat | 13 | 92% | $0.08 | small 13 |
| Handbook (RAG) | 10 | 100% | $0.17 | small 6, medium 4 |
| Hard reasoning | 3 | 100% | $0.08 | small 3 |
| High-risk | 7 | 86% | $0.34 | small 2, medium 5 (+ verifier) |
| Receipt images | 3 | 100% | $0.80 | medium 3 |
| Maths (GSM8K) | 13 | 92% | $0.10 | small 13 |

![Cost vs accuracy](results/pareto.png)

Latency figures from this run are not reported, because most model calls were replayed from recordings. One test item failed to load, so the test set is 49, not 50.
<!-- RESULTS:END -->

---

## Why

Most AI apps send every request through one fixed path: `input -> model -> output`. A greeting then costs as much as a fraud dispute, and the fraud dispute gets no more care than the greeting. Inference is now the largest AI compute cost, so matching compute to each request is one of the highest-leverage optimizations an AI product can make.

## How it works

```mermaid
flowchart LR
    A([Request: text, image or voice]) --> B[Signals<br/>no model call]
    B --> C{Semantic<br/>cache}
    C -- hit --> Z([Answer<br/>0 model calls])
    C -- miss --> D[Complexity estimator<br/>kNN over past outcomes]
    D --> E[Graph planner<br/>model, tools, budget]
    E --> F[Executor<br/>independent steps in parallel]
    F --> G{Calibrated<br/>confidence}
    G -- clears the bar --> Y([Answer with sources])
    G -- below, budget left --> H[Escalate a tier]
    H --> F
    G -- below, no budget --> X([Honest abstain])
    Y -. user feedback .-> D
```

| Stage | What it does | File |
| --- | --- | --- |
| 1. Signals | Length, attachments, math and code patterns, risk phrases, knowledge-base similarity. No LLM call, a few ms. | `neuroroute/signals.py` |
| 2. Semantic cache | A near-duplicate of a confidently answered question is served with zero model calls. | `neuroroute/cache.py` |
| 3. Estimator | k-nearest-neighbours over past queries predicts **each tier's chance of success** from how those tiers did on similar questions, shrunk toward a class prior when evidence is thin; rule features set difficulty, risk, retrieval depth and modality. An optional small-model tie-break for uncertain cases is off by default. | `neuroroute/estimator.py` |
| 4. Graph planner | Builds a DAG of nodes (`transcribe`, `vision`, `retrieve`, `generate`, `tool`, `verify`) and a compute budget. The starting tier maximises expected quality minus λ × cost; λ comes from the user's budget knob. Also sets the reasoning effort for reasoning models. | `neuroroute/planner.py` |
| 5. Executor | Runs the DAG asynchronously; independent nodes run in parallel. Timeouts, retries with backoff, provider failover, and per-node traces streamed to the UI. | `neuroroute/executor.py`, `neuroroute/router.py` |
| 6. Confidence | Combines the cheapest valid signals (predicted success, token log-probabilities, a Python arithmetic check, self-consistency on hard maths, grounding in retrieved passages, a cross-family verifier for high-risk requests), then maps the score through a per-tier **isotonic calibration curve** so it reads as a real probability of being correct. | `neuroroute/confidence.py` |
| 7. Escalate or stop | Above the class threshold → stop. Below it with budget left → next tier. Still low with no budget → abstain honestly instead of guessing. | `neuroroute/router.py` |
| 8. Self-calibration | From measured outcomes: isotonic confidence curves, per-tier success memory, and per-risk-level thresholds chosen by **split-conformal risk control** (Clopper-Pearson), so that with 90% confidence at most 10% of accepted answers are wrong. Online, only **user feedback** (ground truth) becomes new training data: the router never labels its own answers, so its mistakes can't reinforce themselves. | `neuroroute/calibrate.py`, `neuroroute/store.py` |

### Three pathways from the problem statement

| Request | Pathway (live run) | Latency | Cost per 1K requests |
| --- | --- | ---: | ---: |
| "Hi! Are you open on Sundays?" | small model → stop | 0.8 s | $0.02 |
| "How long does a refund take for an international card payment?" | retrieve → medium model → grounding check | 0.7 s | $0.15 |
| "A card payment of 8,400 I never made, 5 days ago. My liability?" | retrieve → medium model → cross-family verifier | 3.3 s | $0.40 |
| "2,000 a month for 6 months, withdraw 3,500. What's left?" | retrieve → medium model → Python check | 1.2 s | $0.26 |

## Quickstart

```powershell
git clone https://github.com/punar4/neuroroute; cd neuroroute
python -m venv .venv; .venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements-dev.txt
copy .env.example .env                                 # add GROQ_API_KEY and GEMINI_API_KEY (free); NEBIUS_API_KEY for the large tier
python scripts/smoke_test.py                           # 4 live requests, 4 different pathways
python -m uvicorn neuroroute.api:app --port 8000       # UI at http://localhost:8000
```

No keys? It still runs: without `GROQ_API_KEY` NeuroRoute uses simulated models (mock mode), so the UI, API and tests work offline.

**Docker:** `docker build -t neuroroute . && docker run -p 7860:7860 --env-file .env neuroroute`

### Drop-in OpenAI-compatible API

```python
from openai import OpenAI
# set NEUROROUTE_API_KEY=my-key on the server first; the same value goes here
client = OpenAI(base_url="http://localhost:8000/v1", api_key="my-key")
r = client.chat.completions.create(
    model="neuroroute-auto",           # or neuroroute-eco / neuroroute-max
    messages=[{"role": "user", "content": "What's the forex markup on card payments?"}],
    extra_body={"neuroroute": {"budget": 0.4, "max_latency_ms": 3000}},
)
print(r.choices[0].message.content)
```

The response carries a `neuroroute` block (tier, confidence, escalations, cost, path) and `x-neuroroute-*` headers.

**For a public deployment:** the server is locked down by default. The web page gets a short-lived signed session token; programmatic clients use `NEUROROUTE_API_KEY`; the request log, review queue and pinned tiers need `NEUROROUTE_ADMIN_KEY`. Set `NEUROROUTE_TRUSTED_PROXY_HOPS=1` behind Render or a similar proxy, a daily spend cap with `NEUROROUTE_DAILY_BUDGET_USD`, and `NEUROROUTE_ALLOWED_HOSTS` to your domain. Every setting is listed in [`.env.example`](.env.example); the threat model and the list of fixed issues are in [`docs/SECURITY.md`](docs/SECURITY.md).

| Endpoint | Who can call it | Purpose |
| --- | --- | --- |
| `POST /v1/session` | anyone (rate-limited) | Short-lived token for the web page |
| `POST /v1/chat/completions` | API key or session | OpenAI-compatible routing |
| `POST /v1/route` | API key or session | Full result: signals, estimate, plan, trace |
| `POST /v1/route/stream` | API key or session | Server-sent events for each stage (used by the UI) |
| `POST /v1/feedback` | the request's owner, once | Mark an answer good or wrong (queued for review) |
| `GET /v1/my/requests`, `DELETE /v1/my/requests/{id}` | the owner | See or delete your own requests |
| `GET /v1/stats`, `/v1/config`, `/v1/benchmark`, `/healthz` | anyone | Totals only, no questions or internals |
| `GET /v1/recent`, `/v1/admin/reviews`, `/v1/admin/config`, `/v1/admin/spend` | admin key | Request log, feedback review, full config, spend |

## Benchmark

150 labelled requests for a support assistant of a fictional payments app (*PayNest*; the handbook in `data/handbook.md` is invented). Calibrated on 100, reported on the 50 held out.

| Slice | Items | Scoring |
| --- | --- | --- |
| Easy chat and general facts | 40 | LLM judge vs reference |
| Grade-school math (GSM8K test set) | 40 | Exact match |
| Handbook questions (RAG) | 30 | LLM judge vs reference |
| High-risk (fraud, legal, account) | 20 | LLM judge vs key points |
| Hard multi-step reasoning | 10 | Exact match |
| Receipt images | 10 | Exact match on the total |

```bash
python -m eval.build_dataset                              # data/eval.jsonl (+ GSM8K sample, receipt images)
python -m eval.run_eval --tiers                           # every item at every tier: baselines + calibration data
python -m neuroroute.calibrate --alpha 0.1 --delta 0.1    # isotonic curves, conformal thresholds, kNN memory
python -m eval.run_eval --router --split test --budgets 0.5   # NeuroRoute (reported run); default runs budgets 0.1-0.9
python -m eval.run_eval --router --split test --uncalibrated   # before calibration, for comparison
python -m eval.report                                     # results/table.md, results/pareto.png, headline
```

Every model call is recorded to `results/recordings.jsonl` and replayed on re-runs, so baselines are paid for once and free-tier limits aren't burned twice.

**Compared systems:** always-small, always-medium, always-large, a random router, NeuroRoute before and after calibration, and an oracle (the cheapest tier that was correct for each item) as the ceiling.

Headline numbers come with **95% paired bootstrap intervals** (2,000 resamples of the test items).

**Honest caveats:**
- Costs are list-price equivalents (the free tiers cost nothing).
- The LLM judge is Gemma 3 27B (Google), a different family from every tier it grades. It has not yet been checked against hand grading; numeric slices use exact match and don't depend on it.
- Gemini 3.5 Flash was the planned large tier and judge, but its free daily quota ran out during the run, so both moved to Nebius (Hermes 4 405B, Gemma 3 27B). Results may differ with other models: the ranking of tiers is a finding about these models on this data, not in general.
- Only one budget (0.5) was run on the test set; the full budget sweep and the before/after-calibration comparison are next.
- Stored answers are re-graded from their first 600 characters.
- GSM8K is public, so some models may have seen it in training; it measures relative routing, not absolute maths ability.
- The confidence-signal weights are hand-set; isotonic calibration corrects their scale but not their mix.
- 50 test items give wide intervals, and the conformal guarantee assumes future requests look like the calibration set.

## Models used

| Role | Model | Provider | List price (USD per 1M tokens, in / out) |
| --- | --- | --- | --- |
| Small tier | gpt-oss-20b | Groq | 0.075 / 0.30 |
| Medium tier | gpt-oss-120b | Groq | 0.15 / 0.60 |
| Large tier | Hermes 4 405B (Nous Research, Llama-based) | Nebius Token Factory | 1.00 / 3.00 |
| Vision + verifier (runtime) | Gemini 3.5 Flash-Lite | Google AI Studio | 0.30 / 2.50 |
| Judge (benchmark only) | Gemma 3 27B | Nebius Token Factory | 0.10 / 0.30 |
| Audio | Whisper large-v3-turbo | Groq | per hour of audio |
| Embeddings | all-MiniLM-L6-v2 (local) | sentence-transformers | free |

All configured in `config/models.yaml`; any OpenAI-compatible endpoint (vLLM, Anthropic, OpenAI) can be added as a tier.

## Design decisions and limitations

- **Cascade routing, not routing or cascading alone.** Picking a starting tier avoids paying for the small model on requests it can't solve; escalation avoids paying for the large model on requests the small one can.
- **Verification costs money on purpose.** High-risk requests can cost more than the large model alone, because they also get a verifier. That is a deliberate trade: the router spends where mistakes are expensive.
- **Abstaining is an outcome.** When no tier reaches the bar within budget, NeuroRoute says so and points to a human, instead of returning a confident wrong answer.
- **Confidence without logprobs.** Several providers don't return token probabilities for every model, so confidence falls back to the calibrated accuracy for that class and tier plus cheap checks.
- **The estimator is kNN, not a trained network, on purpose.** Recent benchmarks found tuned kNN routers match or beat complex learned routers, need far less data, and adapt instantly as examples are added.
- **Ground truth only.** The router never trains on its own confidence. A "wrong answer" from a user moves similar questions up a tier and evicts the cached answer; a "good answer" confirms the tier.
- **Few classes on purpose.** Thresholds are per risk level, not per difficulty × risk: with ~100 calibration items, finer classes would have too little evidence for the bound to mean anything (`--by-difficulty` turns them on once there's more data).
- **Routing overhead is measured.** Every result reports how long the decision itself took, before any model call, and the benchmark reports its p50.
- **Thresholds come with a stated guarantee, or not at all.** If a class has too little calibration evidence for the bound, NeuroRoute falls back to a conservative default instead of trusting a lucky streak.

## Roadmap

Learned confidence combination (logistic regression on the signals) once there are a few hundred labelled answers · shadow-mode evaluation on real traffic before any routing change goes live · speculative cascades with a self-hosted small tier (token-level deferral) · contextual bandit for online exploration · rolling recalibration from feedback and drift monitoring · submission to the RouterArena leaderboard · streaming responses · per-tenant budgets · OpenTelemetry and Prometheus metrics.

## Credits and disclosures

Ideas this builds on: RouteLLM (LMSYS), FrugalGPT (Stanford), AutoMix (NeurIPS 2024), cascade routing (ETH Zurich, ICML 2025), Adaptive-RAG (NAACL 2024), "When Simple kNN Beats Complex Learned Routers" (2025) and kNN past-performance routing (EACL 2026), calibrated cascade routing with isotonic regression (UCCI, 2026), conformal LLM routing (ACL 2026), certainty-guided and conformal early stopping, vLLM Semantic Router, NVIDIA NeMo Switchyard. No code from these projects is included.

Third-party services and data: Groq, Nebius Token Factory, Google AI Studio, Hugging Face (GSM8K, all-MiniLM-L6-v2), FastAPI, NumPy, Matplotlib, Pillow, Overpass font (via jsDelivr).

AI coding assistants helped write parts of this code; every component is documented in `docs/CODE_TOUR.md` and I can explain all of it.

## License

MIT