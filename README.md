# NeuroRoute

**A self-optimizing AI inference router. Every request gets its own computational pathway: which model runs, whether to retrieve, whether to look at an image, whether to call a tool, whether a second model should check the answer, how much compute to spend, and when to stop.**

*In simple words: NeuroRoute is a smart dispatcher for AI. Easy questions go to a small, fast, cheap model; hard or risky ones get a bigger model plus a second opinion, the way a hospital triages patients instead of sending everyone to the senior surgeon.*

Built for SNH'26 (SpectoV National Hackathon), AI track, problem **02SNH-AI-02 NeuroRoute: Self-Optimizing AI Inference Architecture**.

> **Results:** run the benchmark (below) and paste `results/table.md` and `results/pareto.png` here. The headline sentence is printed by `python -m eval.report`.

<!-- RESULTS:START -->
_Benchmark results go here._
<!-- RESULTS:END -->

---

## Why

Most AI apps send every request through one fixed path: `input -> model -> output`. A greeting then costs as much as a fraud dispute, and the fraud dispute gets no more care than the greeting. Inference is now the largest AI compute cost, so matching compute to each request is one of the highest-leverage optimizations an AI product can make.

## How it works

```
request ─► signals ─► semantic cache ─► estimator ─► graph planner ─► executor ─► confidence check ─┬─► answer
                         (hit = 0 calls)   (kNN + rules)  (DAG + budget)   (parallel)                 │
                                                                                                      └─► escalate to the next tier, or abstain
                         ▲                                                                            │
                         └───────────── self-calibration: logged outcomes retune thresholds ◄─────────┘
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

| Request | Pathway |
| --- | --- |
| "Hi! Are you open on Sundays?" | small model → stop |
| "How long does an international refund take?" | retrieve → small/medium model → grounding check |
| "A payment I never made, 5 days ago. What's my liability?" | retrieve → medium model → verifier → escalate to large if they disagree |

## Quickstart

```powershell
git clone https://github.com/<you>/neuroroute; cd neuroroute
python -m venv .venv; .venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
copy .env.example .env                                 # add GROQ_API_KEY and GEMINI_API_KEY (both free)
python scripts/smoke_test.py                           # 4 live requests, 4 different pathways
uvicorn neuroroute.api:app --port 8000                 # UI at http://localhost:8000
```

No keys? It still runs: without `GROQ_API_KEY` NeuroRoute uses simulated models (mock mode), so the UI, API and tests work offline.

**Docker:** `docker build -t neuroroute . && docker run -p 7860:7860 --env-file .env neuroroute`

### Drop-in OpenAI-compatible API

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
r = client.chat.completions.create(
    model="neuroroute-auto",           # or neuroroute-eco / neuroroute-max
    messages=[{"role": "user", "content": "What's the forex markup on card payments?"}],
    extra_body={"neuroroute": {"budget": 0.4, "max_latency_ms": 3000}},
)
print(r.choices[0].message.content)
```

The response carries a `neuroroute` block (tier, confidence, escalations, cost, path) and `x-neuroroute-*` headers.

**For a public deployment:** set `NEUROROUTE_API_KEY` to require a key on the programmatic endpoints, and `NEUROROUTE_RATE_LIMIT` (requests per minute per IP, default 30) to protect your free-tier quota. Inputs are capped at 8,000 characters and 4 attachments of about 5 MB each.

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI-compatible routing |
| `POST /v1/route` | Full result: signals, estimate, plan, trace |
| `POST /v1/route/stream` | Server-sent events for each stage (used by the UI) |
| `POST /v1/feedback` | Mark an answer good or wrong |
| `GET /v1/stats`, `/v1/recent`, `/v1/benchmark`, `/healthz` | Monitoring |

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
python -m eval.run_eval --router --split test             # NeuroRoute at budgets 0.1-0.9
python -m eval.run_eval --router --split test --uncalibrated   # before calibration, for comparison
python -m eval.report                                     # results/table.md, results/pareto.png, headline
```

Every model call is recorded to `results/recordings.jsonl` and replayed on re-runs, so baselines are paid for once and free-tier limits aren't burned twice.

**Compared systems:** always-small, always-medium, always-large, a random router, NeuroRoute before and after calibration, and an oracle (the cheapest tier that was correct for each item) as the ceiling.

Headline numbers come with **95% paired bootstrap intervals** (2,000 resamples of the test items).

**Honest caveats:**
- Costs are list-price equivalents (the free tiers cost nothing).
- The LLM judge (Gemini 3.5 Flash) is the same model as the large tier and the same family as the verifier, so it may favour the large tier's answers (which, if anything, flatters the always-large baseline) and answers the verifier liked. Numeric slices use exact match and are immune; for the rest, spot-check a sample by hand and report agreement.
- GSM8K is public, so some models may have seen it in training; it measures relative routing, not absolute maths ability.
- The confidence-signal weights are hand-set; isotonic calibration corrects their scale but not their mix.
- 50 test items give wide intervals, and the conformal guarantee assumes future requests look like the calibration set.

## Models used

| Role | Model | Provider | List price (USD per 1M tokens, in / out) |
| --- | --- | --- | --- |
| Small tier | gpt-oss-20b | Groq | 0.075 / 0.30 |
| Medium tier | gpt-oss-120b | Groq | 0.15 / 0.60 |
| Large tier | Gemini 3.5 Flash | Google AI Studio | 1.50 / 9.00 |
| Vision + verifier (runtime) | Gemini 3.5 Flash-Lite | Google AI Studio | 0.30 / 2.50 |
| Judge (benchmark only) | Gemini 3.5 Flash | Google AI Studio | 1.50 / 9.00 |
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

Third-party services and data: Groq, Google AI Studio, Hugging Face (GSM8K, all-MiniLM-L6-v2), FastAPI, NumPy, Matplotlib, Pillow, Overpass font (via jsDelivr).

AI coding assistants helped write parts of this code; every component is documented in `docs/CODE_TOUR.md` and I can explain all of it.

## License

MIT