# Code tour

How one request travels through NeuroRoute, file by file.

## The life of one request

1. **`api.py`** receives `POST /v1/route/stream` (the UI) or `POST /v1/chat/completions` (any OpenAI client) and calls `Router.route()`.
2. **`signals.py`** reads the raw text in a few milliseconds: how long it is, whether there's an image or audio, whether it looks like arithmetic or code, and which risk phrases appear ("fraud", "never made", "liability"...). Word boundaries matter: "fir" must not match "first".
3. **`router.py`** embeds the query (`embeddings.py`) and measures how close it is to the handbook (`rag.py`). That similarity is a signal too.
4. **`cache.py`** checks for a near-identical question answered confidently before. A hit returns immediately with zero model calls.
5. **`estimator.py`** finds the 5 most similar past queries in its memory. Each one records which tiers answered it correctly. The similarity-weighted share of neighbours each tier got right is that tier's predicted success (`knn_success`). A difficulty score (neighbours' tier mixed 60/40 with rule features) picks the class prior, and `Planner.p_success` blends the two: lots of close neighbours → trust them; few or distant → lean on the prior. Optionally (off by default), a tiny model votes EASY/MODERATE/HARD when the neighbours disagree.
6. **`planner.py`** decides the pathway. For each tier it computes *expected utility* = chance of being right (including one escalation) minus λ × expected cost. λ comes from the budget slider: low budget, high λ, cheap tiers win. Then rules: high risk starts at tier 2 and adds a verifier; images start at tier 2; arithmetic adds a Python check; hard math adds a second sample. The output is a DAG of nodes.
7. **`executor.py`** runs the DAG. Nodes whose dependencies are finished run at the same time with `asyncio.gather` (for example retrieval and vision together). A failing node becomes an error trace; it never crashes the request.
8. **`router.py` node handlers** do the work: `_retrieve` (top-k handbook passages), `_vision` (Gemini describes the image), `_generate` (the tier's model answers with the context), `_tool` (recomputes the arithmetic), `_verify` (a different model family grades the answer).
9. **`confidence.py`** turns the evidence into one raw score: a weighted average of the predicted success, token probabilities, the tool result, sample agreement, grounding in the passages, the verifier's score, and a penalty if the answer hedges. `Calibration.calibrate_conf` then maps that raw score through the tier's isotonic curve, so the final confidence reads as a real probability of being right.
10. **Escalate or stop.** Confidence at or above the class threshold → done. Below → next tier, if budget and the escalation limit allow. If nothing reaches the bar: return the best attempt marked low-confidence, or abstain if it's below the floor.
11. **`store.py`** logs the full result to SQLite, including `routing_overhead_ms`, the time spent deciding before any model call. When a user sends feedback (`/v1/feedback`), the router learns from it: a good answer adds the query to memory at the tier used; a wrong one adds it one tier higher and removes the cached answer. The router never learns from its own confidence, which would let its mistakes reinforce themselves.

## Offline: how it learns (`calibrate.py`)

The benchmark runs every calibration item at every tier and records (confidence, correct?). From that:

- **Quality table:** measured accuracy for each difficulty × tier, smoothed toward the priors. It's the fallback when kNN evidence is thin.
- **Isotonic curves:** for each tier, a non-decreasing map from raw score to observed accuracy (pool-adjacent-violators), fitted on half of the calibration items.
- **Conformal thresholds:** on the other half, for each risk level (per difficulty too with `--by-difficulty`), the lowest bar where the Clopper-Pearson upper bound on the error rate of accepted answers is at most `alpha` (10%) with confidence `1 - delta` (90%). No bar meets it → a conservative default.
- **kNN memory:** every calibration item with its per-tier correctness.

## Providers (`providers/`)

- `openai_compat.py`: one async client for any OpenAI-compatible API. Retries 429/5xx with exponential backoff and honours `retry-after`. If an endpoint rejects `logprobs` or `reasoning_effort`, it drops the parameter, remembers that, and retries.
- `mock.py`: fake models for offline runs and tests. Bigger mock models are slower and more confident on hard-looking requests. Mock answers are not real answers.
- `recording.py`: record/replay. The same call is answered from disk on the next run.
- `registry.py`: picks live, mock or recorded clients per model.

## Eval (`eval/`)

`build_dataset.py` → `run_eval.py --tiers` → `neuroroute.calibrate` → `run_eval.py --router` → `report.py`. The judge (`judge.py`) uses exact numeric match where possible and an LLM grader otherwise.
