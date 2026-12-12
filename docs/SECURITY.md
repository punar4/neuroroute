# Security

In simple words: NeuroRoute is a public web page that spends real money on AI models for each question. This page says who might attack it, what they would go after, what stops them, and what is still open.

## Reporting a problem

Please don't open a public issue for a security bug. Use GitHub's private vulnerability reporting on this repository (Security tab → "Report a vulnerability"). You'll get a reply within 72 hours. A fix or a plan follows within 14 days for anything that leaks data or spends money, and within 30 days for anything else. Please give us 90 days before you publish details. Testing against your own local copy is welcome; please don't load-test or scrape the hosted demo.

## What we protect

| Asset | Why it matters |
| --- | --- |
| Provider API keys (Groq, Gemini, Nebius) | Stolen keys cost money and can get the accounts banned |
| Model spend | Each request costs real money; free tiers have hard daily quotas |
| Users' questions | People type personal details into chat boxes even when told not to |
| The router's learned state (kNN memory, calibration) | Poisoned feedback makes the router pick wrong models for everyone |
| Availability | One slow or huge request shouldn't take the free instance down |

## Who might attack it

- **A curious visitor** clicks around, reads the network tab and tries other people's request IDs.
- **A freeloader** scripts the endpoints to get free model calls.
- **A vandal** floods feedback to break routing, or sends inputs built to crash or hang the server.
- **A prompt injector** hides instructions in a question or an image to make the verifier pass a bad answer, or to get a bad answer cached for everyone.

Out of scope: the model providers themselves, Render's infrastructure, and an attacker who already has the admin key or shell access.

## Trust boundaries

```
browser / API client ──(untrusted JSON, images, audio)──▶ FastAPI guard middleware
   └─ size limit, Host check, security headers, auth (session | API key | admin)
        ▶ router (rate limit, spend cap, schema checks)
             ▶ model providers (outbound HTTPS, keys only on the server)
             ▶ SQLite request log (owner-scoped, retention-limited)
```

Everything a user sends, including the model's own output that is fed back into the verifier, is treated as untrusted text.

## Findings and fixes

Each finding has at least one test in `tests/test_security.py` named after its ID.

| ID | Finding | Severity | Fix |
| --- | --- | --- | --- |
| S1 | `/v1/recent` showed every visitor's questions and answers to anyone | High | Request log is admin-only. Visitors see only their own requests (`/v1/my/requests`), keyed to a hashed session ID. `/v1/stats` returns totals only. |
| S2 | Anyone could vote on any request, many times, and votes trained the router at once (data poisoning, OWASP LLM04) | High | Votes need the request's owner, one per request, rate-limited. Votes wait in an admin review queue and are learned from only after approval. Online learning is off by default. `NEUROROUTE_FEEDBACK=0` turns feedback off. |
| S3 | The streaming endpoint had no authentication, so anyone could spend the credits | High | Every endpoint that calls a model needs an HMAC-signed session token (1 hour), an API key, or the admin key. |
| S4 | Rate limits trusted a client-set `X-Forwarded-For`, and the limiter's memory grew without bound | High | Forwarded addresses are read only behind a set number of trusted proxies, from the right. The limiter keeps at most 10,000 keys (LRU). Redis is supported for several instances. |
| S5 | No spend ceiling (OWASP LLM10, unbounded consumption) | High | Daily caps for the whole service and per caller. Below 20% of the daily budget, routing drops to cheap tiers without escalation. |
| S6 | Provider error text, which can echo headers or prompts, reached clients in errors and traces | Medium | Clients get an error code and a reference ID only. Full details go to the server log. Validation errors never echo what was sent. |
| S7 | The arithmetic checker could be made to compute huge powers and hang a worker | High | Limits on expression length, node count, depth, exponent and size, checked before computing. Runs in a thread with a 0.5 s timeout. |
| S8 | Anyone could pin the most expensive tier with `force_tier` | Medium | `force_tier` and `no_escalation` need the admin key. |
| S9 | Prompt injection could make the verifier pass a bad answer, which was then cached for everyone (OWASP LLM01) | High | Untrusted text goes inside tags with forged closing tags removed. Prompts tell models to ignore instructions inside the tags. Known injection phrasing caps the verifier score at 0.5. Answers are never cached when injection is suspected, a tool check failed, the verifier score is low, or grounding is weak. |
| S10 | Malformed OpenAI-style requests caused 500 errors | Medium | Strict Pydantic models for the chat endpoint: unknown roles, bad parts and out-of-range options return 422. |
| S11 | Large bodies were read fully before any check. Attachments were only checked by their declared type, and remote URLs were accepted (SSRF risk) | Medium | 8 MB body limit before reading (413; 411 when no length is given). Only base64 data URLs for PNG, JPEG, WebP, GIF and common audio types, at most 2 files of 3 MB each. Strict base64 decoding, and the file's first bytes must match its type. |
| S12 | Questions were kept forever with no way to delete them | Medium | 7-day retention with automatic purge. Owners can delete their requests. `NEUROROUTE_STORE_QUERIES=0` stores a hash instead of the text. A privacy note sits under the input box. |
| S13 | `/healthz` and `/v1/config` exposed model IDs, thresholds and internals | Low | Public endpoints return display fields only. Full config is admin-only. |
| S14 | Closing the browser didn't stop the work, so models kept running and billing | Medium | The route task is cancelled when the client disconnects. |
| S15 | Limits lived in one process's memory | Low | Redis backend for rate limits and spend caps (`NEUROROUTE_REDIS_URL`). The semantic cache is still per instance (see open items). |
| S16 | No written threat model | Low | This document. |
| S17 | API keys were compared with `==` (timing side channel) | Low | `hmac.compare_digest` for every secret comparison. |
| S18 | No browser security headers | Medium | CSP with hashes for the page's inline scripts (no `unsafe-inline` for scripts), `frame-ancestors 'none'`, nosniff, no-referrer, Permissions-Policy, COOP, HSTS on HTTPS. Optional Host allow-list. |
| S19 | A backup of benchmark data was committed; `.gitignore` missed backups and runtime data | Low | Backup removed; `*.bak` and the SQLite log ignored. CI fails if a `.env`, backup or database file is committed. |
| S20 | No automated dependency or code scanning | Medium | CI runs ruff (including bandit-style rules), bandit and pip-audit on every push. Dependabot opens weekly update PRs for pip, Actions and Docker. `starlette>=1.0.1` is pinned against CVE-2026-48710 ("BadHost"). |
| B1 | The answer prompt told every tier to refuse when no help-centre context matched, so general questions got "I don't know" | High (quality) | The refusal rule is added only when context is attached, and only for policy questions. The published benchmark numbers must be re-run after this fix. |

## OWASP Top 10 for LLM applications (2025)

| Risk | Where it applies | What we do |
| --- | --- | --- |
| LLM01 Prompt injection | Questions, images, model output passed to the verifier | S9 |
| LLM02 Sensitive information disclosure | Request log, error messages | S1, S6, S12, S13 |
| LLM03 Supply chain | Python dependencies, model providers | S20; providers are called over HTTPS with keys held server-side; no Chinese-hosted or unvetted model endpoints |
| LLM04 Data and model poisoning | Feedback that trains the router | S2 |
| LLM05 Improper output handling | Model answers shown in the page | The page escapes all model text before inserting it; CSP blocks injected scripts (S18) |
| LLM06 Excessive agency | Tools | The only tool is a bounded arithmetic checker with no I/O (S7) |
| LLM07 System prompt leakage | Prompts | Prompts hold no secrets; they are in the public repo |
| LLM08 Vector and embedding weaknesses | Semantic cache | Cache keys include the numbers in the question; poisoned or low-confidence answers are not cached (S9) |
| LLM09 Misinformation | Wrong answers | Calibrated confidence, verifier, escalation, and abstaining when unsure |
| LLM10 Unbounded consumption | Every model call | S3, S4, S5, S7, S11, S14 |

## STRIDE summary

| Threat | Example | Covered by |
| --- | --- | --- |
| Spoofing | Faking another user's session or IP | Signed sessions, trusted-proxy rule (S3, S4) |
| Tampering | Poisoning feedback or the cache | S2, S9 |
| Repudiation | No record of admin review decisions | Review state is stored per request; admin actions are logged |
| Information disclosure | Reading others' questions, internals, errors | S1, S6, S12, S13 |
| Denial of service | Huge inputs, hanging math, floods | S4, S5, S7, S11, S14 |
| Elevation of privilege | Using admin-only options | S8, admin key compared in constant time |

## Still open

- The semantic cache is per instance and in memory; a shared cache needs tenant scoping before it moves to Redis.
- Session tokens are bearer tokens. Anyone who copies one from a user's browser can use it until it expires (1 hour).
- Injection detection uses phrase patterns, which a determined attacker can get around. The verifier cap and no-cache rule limit the damage, but don't remove it.
- Admin access is one shared key. Per-person admin accounts with audit logs come with the hosted product.
- The demo SQLite file lives on Render's disk, which is wiped on redeploy. A managed database with encryption at rest comes with the hosted product.

## Deployment checklist

1. Set `NEUROROUTE_ADMIN_KEY` and `NEUROROUTE_SESSION_SECRET` to long random values.
2. Set `NEUROROUTE_TRUSTED_PROXY_HOPS=1` on Render (0 when nothing sits in front of the app).
3. Set `NEUROROUTE_ALLOWED_HOSTS` to your domain and `NEUROROUTE_DAILY_BUDGET_USD` to what you can afford.
4. Leave `NEUROROUTE_ONLINE_LEARNING=0`; approve feedback from `/v1/admin/reviews`.
5. Keep provider keys only in the host's secret settings, never in the repo.
