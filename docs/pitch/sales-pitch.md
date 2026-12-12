# A platform support assistant that can prove its answers

For internal stakeholders and prospective customers of `knowledge-base-smart-assistant`.

Labels: **FACT** is verifiable in this repository by reading code or running a command; **ASSUMPTION** is a number or condition specific to your organisation, to be filled in by the buyer. No measured business result is claimed here.

## 1. One-line pitch and executive summary

**One-line pitch:** a support assistant for a multi-tenant PaaS that answers only from platform documentation, validates every citation in code, refuses when evidence is missing, and drafts Jira replies a human must confirm before posting.

**Executive summary.** Support engineers re-derive answers that already exist in documentation, charts, CRDs and error tables, then retype them into tickets. This product puts that material behind a hybrid retrieval index and a pipeline where trust is enforced by code rather than prompt wording: every conclusion carries a numbered citation checked against the material actually supplied, out-of-range citations are stripped, and insufficient evidence produces an explicit refusal. The same pipeline reads open Jira tickets, drafts replies behind a quality gate, and waits for explicit confirmation; a runtime switch disables the integration instantly. The repository ships 315 offline tests, a fixture self-check, a 45-item golden set and an evaluation path needing no model credentials.

## 2. The problem

**ASSUMPTION (your baseline):** engineers lose time to these four things; the size of each loss must be measured on your side.

- Re-deriving answers that already exist in a released document or schema file.
- Translating a vague report ("it does not serve traffic") into a diagnosable question.
- Answering the same class of ticket until a default or a document changes.
- Answering from memory, so nothing is written down, plus the waiting.

A generic chatbot makes this worse.

| Property of platform support | Generic chatbot | Consequence |
|---|---|---|
| Values are exact strings | Invents plausible fields and limits | Tenant ships a broken manifest |
| Claims need a source | Prose with no traceable origin | Nobody can check it, so nobody uses it |
| The platform has versions | Mixes v1 with current material | A support-induced outage |
| Documents are attacker-writable | Treats document text as instructions | Behaviour can be steered, and is not auditable |

**FACT (drift in the shipped corpus):** the v1 page uses `resources.cpu` and `healthPath`, while the chart schema and CRD use `resources.requests.cpu`, `resources.requests.memory` and `deploy.readinessProbe.path`; this is asserted in `testdata/golden/expectations.yaml`. An assistant answering from a blended index hands the tenant the v1 field name.

## 3. The insight: trust is an engineering property, not a prompt property

Asking a model to "never invent and always cite" is a request, not a guarantee. These properties are enforced after the model runs:

1. **Citations are validated, not requested.** The answerer builds a numbered material list and drops any `[n]` not referring to a supplied number, reporting what it dropped (`support_assistant/answer.py`).
2. **Refusal is first-class.** With no usable material the model is not called; the refusal names what is missing.
3. **Writes carry a gate.** A ticket reply is irreversible, so it must pass a quality gate and a human confirmation.
4. **Capability is probed, not assumed.** Whether the gateway offers embeddings or a reranker is unknown, so it is probed at runtime and each missing capability maps to a defined degradation.

## 4. The solution

| Surface | What the user gets | Entry points |
|---|---|---|
| Ask | An answer with numbered citations, or an explicit refusal | "Ask with citations" tab, `POST /v1/ask` |
| Search | Ranked passages with scores and deprecation badges, no model needed | "Search only" tab, `POST /v1/search` |
| Ticket triage | Draft replies with a 0-1 confidence score, per-factor breakdown and blockers listed; posted only after confirmation | "Tickets (Jira)" tab, `python scripts/jira.py` |

**How it works in one screen.**

1. **Ingest with gates.** Files are parsed and gated before indexing: a credential match rejects the whole file (zero chunks); hidden elements are removed and instruction-like paragraphs quarantined; chunks carry deprecation signals, identifiers and fidelity.
2. **Index.** The shipped corpus yields 155 chunks across 23 documents, with a snapshot date and per-chunk path, title, version, deprecation flag and identifiers.
3. **Recall.** Four paths run together (exact identifiers, keyword IDF, character trigrams, optional embeddings) and fuse by weighted reciprocal rank; the identifier path is doubled for identifier queries, trigrams halved.
4. **Rerank in three tiers.** A cross-encoder (L1) if available, else one LLM listwise call (L2), else a deterministic six-term score (L3). L1 failure goes straight to L3, so a slow endpoint cannot spike latency.
5. **Assemble context.** Sections are merged, no document contributes more than three chunks, near-duplicates are dropped, and a hard budget applies.
6. **Answer and validate.** The model must answer only from supplied material and cite; code strips out-of-range citations and flags uncited answers.
7. **For tickets:** the same pipeline produces a draft, the gate attaches blockers, and only explicit confirmation writes a Jira comment.

## 5. Differentiation

| Capability | This system | Generic RAG chatbot | Wiki search | Human-only triage |
|---|---|---|---|---|
| Grounding | Prompt forbids invented values; code drops citations never supplied | Prompt request only | Pages returned, user interprets | As good as memory that day |
| Provenance | Numbered citations bound to path, title, version, deprecation | Links, often missing | Page level only | Verbal, unrecorded |
| Version awareness | Six ingest signals, ranking penalty, API filters, badges | Blind | Whatever the page says | Engineer dependent |
| Injection resistance | Ingest quarantine, no tool permissions, output validation | Usually none | Not applicable | Not applicable |
| Human gate on writes | Auto-send off, `{"confirm": true}` required, 409 on repeat | Posts directly | Not applicable | The human is the gate |
| Answer confidence | Every draft carries a 0-1 score with a five-factor breakdown and a plain-language reason; auto-send needs both a clean gate and a score above the threshold | None, or a self-rating the model produces about itself | None | Confidence is unrecorded |
| Auditability | Query, tenant, tier, vector state, timings, candidates, returned ids, feedback tags | Request logs at best | Search analytics | None |
| Offline testability | 315 tests against fake gateways, no credentials | Needs live calls | Metric-free | Not testable |
| Footprint | Stdlib HTTP server, single-file UI, JSON storage, optional PostgreSQL; only mandatory third-party import is PyYAML | Framework, vector database, orchestration library | Existing stack | Existing stack |

Every extra runtime component is a vulnerability surface and an upgrade obligation; this runs as one process with one config file.

## 6. Proof, not adjectives

**Test suite (executed).** `python -m unittest discover -s tests` reports:

```
Ran 315 tests in 21.2s
OK (skipped=2)
```

Both skips are environment-dependent. Real HTTP fake gateways stand in for the LLM and Jira, so retrieval, all three rerank tiers, the API contract and the ticket flow run with no credentials and no network.

**Fixture self-check (executed).** `python testdata/tools/check_fixtures.py` runs 32 checks (the tool prints its own tally) and exits 0. It asserts that the injection strings, hidden text, fake credentials and broken links the expectations refer to are actually present, so an invalidated assertion cannot stay green, and that the 10 error codes match across documentation, code and README.

**Golden set.** 45 items in `testdata/golden/golden-set.yaml`, 6 of them refusal cases the knowledge base genuinely does not cover. `expectations.yaml` adds deterministic assertions needing no model: file states, deprecation signals, secret rejection, injection quarantine, identifier recall, version filtering, ordering.

**Evaluation baseline (executed).** `python scripts/eval.py` reports `hit@5 1.000`, `recall@5 0.987`, `MRR 1.000`, deprecated-above-expected `0.000` over 39 scored items. With `--with-model` it adds citation coverage `1.000`, refusal accuracy `0.833`, over-refusal `0.000`, `must_contain 0.846`. The same script gates CI via `--fail-under-hit`.

**The limitation, stated rather than hidden.** Those questions were written against this 23-document corpus, so `hit@5 = 1.000` proves the pipeline does not bury a known answer - it does not prove real user phrasing is recallable. Rebuilding the golden set from real closed tickets is the next evaluation task, and it is the first data we ask a buyer for.

**Observed retrieval (executed).** `python scripts/ask.py "ERR_DEPLOY_3308 troubleshooting" --top 3 --show-breakdown` reports tier `L3`, 155 candidates, `vectors: no_index`, and the identifier term at its full 0.800 weight, with the two documents containing that code ranked first. This is the query pure vector search loses.

### 6.1 Safety mechanics

| Mechanism | What it does |
|---|---|
| Citation stripping | Unknown `[n]` is deleted and reported in `invalid_citations` |
| Refusal path | No candidates means no model call; the refusal names missing information |
| Uncited flag | An answer whose citations were all dropped is marked and blocks ticket drafts |
| Secret gate | A credential pattern rejects the whole file; no chunk is produced |
| Quarantine | Instruction-like blocks and hidden text removed; the rest still indexes |
| Tenant header rule | Tenant read only from `X-Tenant-Id`; body `tenant_id` ignored; malformed header is 400 |
| Input caps | Body 32 KB, query 2000 chars, `top_k` 1..30, JSON content type required |
| Error hygiene | Uniform error shape, no stack trace; no key echoed |
| Ticket gate | `no_evidence`, `no_llm`, `refused:<reason>`, `uncited`, `few_citations`, `deprecated_top`, `no_project_allowlist`, `project_not_allowed`, `too_long` |
| Confirmation gate | Needs `{"confirm": true}`; only drafts; repeat returns 409 |
| Kill switch | Off means sync, read, confirm and reject return 503 `jira_disabled` |
| Failure semantics | A failed post keeps the draft in `draft` with the error recorded |
| Write scope | Comments and an optional label only; status, assignee, priority untouched |

## 7. Five-minute demo script

Prerequisite: Python 3.12 and `pip install pyyaml`. No key, no Jira account and no network are needed for steps 1 to 6.

**Step 1 - the suite.**

```
python -m unittest discover -s tests
```

*Notice:* 315 tests, two environment skips, no credentials: "runs offline" is demonstrated, not described.

**Step 2 - build the index.**

```
python scripts/build_index.py
```

*Notice:* document count, chunk total, snapshot date, then per-state counts (`indexed`, `deprecated`, `rejected`, `needs_review`). Gate outcomes appear in a normal build.

**Step 3 - an error code.**

```
python scripts/ask.py "ERR_DEPLOY_3308 troubleshooting" --top 3 --show-breakdown
```

*Notice:* tier, candidate count and vector state on the header line, then the per-hit breakdown, where the `identifier` term ranks the right document first. With no key the tool stops after retrieval.

**Step 4 - a configuration field.**

```
python scripts/ask.py "network.egress.allow" --search-only --top 5
```

*Notice:* field names are treated as identifiers, not vague phrases. This is the highest-frequency platform question.

**Step 5 - UI and API.**

```
python scripts/serve.py --search-only
```

Open `http://127.0.0.1:8080/`: one HTML file, three tabs, "Ask with citations", "Search only", "Tickets (Jira)".

```
curl.exe -s http://127.0.0.1:8080/healthz
curl.exe -s -X POST http://127.0.0.1:8080/v1/search -H "Content-Type: application/json" -H "X-Tenant-Id: demo" -d '{"query":"ERR_NET_4150","top_k":3}'
```

*Notice:* `/healthz` never echoes key material; in `--search-only` mode `/v1/ask` returns 503 `model_unavailable` rather than an empty answer.

**Step 6 - the tenant rule.** Repeat the search with `"tenant_id": "someone-else"` in the body, then send the header with illegal characters.

*Notice:* the body value is ignored and the malformed header returns 400 `invalid_tenant`. The tenant is not a client-supplied fact.

**Step 7 - tickets with the gate on.**

```
python scripts/jira.py on
python scripts/jira.py sync --limit 5
python scripts/jira.py list
python scripts/jira.py show <draft_id>
python scripts/jira.py confirm <draft_id>
python scripts/jira.py reject <draft_id> --reason handled-manually
```

*Notice:* `sync` prints scanned, created, skipped and sent counts; `list` names each draft's blockers; `confirm` is the only command that speaks to Jira.

*Honest prerequisite:* these need `jira.base_url` and a token; without them the command prints configuration instructions and exits non-zero. The gate is demonstrated offline by the suite, which drives the same service against a fake Jira gateway.

**Step 8 - the kill switch.**

```
python scripts/jira.py off
```

*Notice:* every ticket endpoint returns 503 `jira_disabled` immediately, no restart, no config edit, and the state survives a restart.

## 8. Value model and ROI

Nothing here is a measured result. It is arithmetic for your own numbers, plus what the system records so that arithmetic is possible.

| # | Driver | Formula | Inputs you supply (ASSUMPTION) | Recorded today (FACT) |
|---|---|---|---|---|
| 1 | Tickets deflected | `H = T_m * d * h / 60` engineer-hours per month | `T_m` tickets/month, `d` deflection share, `h` mean handle minutes | Search requests with tier, audit rows, feedback 1 / -1 with reason tags |
| 2 | Blocked tenant time | `W = T_b * (R_now - R_new) * c` | `T_b` blocking tickets/month, response hours before and after, loaded hourly cost | Timestamped requests; first response comes from your ticket system |
| 3 | Onboarding ramp | `Ramp = N_q * (D_now - D_new) * c_day` | New engineers per quarter, days to first deploy before and after, daily cost | Nothing directly; deploy telemetry |
| 4 | Documentation gaps | `Gap = G_m * p_fix * h / 60` | Genuine gaps logged/month, share fixed, minutes per avoided repeat | Zero-result queries, feedback tagged `not_found` |
| 5 | Cost per answer | `C = calls * (Tok_in/1e6 * P_in + Tok_out/1e6 * P_out)` | Your gateway price per million tokens | 6000-char context, 900-token output cap, one generation call; retrieval and L3 rerank call no model |
| 6 | Engineering cost | `E = FTE_months * c_month` | Staffing and cost rate | One service, one config, no extra infrastructure |

The system measures behaviour, not business outcomes, so drivers 1 to 4 need your before-and-after baseline. Driver 5 is bounded by constants in `settings.py`, so one answer cannot quietly become a 100k-token request. The cheapest phase needs no model budget: search-only mode answers which document covers a topic with no generation call.

## 9. Adoption path

| Phase | Scope | What it needs | Gate to the next phase |
|---|---|---|---|
| 1. Search only, no key | Ingest a real documentation set, serve search, no generation | Repositories, a corpus owner, a rebuild cadence; no model credentials | 20 real questions spot-checked with the support lead: right document in top results, deprecated pages marked |
| 2. Grounded answers | Chat endpoint enabled, cited answers with the refusal path live | OpenAI-compatible endpoint and key; a golden set from closed tickets | Citation accuracy and refusal correctness sampled; refusal rate not climbing |
| 3. Ticket drafts, gate on | `jira.enabled` on, `auto_send` off, empty allowlist, one project | Jira URL and token, one project, a named reviewer | A defined number of drafts reviewed, zero unreviewed posts, acceptable blocker mix |

Phase 1 is model-free: it removes the two objections that stall most pilots, model cost and sending internal documentation out, and a bad index shows immediately.

## 10. Risks, objections and honest answers

**"It will still hallucinate."** Partly true: a cited sentence can still be wrong. What the code guarantees is that an answer cannot cite unsupplied material, that uncited answers are flagged, and that an evidence-free draft cannot leave the system. A wrong-but-cited answer points at a specific chunk, which is the difference between a fixable bug and an unfindable one.

**"Our documentation is already stale."** Then the first valuable output is the gap list. Deprecation is detected from six ingest signals and reflected in ranking, badges and the ticket gate. One limitation: freshness in the deterministic ranker is measured against the index snapshot date, not the wall clock, so a never-rebuilt index decays nothing; rebuild cadence needs an owner.

**"Permissions and tenant isolation."** The shipped build reads the tenant from `X-Tenant-Id` and ignores tenant fields in the body, so correctness depends on the gateway stripping client-supplied headers. Row-level security is specified in the design documents but is not yet in `support_assistant/store/schema.sql`. Do not expose this to multiple tenants until both exist.

**"Writing to Jira is dangerous."** It is, which is why it is off by default and auto-send needs four independent conditions. Manual sending needs explicit confirmation, applies only to drafts, cannot repeat, never changes ticket status, and a failed post keeps the draft.

**"Vendor lock-in."** The client speaks the OpenAI-compatible chat API over the standard library, so changing model or gateway is a config change. Embeddings are optional; the third rerank tier needs no model.

**"What does it cost to run?"** One generation call per answer, bounded by a 6000-character context and 900 output tokens. Retrieval, fusion and L3 reranking are free; L2 adds one call.

**"What breaks at scale?"** One process with a thread per request, the index in memory, JSON storage by default, and a JSONL draft queue with an in-process lock, meaning one writer. That fits a pilot, not a fleet. A PostgreSQL store and schema exist; a durable queue and a partitioned index do not.

## 11. The ask

**Platform owner:** approve a phase-1 pilot on a named subset of repositories with no model credentials, and name the owner of the rebuild cadence. Success is the right document in the top results for 20 real questions.

**Support lead:** give read access to the documentation support actually uses, plus 50 closed tickets with resolutions, so the golden set is built from real language. Then review the first drafts and say which blockers are noise.

**Security reviewer:** decide whether the gateway may receive documentation excerpts, whether embeddings and rerank endpoints exist (this changes performance, not architecture), and whether the tenant header will be gateway-written. Also confirm audit-trail retention.

One decision deserves to be stated aloud: we are not asking to auto-reply to customers. We are asking to draft, with a human gate on by default and a switch that turns it all off.

## 12. Appendix: technical FAQ

**Why not just use a bigger context window?** Because the failure is retrieval, not capacity: a larger window cannot find a document that was never selected, and it dilutes citations, since the validator only accepts numbers placed in the material. It also costs more on the highest-frequency questions: error codes and field names.

**Why hybrid retrieval instead of vectors alone?** Platform questions are dominated by exact tokens such as `ERR_DEPLOY_3308`, `resources.requests.cpu` or `scan.blockOn`, which are near-random in semantic space and rank poorly in embeddings. The system fuses identifier, keyword, trigram and optional vector recall, doubles the identifier weight for identifier queries and halves trigrams. Removing identifier recall is the change that would hurt most.

**Why three reranking tiers?** Because gateway capabilities are not guaranteed. L1 is fast and cheap, L2 works with chat only but adds latency, L3 is deterministic, explainable and needs no model. Degradation goes L1 to L3, never L1 to L2, so a slow endpoint cannot spike first-token latency. The deprecation penalty is not a tuned constant: a code-asserted invariant stops a deprecated document matching an identifier exactly from outranking the current one.

**What if the gateway has no `/embeddings` endpoint?** Nothing breaks. Embeddings are off by default; with no vector index, retrieval runs three lexical paths and reports `no_index` in stats and `/healthz`. If an index exists but the model or dimension does not match, the system refuses the vectors and falls back to lexical rather than returning plausible-looking noise. Enabling them later is a config change plus one indexing script run.
