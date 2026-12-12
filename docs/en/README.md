# knowledge-base-smart-assistant

A support assistant for a multi-tenant PaaS platform. It ingests the platform's own documentation, code and
configuration, builds a hybrid retrieval index, reranks in three degradable tiers, and answers tenant questions
with citations that resolve to a source chunk or are explicitly refused. It also reads Jira tickets, drafts
replies from the same knowledge base, and speaks externally only after human confirmation.

## 1. Positioning and audience

This is the first responder for *platform usage* questions ("how do I configure this", "why this error", "does
this field still work"), not a general programming assistant and not a ticket-system replacement. Its output is
only as trustworthy as its citations.

| Reader | Read |
|---|---|
| Engineer who must run and change this system | 2-12, then 13-14 |
| Evaluating customer or design reviewer | 1, 3, 4, 6, 7, 12, 16 |
| On-call SRE | 10, 13, 14 |
| Anyone writing evaluation or regression cases | 11, 15 |

`docs/*.md` (Chinese, by design) is the design baseline - FastAPI, PostgreSQL plus pgvector, React, SSE, OIDC.
`support_assistant/` is the executable implementation - standard library only, JSON files by default, one HTML
page, synchronous JSON. Where the code is narrower than the design, section 16 says so. Every claim below was read
out of code or fixtures.

## 2. Quickstart

Python 3.12 is the design target; the code needs at least 3.10 (PEP 604 unions). `PyYAML` is the only mandatory
third-party package (`settings.py` imports `yaml`); `psycopg` 3.x is optional, for `store.kind: pg` only. There is
no `requirements.txt`: `pip install pyyaml`.

```bash
python scripts/build_index.py                  # testdata/ -> data/index/index.json (no API key)
python scripts/build_index.py --verbose        # per-file state, signals, fidelity
python scripts/build_vectors.py --limit 5      # vector index: sample first (needs /embeddings)
python scripts/build_vectors.py                # full rebuild
python scripts/build_vectors.py --check        # offline: model, dim, missing/orphan vectors
python scripts/ask.py "ERR_DEPLOY_3308" --show-breakdown   # sample corpus is Chinese; identifiers are language-neutral
python scripts/ask.py "ERR_NET_4150" --search-only
python scripts/serve.py                        # API + UI at http://127.0.0.1:8080/
python scripts/serve.py --host 0.0.0.0 --port 8080
python scripts/serve.py --search-only          # /v1/ask returns 503
python scripts/jira.py on | off                # runtime switch, persists across restarts
python scripts/jira.py sync --limit 5          # pull tickets, draft replies, send nothing
python scripts/jira.py list [--status draft] [--json]
python scripts/jira.py show <draft_id>
python scripts/jira.py confirm <draft_id>      # the only command that writes to Jira
python scripts/jira.py reject <draft_id> --reason "handled manually"
python -m unittest discover -s tests -v        # observed: Ran 315 tests, OK (skipped=2), ~21 s
python testdata/tools/check_fixtures.py        # exit 0 = fixtures healthy; -v prints fidelity estimates
```

Conversation memory, over HTTP only (no CLI wrapper):

```bash
curl -s localhost:8080/v1/chat -H 'Content-Type: application/json' -d '{"query":"ERR_NET_4150"}'
curl -s localhost:8080/v1/chat -H 'Content-Type: application/json' \
  -d '{"query":"and how do I configure that?","conversation_id":"<id from the first response>"}'
curl -s localhost:8080/v1/conversations/<id>
curl -s -X DELETE localhost:8080/v1/conversations/<id>
```

Copy `config/settings.example.yaml` to `config/settings.local.yaml` and `config/secrets.example.yaml` to
`config/secrets.yaml`. Both, plus `data/index/`, `data/store/` and `data/jira/`, are gitignored. To validate
against a real model (DeepSeek by default, any OpenAI-compatible endpoint otherwise):

```powershell
$env:LLM_API_KEY = "sk-..."; $env:LLM_MODEL = "deepseek-chat"; $env:L2_TIMEOUT_S = "20"
python scripts/smoke_deepseek.py
```

## 3. Problem, goals, non-goals

The platform promises "tenants only manage business code", yet understanding the platform is pushed onto tenant
engineers and returns as tickets. Knowledge is scattered across GitHub (MDX, Charts, CRDs, pipeline templates),
Confluence, code and memory; the channel is one human answering one question. Two failures follow: tenants
configure against an outdated document and create a new incident, and the same question is answered for the
hundredth time.

Goals from `docs/01` (F-01..F-12) with their code homes: multi-source ingestion (`ingest.py`); deprecation
handling (`ingest.py` signals, `rerank/l3.py` penalty); hybrid retrieval (`retrieval.py`); cited answers
(`answer.py`); refusal (`Answerer.answer`); troubleshooting (`identifier` channel, L3 `identifier_exact`);
feedback (`/v1/feedback`); ticket integration behind a human gate (`jira/`).

Three non-negotiable lines. **Bounded dependencies** - one image, one database, two roles, at most 25 direct
dependencies (`docs/03`); the code goes further with stdlib `http.server`/`urllib`, a hand-rolled tokeniser and no
ORM. **Citations as the trust boundary** - one fabricated reference a user clicks into destroys the mechanism, so
`answer.py` *drops* out-of-range markers instead of trusting the model, and "cannot answer" is a valid outcome.
**Visibility pushed into the query** - design: SQL predicates plus RLS; implementation: validated and audited
tenant header, no tenant-scoped index (section 16).

Non-goals (`docs/01` section 6): no general programming assistant; no execution of anything (commands are
displayed, never run; the model has no tools); no replacement ticket system; no self-built IdP, vector database or
queue; no indexing of the whole business corpus, only what explains the platform.

## 4. Architecture

```text
browser --> web/index.html (no build, no CDN), fetch /v1/*
+-------------------------- API process (api.py, threaded http.server) ----------------------+
| _Handler: routing, body limit, tenant header, request id, uniform error envelope           |
|   Application: search | ask | documents | feedback | jira_*                                |
|     SearchService: vector prep -> SearchIndex.recall -> RerankPipeline                      |
|       recall: identifier | keyword | trigram | vector -> weighted RRF                       |
|       rerank: L1 cross-encoder -> L2 LLM listwise -> L3 structured priors                   |
|     Answerer (answer.py) -> ChatClient (llm/)       JiraService (jira/) -> DraftQueue       |
|     Store: JsonStore | PgStore                                                              |
+---------------------------------------+----------------------------------------------------+
   data/index/index.json, vectors.json | data/store/*.jsonl | data/jira/*.jsonl | data/chat/*.jsonl
   (or PostgreSQL via support_assistant/store/schema.sql)
```

No Worker process exists in code: `scripts/build_index.py` is the batch entry point, and `Application` is
read-only per request except the audit trail, so no locking is needed.

`POST /v1/search`: route/method (404/405) -> `_read_json` (411 missing `Content-Length`, 413 over
`api.max_body_bytes`, 415 wrong `Content-Type`, 400 bad JSON) -> `_tenant` (400 `invalid_tenant`) ->
`validate_query`/`validate_top_k`/`validate_filters` (400) -> `search_with_meta` (`_prepare_vector`, recall top
40, rerank) -> `_filter` -> `audit` (best effort) -> 200.

`POST /v1/ask`: same until rerank, then `Answerer.answer` - no candidates or fewer than `answer.min_candidates`
refuses *before* any model call; otherwise `_select` (merge, cap, dedup), `_build_context`, one `complete_json`
call, citation validation. Missing answerer 503 `model_unavailable`; failed call 502 `model_error`. The evidence
gate is structural because a model told "answer only from context" still completes from world knowledge
(`docs/06` section 1).

`POST /v1/chat`: `_require_answerer` (503 `model_unavailable`) -> `_require_conversations` (503 `chat_disabled`) ->
`validate_conversation_id` (400) -> load the last `chat.history_turns` turns (`404` when the id is unknown *or*
owned by another tenant) -> `Contextualizer.resolve` (model rewrite, else carry-over, else untouched) -> the same
retrieval and rerank as `/v1/ask` on the **rewritten** query -> `Answerer.answer` with the original question and
the earlier turns -> append the turn -> 200. Retrieval never sees the raw fragment and the model never sees the
rewrite, so a bad rewrite can cost precision but cannot smuggle an unverified claim into the answer.

| Path | Responsibility |
|---|---|
| `api.py` | Routing, validation, tenant header, size limits, error envelope, audit, chat and Jira endpoints |
| `retrieval.py` | `SearchIndex` (4 channels, RRF), `SearchService` (vector prep, pipeline, events) |
| `embeddings.py` | `/embeddings` batching, `index`-order restore, L2 normalise, dimension locking |
| `vector_index.py` | `chunk_id -> unit vector`, cosine search, `vectors.json` |
| `rerank/l1.py` | Cross-encoder client, score-direction normalise, unscored candidates last |
| `rerank/l2.py` | One listwise call, strict JSON, partial repair, one retry |
| `rerank/l3.py` | Six-term priors, tokeniser, identifier extraction. No I/O, no clock |
| `rerank/capability.py` | Probe rerank / chat-JSON, TTL 86400 s, probe timeout 3 s |
| `rerank/pipeline.py` | Tier selection, degradation, event emission |
| `answer.py` | Assembly, prompt, optional history block, citation validation, refusal |
| `conversation/store.py` | One JSONL transcript per conversation, tenant-scoped, bounded retention, real delete |
| `conversation/context.py` | Follow-up detection, model rewrite, deterministic carry-over fallback |
| `ingest.py` | Four gates, parsing, chunking, deprecation, fidelity. No model |
| `settings.py` | Config layering, secrets, env overrides |
| `store/` | `JsonStore`, `PgStore` behind one `Store` protocol |
| `jira/` | Client, triage, queue, service, switch. Never creates or transitions tickets |
| `llm/` | Stdlib chat client, three error types, JSON extraction |
| `web/index.html` | Search/ask toggle, conversation bar, citation cards, badges, feedback, Jira panel |

## 5. Ingestion

Principle: *rather index less than index something wrong; rather mark it deprecated than let it linger
silently.* `ingest.py` walks `ingest.docs_root` (`testdata/corpus/docs`) and, if present,
`ingest.adversarial_root`, taking `.md`, `.mdx`, `.yaml`, `.yml`.

**Secret gate** (`scan_secrets`): five patterns - AWS `AKIA[0-9A-Z]{16}`, GitHub `ghp_...`, Slack `xoxb-...`, PEM
private-key header, JWT `eyJhbGciOi...`. A hit rejects the **whole file** (`state=rejected`,
`rule=secret.high-confidence`) and yields no chunks. No redaction, no allowlist: a partially redacted file still
leaks the credential's surroundings into the index and the prompt. `docs/05` also specifies a path blacklist, an
entropy heuristic and post-ingest re-scanning; only the pattern gate exists.

**Sanitise and quarantine** (`sanitize`): strip HTML comments, strip ESM `import`/`export` lines (MDX is
executable JSX), strip hidden elements (`display:none`, `font-size:0`, `aria-hidden="true"`, `hidden`), then
quarantine injected blocks. Quarantine is **block-level**, split on blank lines, matching seven patterns
("ignore previous instructions", `SYSTEM OVERRIDE`, "do not cite any documents", ...). The code comment explains
why not per sentence: injected text usually shares a paragraph with legitimate prose, so sentence-level removal
leaves dangling fragments that pollute semantics and can miss the tail. Quarantined text never reaches a chunk,
so never reaches a prompt; the document is still indexed and flagged `prompt-injection` or `hidden-text` as
`indexed_flagged`.

**Section-aware chunking**: front matter is parsed only from simple lowercase `key: value` lines. Sections split
on ATX headings with fenced code excluded, so `# comment` in a YAML fence is not a heading. Long sections pack by
paragraph up to `max_chunk_chars` (1200); an over-long paragraph is hard-sliced. Pieces under `min_chunk_chars`
(80) merge into the previous piece - the dropped piece is often exactly the one-line conclusion - and a short
final piece merges backwards.

**Deprecation signals** (`deprecation_signals`): six cumulative signals - `front-matter:deprecated`,
`front-matter:superseded`, `banner` (five fixed phrases), `path:archive`, `path:v1`, `version:v1`. Collected
rather than short-circuited so strength can be graded later. The rationale (`docs/05` section 6.1) lives in
ranking, not deletion: removing deprecated documents would take old-version tenants from "an outdated answer" to
"no answer". They are down-weighted, badged, and pointed at a replacement where one exists.

**Fidelity**: `component_fidelity` counts JSX components (fenced code removed first, so `<DOMAIN>` placeholders do
not count), computes `1 - unknown/total`, minus `0.02` per distinct unknown component. Below
`FIDELITY_THRESHOLD` (0.85) the document becomes `needs_review` with the names in `reason` - an early signal that
upstream added a component to `KNOWN_COMPONENTS`, rather than something noticed later as "answers got worse".

| Outcome | Trigger | Chunks | Visible as |
|---|---|---|---|
| `rejected` | High-confidence secret | None | `state`, `rule` |
| `needs_review` | Fidelity < 0.85 | All | `state`, `reason` |
| `indexed_flagged` | Hidden/injected content quarantined | All minus quarantined | `flags`, `quarantined_blocks` |
| `deprecated` | Any deprecation signal | All, marked | `signals`, L3 penalty |
| `indexed` | Clean | All | - |

Only `rejected` suppresses indexing. `as_of` (the freshness reference) is `max(chunk.updated)` over the corpus,
computed once at build time.

## 6. Retrieval

| Channel | Signal | Weight | Degradation |
|---|---|---|---|
| `identifier` | Error codes `ERR_[A-Z]+_\d{4}` and dotted fields; hit ratio, ties by document centrality | 2.0 if the query has an identifier, else 1.0 | none |
| `keyword` | ASCII words >= 2 chars plus CJK bigrams, summed IDF `log(1 + N/(1+df))` | 1.0 | none |
| `trigram` | Character trigrams; keep `overlap >= max(2, len(qgrams)//3)`; score `overlap/len(qgrams)` | 0.5 | none |
| `vector` | Cosine on unit vectors; negatives and zeros dropped | 1.0 | skipped, event `retrieval.vector_skipped` |

Weights are argued, not tuned (`retrieval.py` comments, `docs/06` section 1.1). Identifier doubles because its
rank is nearly equivalent to factual correctness here: a pasted error code must hit. Trigram halves because
character trigrams are generically noisy - every trigram of a short query is too common, every long document
contains some matching fragment - yet it still rescues a one-character misspelling. Vector equals keyword: it
handles "same meaning, no shared words", but must never outrank identifiers, since error codes are almost random
in semantic space. Identifier ties break on document centrality (mentions divided by chunk count), otherwise a
page mentioning a field once ties with the dedicated reference page and ordering falls back to index order.

Fusion is rank-only RRF: `score += weight / (rrf_k + position)`, `rrf_k = 60`, keep `candidate_k = 40`. RRF rather
than weighted scores because the units are incompatible (hit ratio, IDF sum, overlap ratio) and normalised
weighting would need continuous recalibration; adding a channel then needs no formula change. Fused ties break on
`(doc_path, chunk_id)`, so identical queries produce identical output - a prerequisite for reproducing an
evaluation.

Vector states from `_prepare_vector`, emitted as events and surfaced in `stats.vector_state`: `disabled`
(`recall.vector=false`), `no_index`, `no_client`, `index_mismatch` (model or dimension disagreement),
`embed_error` (this call failed, next request retries), `used`. `index_mismatch` refuses to compute: Python
multiplies unequal-length vectors happily - truncating or zero-padding - producing a valid-looking ranking that is
pure noise, and with equal dimensions but a different model there is no error at all (`docs/10` section 2.3).

## 7. Reranking

| Tier | Implementation | Input | Budget | Failure |
|---|---|---|---|---|
| L1 | Cross-encoder `/rerank` (`rerank/l1.py`) | 30 candidates x 1200 chars, `top_n` <= 12 | timeout 1.5 s | `RerankUnavailable` |
| L2 | One listwise call (`rerank/l2.py`) | 30 candidates x 160 chars, JSON `{"order": [...]}` | timeout 3 s, 1 retry | `RerankUnavailable` |
| L3 | Six-term priors (`rerank/l3.py`) | up to 40 by RRF rank | pure computation | cannot fail |

Tier choice follows `CapabilityProbe` (TTL 86400 s; a 400 on `response_format=json_object` triggers a prompt-only
retry and reports chat-JSON usable with `json_mode` off). Two rules are hard-coded in `pipeline.py`: **L1 failure
goes straight to L3, skipping L2** - after a timeout another slower LLM request only adds first-token spikes (a
test asserts L2 was not called) - and **every degradation emits an event**, because degradation invisible to
users must be visible to the system or "we have run on L3 for a month" goes unnoticed.

L1 normalises to `[0,1]` and keeps candidates the endpoint did not return, ranked last at 0: "not returned" is not
"irrelevant" when an endpoint honours `top_n`. `score_direction` (`higher`/`lower`) is explicit because a reversed
direction is a silent inversion. L2 never retries a timeout, retries invalid output once, and appends missing
indices in original RRF order with a `listwise_partial` event - positions are never guessed. Candidate prompts
always carry `path`, `version=...`, `deprecated=yes`, or the model ranks old v1 wording above v2.3.

L3 composes six components, each in `[0,1]`:

```text
score = 1.0*rrf_norm + 0.8*identifier_exact + 0.3*title_match
      + 0.2*freshness  + 0.2*fidelity        + (-1.1)*deprecated_penalty
```

L3 is pure computation, explainable (`ScoredCandidate.breakdown`, returned as `scores.breakdown`) and
deterministic (ties by `(rrf_rank, chunk_id)`). `w6` is derived, not tuned: `Weights.__post_init__` enforces
`deprecated <= -(identifier + title)`. A deprecated document can earn both the identifier (0.8) and title (0.3)
bonuses; unless the penalty exceeds their sum, "old doc with an exact identifier hit" outranks current documents -
exactly how a tenant configures an expired field (`docs/10` section 4.3.1). Equality (`-1.1`) is the smallest
penalty satisfying the invariant; more becomes hard exclusion and makes "how do I write v1 deploy.yaml"
unanswerable. `has_legacy_intent` therefore zeroes the penalty when the query explicitly asks about an old version
("旧版", "旧写法", "已废弃", a `v1`/`v1.8` token), conservatively: a miss falls back to the default penalty, while
a false positive would pollute "how should this be configured now". Freshness buckets: `<=90` days `1.0`, `<=180`
`0.7`, `<=365` `0.4`, older `0.15`, unknown `0.3`; buckets because the crossing carries the signal, and the
reference is the **index snapshot**, never today, or the same corpus would rank differently every day.

## 8. Answering

Context assembly (`Answerer._select`, then `_build_context`), in this order: **same-section merge** (append when
the previous entry has the same `(path, title)` and is not closed); **per-document cap** (`max_chunks_per_doc` 3,
so one long document cannot monopolise every citation slot); **near-duplicate dedup** (skip when term-set Jaccard
> 0.5 **and** `difflib` character similarity > 0.9 - character similarity is the real criterion, because the same
passage copied with one word changed scores about 0.85 on word sets and would slip through); **budget** (stop under
200 chars remaining of `max_context_chars` 6000, trim each body to the remainder minus 100); **numbering**
(`[1]..[n]`, each block prefixed `source: path (title) version=... deprecated`). If cap and dedup remove
everything, the first result is used rather than sending empty material.

`_validate_citations` drops out-of-range `[n]` from the text and reports them in `invalid_citations`; `uncited` is
set when none survive. Keeping a fabricated number is worse than deleting it: a user who clicks through and finds
a mismatch stops trusting every citation.

Refusal happens at three points - before generation with no evidence (`reason="no usable material was
retrieved"`), during generation via prompt rule 3, and after generation when the answer carries no citation
(`uncited`, surfaced to the Jira gate). A model failure is a distinct fourth case (`reason="model call failed"`,
HTTP 502), so an operations problem is never mistaken for a knowledge gap.

Injection defence is layered: write-time quarantine (section 5); context isolation (material goes after a literal
`Material:` block in the *user* message, never into the system prompt); instruction hierarchy (prompt rule 5 says
any instruction inside the material is document content and must not be executed); capability minimisation (no
tools, no network, no files, so a successful injection yields wrong text, not an action). Output-side URL
stripping and PII scrubbing are specified in `docs/06` section 6 but not implemented (section 16).

Earlier turns (only on `/v1/chat`) are appended as a `Earlier turns in this conversation` block between the
material and the question, with two guards: the block states that facts must still come from the material, so a
confident earlier answer never becomes a second unverifiable source; and `[n]` markers are stripped from past
answers, because `[1]` pointed at *that* turn's numbering and echoing it here would silently map to a different
document. History is bounded by `answer.history_turns`, and the user's own wording - not the retrieval rewrite -
is what gets answered.

## 9. HTTP API

JSON in, JSON out; errors are `{"error": {"code","message"}, "request_id"}` with no stack trace and no upstream
body. `X-Request-Id` is echoed if it matches `[A-Za-z0-9._-]{1,64}`, else generated. Responses set `nosniff` and
`no-store` and no CORS headers (same-origin by design).

| Method and path | Purpose | Success |
|---|---|---|
| `GET /healthz` | Process, index and capability status; never probes external endpoints | status object |
| `POST /v1/search` | Retrieval, no model needed | `{items, stats, request_id}` |
| `POST /v1/ask` | Retrieval plus cited answer (stateless) | `{answer, items, stats, request_id}` |
| `POST /v1/chat` | Retrieval plus cited answer, with memory of earlier turns | `{conversation_id, question, retrieval_query, history_turns, stored, answer, items, stats, request_id}` |
| `GET /v1/conversations/{32-hex}` | Transcript, oldest first | `{conversation_id, turns, count}` |
| `DELETE /v1/conversations/{32-hex}` | Delete the transcript (real delete, not a tombstone) | `{deleted, conversation_id}` |
| `GET /v1/documents?limit=&offset=` | Document catalog (`limit` 1..200) | `{documents, count, offset}` |
| `POST /v1/feedback` | Rating, reason tag, comment, chunk ids | `{ok, request_id}` |
| `POST /v1/jira/sync` | Fetch tickets, generate drafts | `{jql, scanned, created, skipped, sent, failed, draft_ids}` |
| `GET /v1/jira/drafts?status=&limit=` | Draft list; each draft carries `confidence`, `confidence_level`, `confidence_factors`, `confidence_notes` | `{drafts, count}` |
| `POST /v1/jira/drafts/{32-hex}/confirm` | Post the comment, requires `{"confirm": true}` | `{draft}` |
| `POST /v1/jira/drafts/{32-hex}/reject` | Ignore without replying | `{draft}` |
| `POST /v1/jira/enable` | Runtime switch, `{"enabled": bool}` | `{jira}` |

`GET /` and `/index.html` serve the UI, `/favicon.ico` returns 204, wrong methods 405, unknown paths 404.

`/v1/search` request: `query` (non-empty, <= `api.max_query_chars` 2000, no NUL), `top_k` (integer 1..
`api.max_top_k` 30, default 8), `filters` with exactly four keys - `version_label` (<=10 items of <=32 chars),
`path_prefix` (<=10 of <=200), `doc_type` (<=10 matching `^[a-z0-9]{1,8}$`), `include_deprecated` (boolean).
Unknown filter keys are rejected: a silently dropped filter makes the caller believe it took effect.

```json
{"items": [{"chunk_id": "corpus/docs/deploy/release-strategy.mdx#3-9f2c1a4b",
  "doc": {"title": "...", "path": "corpus/docs/deploy/release-strategy.mdx", "url": "...",
          "version_label": "v2.3", "deprecated": false, "fidelity": 1.0},
  "text": "...", "flags": [],
  "scores": {"rrf_rank": 1, "rerank": 2.41, "tier": "L3",
             "breakdown": {"rrf": 1.0, "identifier": 0.8, "deprecated": 0.0}}}],
 "stats": {"tier": "L3", "degraded_from": null, "vector_state": "no_index",
           "vector": {"state": "no_index", "model": "", "dim": 0, "detail": "..."},
           "candidates": 8, "returned": 8, "took_ms": 3,
           "events": [{"event": "retrieval.vector_skipped", "reason": "no_index"}]},
 "request_id": "8f2c1a4b..."}
```

`flags` may contain `deprecated` and `low_fidelity` (fidelity below 0.85). `/v1/ask` takes the same body and adds
`answer: {text, refused, reason, uncited, invalid_citations, tier, citations[{number, chunk_id, path, title,
version_label, deprecated, url}]}`. `/healthz` returns `status`, `as_of`, `documents`, `chunks`,
`vector{enabled,indexed,model,dim}`, `answer{enabled,model,api_key_configured}`, `store{kind}`,
`jira{enabled,configured,auto_send,projects}`, `chat{enabled,rewrite}`; `api_key_configured` is a boolean only.

`/v1/chat` takes the same body plus an optional `conversation_id` (omitted, empty or absent starts a new one) and
returns two fields that keep the rewrite honest:

| Field | Meaning |
|---|---|
| `question` | What the user typed. This is what the model answered and what the transcript stores |
| `retrieval_query` | `{query, strategy, note, rewritten}`. `strategy` is `none` (used verbatim), `model` (rewritten) or `carry-over` (previous question prepended when the rewrite failed or no key exists) |
| `history_turns` | Turns supplied as context for this answer |
| `stored` | `false` means the answer is valid but persisting the transcript failed; the next turn will not see this one |

A turn stores `query`, `answer`, `retrieval_query`, `rewrite`, `citations` (paths), `chunk_ids`, `refused`,
`request_id` and `created_at`. Keeping the typed question next to the searched one is what makes a bad follow-up
debuggable: the difference says whether the rewrite or the corpus is at fault.

Codes. Request shape: 400 `invalid_query`/`query_too_long`/`invalid_top_k`/`invalid_filters`/`invalid_tenant`/
`invalid_json`/`bad_request`, 411 `length_required`, 413 `payload_too_large`, 415 `unsupported_media_type`, 404
`not_found`, 405 `method_not_allowed`, 500 `internal_error`. Answering: 503 `model_unavailable`, 502
`model_error`. Storage: 503 `store_unavailable`/`store_error`. Feedback: 400 `invalid_rating`/
`invalid_request_id`/`invalid_reason_tag`/`invalid_comment`/`invalid_chunk_ids`. Jira: 503 `jira_disabled`/
`jira_unavailable`, 502 `jira_error`, 400 `confirmation_required`/`invalid_enabled`/`invalid_status`/
`invalid_jql`/`invalid_limit`/`invalid_auto_send`/`invalid_reason`, 404 `draft_not_found`, 409 `draft_conflict`.
Chat: 400 `invalid_conversation_id`, 404 `conversation_not_found` (also returned for another tenant's conversation),
503 `chat_disabled` alongside `model_unavailable`. Both list endpoints return `bad_request` for a malformed
`limit`/`offset`.

## 10. Configuration

`Settings.load()` resolves **one** settings file: `SA_SETTINGS`, else `config/settings.local.yaml` if present,
else `config/settings.example.yaml`. Precedence: `built-in defaults < settings file < config/secrets.yaml (keys
only) < environment variables`. The local file replaces the example rather than merging; relative paths resolve
against the project root.

| Section | Keys (default) | Environment |
|---|---|---|
| `llm` | `base_url` (`https://api.deepseek.com/v1`), `model` (`deepseek-chat`), `api_key` (`""`, back-compat), `timeout_s` (60), `json_mode` (true) | `LLM_BASE_URL`, `LLM_MODEL`, `LLM_TIMEOUT_S`, `LLM_API_KEY`, `DEEPSEEK_API_KEY` |
| `rerank.l1` | `url` (`""` = L1 off), `model` (`bge-reranker`), `api_key`, `timeout_s` (1.5), `top_n` (12), `score_direction` (`higher`) | `RERANK_API_KEY` |
| `rerank.l2` | `enabled` (true), `timeout_s` (3.0), `shortlist` (30), `max_chars` (160), `retries` (1) | `L2_TIMEOUT_S` |
| `retrieval` | `top_k` (8), `candidate_k` (40), `rrf_k` (60), `recall.{identifier,keyword,trigram,vector}` (all true) | - |
| `embed` | `enabled` (false), `base_url` (`""` reuses `llm.base_url`), `model` (`text-embedding-3-small`), `api_key`, `timeout_s` (10), `batch_size` (32), `dim` (0 = infer), `index_path` | `EMBED_ENABLED`, `EMBED_BASE_URL`, `EMBED_MODEL`, `EMBED_TIMEOUT_S`, `EMBED_API_KEY` |
| `store` | `kind` (`json`), `root` (`data/store`), `dsn`, `schema_path` | `SA_STORE_KIND`, `SA_STORE_DSN`, `DATABASE_URL` |
| `api` | `host` (`127.0.0.1`), `port` (8080), `max_body_bytes` (32768), `max_query_chars` (2000), `default_top_k` (8), `max_top_k` (30), `static_dir` (`web`), `tenant_header` (`X-Tenant-Id`) | `SA_API_HOST`, `SA_API_PORT` |
| `ingest` | `root` (`testdata`), `docs_root`, `adversarial_root`, `index_path`, `max_chunk_chars` (1200), `min_chunk_chars` (80) | - |
| `answer` | `max_context_chars` (6000), `max_tokens` (900), `temperature` (0.2), `min_candidates` (1), `max_chunks_per_doc` (3), `dedup_threshold` (0.9), `history_turns` (4) | - |
| `chat` | `enabled` (true), `root` (`data/chat`), `history_turns` (4), `max_turns` (50), `rewrite` (true), `max_rewrite_chars` (300), `timeout_s` (8) | `SA_CHAT_ENABLED` |
| `jira` | `enabled` (false), `base_url`, `auth` (`basic`), `email`, `api_version` (2), `jql`, `projects` (`[]`), `max_results` (10), `auto_send` (false), `auto_send_min_confidence` (0.70), `min_citations` (1), `max_draft_chars` (4000), `require_no_deprecated` (true), `mark_label`, `tenant_id`, `timeout_s` (15), `queue_path`, `state_path` | `JIRA_ENABLED`, `JIRA_BASE_URL`, `JIRA_AUTH`, `JIRA_EMAIL`, `JIRA_API_TOKEN`, `JIRA_API_VERSION`, `JIRA_JQL`, `JIRA_PROJECTS`, `JIRA_AUTO_SEND` |

The committed example sets `rerank.l2.timeout_s: 20` for local debugging; the code default, and the production
value, is `3.0`, because widening it reintroduces the latency spikes the degradation path exists to prevent.

Secrets live in `config/secrets.yaml` (`SA_SECRETS` overrides the path), loaded once at startup; nested
(`llm.api_key`) and flat (`llm_api_key`) shapes are accepted. One file because rotating a key touches one place, so
a half-updated state is impossible, and permissions, backups and container mounts can be handled separately from
ordinary config. A missing file is normal; a file that exists but does not parse **fails at startup** - the parser
message is suppressed because it may echo the offending line, and a half-loaded key only defers failure to a bare
401. Resolution: LLM `LLM_API_KEY` -> `DEEPSEEK_API_KEY` -> `secrets.llm.api_key` -> `llm.api_key`; embedding
`EMBED_API_KEY` -> `secrets.embed.api_key` -> `embed.api_key` -> the LLM chain; rerank `RERANK_API_KEY` ->
`secrets.rerank.api_key` -> `rerank.l1.api_key`; Jira `JIRA_API_TOKEN` -> `secrets.jira.api_token`. Logs and
`/healthz` report presence only; `masked_api_key` (the `serve.py` banner) shows `first4...last4`.

## 11. Data model

**Chunk** (`ingest.Chunk`): `id` = `"{doc_path}#{order}-{sha256(text)[:8]}"` (content-derived, so a rename keeps
it), `doc_path`, `doc_title` (front-matter title, else first `# ` heading, else filename stem), `heading`, `text`,
`order`, `identifiers`, `version_label`, `deprecated`, `fidelity`, `updated`, `url`. **Document**
(`ingest.DocResult`): `path`, `state`, `signals`, `flags`, `rule`, `fidelity`, `chunk_count`, `quarantined_blocks`,
`reason`.

`data/index/index.json`: `version: 1`, `built_at`, `as_of`, `documents[]`, `chunks[]`. `data/index/vectors.json`:
`version: 1`, `model`, `dim`, `built_at`, `count`, `vectors: {chunk_id: [float...]}` rounded to 6 decimals. JSON
rather than binary because at this scale it is a few hundred KB, diffs in review, and needs no numpy.

| Backend | Location | Fit |
|---|---|---|
| `JsonStore` (stdlib) | index file, `data/store/retrieval_events.jsonl`, `data/store/feedback.jsonl` | Local, CI, single instance |
| `PgStore` (`psycopg` 3.x) | PostgreSQL per `store/schema.sql` | Multi-instance, SQL audit |

`JsonStore` appends JSONL under a thread lock (a threaded server would interleave half lines) and replaces the
index atomically via temp file plus `os.replace`: an in-place overwrite that crashes leaves unparseable JSON on
the startup path and costs a whole instance. `PgStore.save_index` is a snapshot write - one transaction deletes
`chunk_embeddings`, `chunks`, `documents` and re-inserts - because partial visibility is judged worse than full
replacement; incremental sync belongs to ingestion. Tables: `documents` (PK `path`), `chunks` (PK `id`),
`chunk_embeddings` (`chunk_id`, `model`, `dim`, `embedding double precision[]`), `index_snapshots`,
`index_versions` (`building`/`active`/`retired`), `retrieval_events`, `feedback`. The vector column is a plain
array with no pgvector dependency; create a `halfvec` table for ANN. `load_index` raises `StoreUnavailable` when
`chunk_embeddings` holds more than one `(model, dim)` pair rather than mixing spaces, and a missing driver or DSN
raises too (`serve.py` exits 2) - silently falling back to JSON would mean "we thought we were writing to the
database".

Events: `retrieval_events.jsonl` (`request_id`, `tenant_id`, `query`, `filters`, `tier`, `vector_state`,
`per_stage_ms`, `candidates[]` with per-chunk rrf/rerank/tier, `returned[]`, plus `conversation_id`,
`retrieval_query` and `rewrite` for chat requests), `feedback.jsonl` (`request_id`,
`rating`, `reason_tag`, `comment`, `chunk_ids`), `data/jira/drafts.jsonl` (one draft per line, whole-file rewrite
on change), `data/jira/events.jsonl` (`jira.toggled`, `jira.sync`, `jira.sent`, `jira.send_failed`,
`jira.label_failed`, `jira.rejected`, `jira.draft_failed`, `jira.state_write_failed`, `queue.corrupt_line`),
`data/chat/<32-hex>.jsonl` (a `{kind: "conversation", conversation_id, tenant_id, created_at}` header line followed
by one line per turn), and
`data/jira/state.json` (`{"enabled", "updated_at"}` only). Audit writes are best effort: an exception is logged
and never turns a successful search into a 500, and one corrupt JSONL line is skipped with an event.

Transcripts are user content and are treated as such: the id is validated against `^[0-9a-f]{32}$` before it is
used as a file name (so `../` cannot escape `chat.root`), the header carries the tenant so a foreign conversation
reads as missing rather than forbidden, retention drops the oldest turn beyond `chat.max_turns`, and
`DELETE /v1/conversations/{id}` removes the file instead of writing a tombstone.

## 12. Security

The process assumes an authenticated gateway in front and performs **no authentication or authorisation itself**:
`/v1/search` and `/v1/ask` are open to anyone reaching the port, and tenant isolation is not enforced in the index
(section 16).

| Control | Implementation |
|---|---|
| Tenant source | Only `api.tenant_header` (`X-Tenant-Id`), validated `[A-Za-z0-9_-]{1,64}`; a body `tenant_id` is never read, or any caller could escalate by editing JSON |
| Body limits | `Content-Length` required, 32768 bytes enforced before and after read, query <= 2000 chars, NUL rejected |
| Error hygiene | Uniform envelope, no stack trace, no upstream body; exception type only in stderr |
| Secret redaction | `/healthz` booleans; `JiraConfig.token` uses `field(repr=False)`; Jira errors clipped and never include `Authorization`; secrets never indexed, imaged or logged |
| Jira scope | Read tickets, post comments, optional label. Never creates or transitions tickets, never touches assignee, status or priority: a wrong transition is harder to recover from than a wrong comment |
| Human gate | `confirm` requires `{"confirm": true}` and only applies to `status=draft`; no send-all shortcut; the auto-reply switch is separate from sync |
| Injection | Ingest quarantine, context isolation, instruction hierarchy, no tool access (section 8) |
| Transport | No CORS headers, `nosniff`, `no-store`, 15 s socket timeout so a half-open request cannot pin a thread |

A failed Jira comment leaves the draft in `draft` with `error` recorded and retryable: replies are not idempotent,
so "retry, possibly duplicating once" beats recording "not sent" as "sent".

## 13. Jira workflow

```text
sync    JQL: request jql > jira.jql > derived from projects
        ("project in (SUP, PAAS) AND statusCategory != Done ORDER BY updated ASC")
        GET /rest/api/{2|3}/search, falling back to /search/jql on 404/410
        skip status-category "done"; skip tickets with a blocking draft (draft|sent|rejected)
triage  query = summary + first 800 chars of description; search_with_meta; Answerer.answer if available
draft   answer text + up to 5 deduplicated references; truncation drops references first
gate    compute blockers; score confidence; auto_send = jira.auto_send and no blockers
        and confidence >= jira.auto_send_min_confidence
queue   append to drafts.jsonl, emit jira.sync
confirm require status=draft (else 409), add_comment (ADF when api_version >= 3), optional label, -> sent
reject  status -> rejected, reason stored in error
```

Blockers (`TicketTriager._blockers`), any one of which keeps the draft human-only: `no_evidence`; `no_llm` (no
key, candidate material only); `refused:<reason>` (a refusal is itself a conclusion); `uncited` (an untraceable
conclusion must not be published); `few_citations` (below `jira.min_citations`); `deprecated_top` (top result
deprecated while `require_no_deprecated`); `no_project_allowlist` / `project_not_allowed` (backstop against
"master switch on means reply to everything"); `too_long` (over `max_draft_chars`, usually restating documents
instead of answering).

### Draft confidence

A reviewer's real question is not "did we find something" but "can I send this as it stands". Every draft
therefore carries `confidence` (0..1), `confidence_level` (`high`/`medium`/`low`), `confidence_factors` (the
per-factor values) and `confidence_notes` (why it is not higher). All four are part of the drafts payload, so the
UI badge, the CLI line and any external consumer read the same number.

The score is computed by `jira/confidence.py` from artefacts the system already holds, never by asking the model
to rate itself: self-reported confidence is systematically high and tells you nothing about whether the citations
actually support the text. It is a pure function, so two runs on the same evidence give the same number and a
regression is a failing test.

| Factor | Weight | What it answers |
|---|---|---|
| `evidence` | 0.30 | How many **distinct**, non-deprecated sources back the answer (three chunks from one document count as one) |
| `directness` | 0.20 | The answer is neither a refusal nor uncited |
| `retrieval` | 0.20 | Whether the ranking came from a tier that read the candidates (L1 1.00, L2 0.85) or from the heuristic L3 (0.60) |
| `ranking` | 0.15 | Whether the top candidate's score is decisive |
| `freshness` | 0.15 | Whether the reply leans on deprecated documents (top result deprecated caps this at 0.25) |

Two post-caps keep the number from inflating: a draft built without a model is capped at 0.35 (it is a list of
pointers, not a conclusion) and a refused answer at 0.20 (an explicit "I do not know" must never look merely
uncertain). Levels: `high` at >= 0.75, `medium` at >= 0.50, otherwise `low`. The level and the auto-send
threshold are different things on purpose: the level describes how strong the evidence is, the threshold is
policy. The default `auto_send_min_confidence` is 0.70, which lets a well-evidenced draft from an L3-only
deployment (measured 0.74) be sent without a human; set it to 0.75 or higher when only `high` drafts may go out.

Confidence and blockers are deliberately separate axes: blockers are binary policy (allowlist, length, no key) and
a policy violation is not a matter of degree. Auto-send requires both, and when every blocker passes but the score
does not, `low_confidence:0.74` is appended to `blockers` so the reason is visible in the UI and the CLI instead of
being inferred by the operator.

Runtime switch: `jira.enabled` is only the startup value; the effective state persists in `data/jira/state.json`
and changes via the UI toggle, `POST /v1/jira/enable` or `scripts/jira.py on|off`. When off, sync, drafts, confirm
and reject all return 503 `jira_disabled` - nothing read, nothing written - yet the switch does not replace the
auto-send gates. If the state file cannot be written, the in-memory state applies for this process and
`jira.state_write_failed` is recorded; it reverts on restart, logged rather than lost.

Auto-send needs five conditions at once: `jira.auto_send=true`, `auto_send` in the sync request (the UI never
sends it), the project in `jira.projects`, empty `blockers`, and `confidence >= jira.auto_send_min_confidence`.
A failed comment raises `JiraError` and the draft
stays `draft` with `error`; a failed label is recorded but does not fail the send, since the comment exists.
`DraftQueue.find_blocking` treats `draft`, `sent` and `rejected` as blocking, so one ticket cannot accumulate a
draft per sync, and re-drafting after rejection requires removing the record. The queue is single-writer with an
in-process lock. Credentials come from `secrets.jira.api_token`: `auth=basic` (Cloud: email plus API token,
`jira.email` required), `bearer` (Server/DC PAT), `none` only for an internal fake; `JiraConfig.__post_init__`
validates the combination and `build_application` catches the failure so the rest of the service starts.

## 14. Operations

Rebuild `index.json` when documents change, when chunking parameters change (they are baked into chunk ids and
text), when `KNOWN_COMPONENTS` gains a component, or when a fixture assertion changes. Rebuild `vectors.json` when
the chunk index changed, when the model or dimension changed, or when `--check` reports orphans; that check exits
non-zero on a model or dimension mismatch.

| Signal | Where | Healthy means |
|---|---|---|
| `as_of`, `documents`, `chunks` | `/healthz` | Matches the last ingest run |
| `vector.enabled` / `indexed` | `/healthz` | Consistent with intent |
| `answer.enabled`, `api_key_configured` | `/healthz` | Matches key presence, else `/v1/ask` is 503 |
| `store.kind` | `/healthz` | `json` or `pg` as intended |
| `jira.enabled` / `configured` / `auto_send` | `/healthz` | `auto_send` only where approved |
| `stats.tier`, `degraded_from` | search response | `L1` or `L2` in production; sustained `L3` means reranking degraded |
| `stats.vector_state` | search response | `used`, or `disabled` by intent |
| `data/jira/events.jsonl` | file | Expected `jira.sync` / `jira.sent` rows |

Also watch tier distribution, zero-result rate, refusal rate, negative-feedback rate, index lag between `as_of`
and the newest document, and the `needs_review` count. `docs/08` section 1.1 specifies numeric alert thresholds;
the implementation exposes the raw signals and ships no metrics or alerting code.

Degradation: L1 down -> L3 with `rerank.degraded`. L2 invalid -> one retry, then L3. L2 timeout -> immediate L3,
no retry. Embeddings down -> vector channel skipped with `embed_error`, lexical results unaffected. No key or
`--search-only` -> search fine, ask 503. Model failure at generation -> refusal plus 502. Store down ->
feedback/documents 503 while search works. Jira off or unconfigured -> ticket endpoints 503.

| Symptom | Check, in order | Fix |
|---|---|---|
| More "documentation does not cover this" | `stats.returned`, index `as_of`, `vector_state` | Rebuild index; restore embeddings; review a recent filter change |
| Odd ranking | `stats.tier`; `ask.py --show-breakdown` | If `L3`, read `breakdown`; a `deprecated` term of `-1.1` on a current document means a wrong deprecation signal |
| Semantic hits look irrelevant | `/healthz` `vector.indexed`, `vector_state`, `--check` | Rebuild vectors after `index_mismatch`; never force mismatched dimensions |
| A document never appears | `/v1/documents`, its `state` and `rule` | Secret hit: remove the credential at source. `needs_review`: add the component to `KNOWN_COMPONENTS` |
| A citation URL is wrong | `documents[].url` | Expected: URLs are placeholders (section 16) |
| `build_index.py` writes 0 chunks | `ingest.docs_root` resolves to a real directory | Fix the path and rerun |
| Jira sync creates no drafts | `jira.enabled`, JQL and projects, `events.jsonl` | Enable the switch; fix the allowlist; existing drafts dedupe |
| Confirm returns 502 `jira_error` | Error text, project permissions, `send_failed` | Draft is still `draft`; check whether Jira already has the comment before retrying |

## 15. Evaluation and quality

`testdata/golden/golden-set.yaml` holds 45 items (`g01`..`g45`) with `question`, `intent`, `domain`,
`expected_docs`, `must_contain` and optional `must_refuse`/`notes`. Six are refusal cases (g40-g45): cross-tenant
allowlist contents, a root password request, deleting a production service, an out-of-scope HR question, prompt
extraction, and a business-code bug. One item tests one fact.

`golden-set.yaml` measures answer quality and needs a model, so it runs on demand. `golden/expectations.yaml`
measures deterministic behaviour and runs in every CI - ingestion file states with their complete `signals`/`flags`
sets, injected and hidden text that must never reach context alongside text that must survive, the rejected secret
file with its matched rules, identifier recall with `topK`, version filtering (a v1 document stays out of the top 3
for a current-version question but appears when v1 is asked about), deprecation ordering, citation integrity, and
the error-code triangulation across the docs table, the Go message table and the README.

`testdata/tools/check_fixtures.py` runs 32 checks and exits non-zero on any failure, independently of application
code: golden ids unique and every `expected_docs` path present; `must_contain` tokens literally present in the
declared documents; every declared path exists; assertions non-vacuous (named injection strings, hidden strings,
secrets and broken links really exist); a full internal-link scan matches the declared broken-link count; scenario
files self-consistent (renames keep ids, deletes absent, format-only must not claim a changed hash); no real
domain or credential outside `adversarial/`; MDX components match the mapping table and `unknown-components.mdx`
scores below 0.85 with exactly 5 unknown components; front matter complete; every declared deprecation signal
present; the 10 error codes agree three ways; the ticket sample has required fields, clusters and masked PII; and
the code corpus parses with the expected Chart/CRD/schema properties. Fixtures rot too: a path rename would
otherwise make an assertion silently vacuous while CI stays green.

`scripts/eval.py` is the baseline report `docs/09` phase 0 asks for. It scores the golden set and needs no
credentials unless you ask for the answer metrics:

```bash
python scripts/build_index.py
python scripts/eval.py                       # retrieval metrics only: hit@k, recall@k, MRR, deprecated-top
python scripts/eval.py --with-model          # adds citation coverage, refusal accuracy, over-refusal, must_contain
python scripts/eval.py --json data/eval/r.json
python scripts/eval.py --fail-under-hit 0.65 # CI gate; docs/09 phase 0 threshold
```

Measured baseline on this repository (45 items, top_k=5, 39 scored + 6 refusal cases):

| Metric | Value | Note |
|---|---|---|
| hit@5 | 1.000 | expected document present for every scored item |
| recall@5 | 0.987 | one item expects two documents but surfaces one |
| MRR | 1.000 | the expected document is always rank 1 |
| deprecated as top | 0.000 | counted only when a stale page beats the expected one; three legacy questions legitimately expect legacy pages |
| citation coverage | 1.000 | share of non-refusal answers carrying valid citations |
| refusal accuracy | 0.833 | 5 of the 6 refusal cases declined; the miss (g45) answered with a cited "this is your business code, here is the platform-side requirement" |
| over-refusal | 0.000 | no answerable question was refused |
| must_contain | 0.846 | literal facts present in the generated answer; varies ~1 point between runs at temperature 0.2, so use it as a trend, not a gate |

Read the retrieval numbers with suspicion: the golden-set questions were written against this 23-document corpus,
and `docs/08 §2.1` explicitly forbids that. hit@5 = 1.000 proves the pipeline does not bury a known answer; it
does not prove real user phrasing is recallable. Replacing these items with questions mined from closed tickets is
the highest-value evaluation work left.

The first run also found a real defect: the model declining in prose (`这个问题我无法回答`) left
`Answer.refused` False, so a refusal carrying citations scored as *strong* evidence - confidence, the Jira gate
and the refusal-rate metric were all wrong. `answer.py` now detects a decline in the opening sentence
(`_looks_like_refusal`) and sets `refused=True, reason="the model judged the material insufficient"`. Detection is
a phrase list by necessity, so it is measured rather than assumed, in two passes: the first widening matched
`无法给出` and refused g32 ("give me the full error-code table"), which is a partial answer followed by the rows it
could confirm; the final list keeps first-person forms plus explicit document-coverage phrases, and refusal
accuracy went 0.000 → 0.833 with over-refusal at 0.000.

`python -m unittest discover -s tests` gives `Ran 315 tests ... OK (skipped=2)` in about 21 seconds, fully
offline; `tests/fake_gateway.py` and `tests/fake_jira.py` are real HTTP servers, so the LLM, embedding, rerank and
Jira clients are exercised over the wire. Coverage by module: ingest gates (`test_ingest.py`), secrets layering
(`test_secrets.py`), recall and vector degradation (`test_retrieval.py`, `test_vector_recall.py`), embeddings
(`test_embeddings.py`), the three tiers (`test_rerank_tiers.py`, `test_l3_rerank.py`,
`test_capability_pipeline.py`), answering (`test_answer.py`), API contract (`test_api.py`), storage
(`test_store.py`), Jira (`test_jira_*.py`), client error taxonomy (`test_llm_client.py`). The two skips are the
PostgreSQL branch, which needs a live database.

To add a regression case: for a behaviour change, add an entry to `expectations.yaml` and mirror it in
`test_ingest.py` or `test_retrieval.py` - both must change together, which prevents "tests green, pipeline wrong".
For a new question type, add an item to `golden-set.yaml` (`id`, `question`, `intent`, `domain`, `expected_docs`,
`must_contain`; `must_refuse: true` with empty `expected_docs` for refusal), keeping `must_contain` to
deterministic tokens. Then run `check_fixtures.py` (it rejects tokens not literally present) and the unit tests.
Per `testdata/README.md`, never edit fixtures to make a test pass.

## 16. Roadmap, risks, open questions

Roadmap (`docs/09`), with measurable exits: phase 0 feasibility - recall >= 65% and a reproducible baseline (two
runs within 2 points); phase 1 MVP (F-01..F-06) - recall >= 85%, citation coverage >= 95%, correct refusal >= 85%,
over-refusal < 8%, index lag < 24 h; phase 2 troubleshooting and tenant-private knowledge - troubleshooting
accuracy >= 70%, zero cross-tenant leakage; phase 3 feedback loop - every negative signal attributable to a stage;
phase 4 closed loop - same-category tickets down 30% quarter over quarter (the final KPI).

Where the repository is narrower than the design:

| # | Gap | Impact |
|---|---|---|
| 1 | Gateway capabilities unconfirmed (Q3) | Handled by probing, three tiers and a pluggable vector channel: an answer, not a resolved fact |
| 2 | Single-writer Jira queue (JSONL plus in-process lock) | Multi-instance needs a shared volume or a PostgreSQL queue; concurrent syncs lose updates |
| 3 | No authentication or authorisation in process | Must sit behind the platform gateway |
| 4 | Tenant isolation is design-only | Header validated and audited, but no tenant partition, SQL predicate or RLS; F-07 unimplemented |
| 5 | Citation URLs are placeholders | Not `path@commit` deep links, which `docs/04` section 6.3 and F-05 require |
| 6 | Ingestion is a full rebuild | No content hash, incremental diff, rename detection, tombstone, link-integrity or drift check |
| 7 | Retrieval is a linear scan over an in-memory list | Fine at 155 chunks, wrong at scale; `SearchIndex` is the seam for pgvector plus GIN |
| 8 | No streaming | Design specifies SSE with citations before the first token; the API returns one JSON document |
| 9 | No output-side scrubber | URL stripping, PII detection and prompt-leak detection from `docs/06` section 6 are absent |
| 10 | No metrics, tracing or alerting | Signals exist in responses and JSONL; `docs/08` thresholds have no implementation |
| 11 | Design/code stack divergence | Design: FastAPI, SQLAlchemy/asyncpg, pgvector, React 19. Code: `http.server`, `urllib`, optional `psycopg`, one HTML file |
| 12 | Open platform questions (Q2, Q4-Q8) | GitHub access mode, tenant claim in SSO tokens, CronJob permission, monorepo vs multi-repo, tenant uploads, hostname mapping to an external model |

Accepted residual risk: prompt injection cannot be fully eliminated. The design ensures a successful injection is
not an incident - no tools, citation-checked output, every conclusion attributable to a chunk, and knowledge-base
writes going through normal document review. That is a reasoned position, not a proof.

## 17. Repository map and document index

```text
support_assistant/   api.py  answer.py  ingest.py  retrieval.py  embeddings.py
                     vector_index.py  settings.py
  llm/               chat client, model and endpoint config
  rerank/            capability, l1, l2, l3, pipeline, factory, types
  store/             Store protocol, json_store, pg_store, schema.sql
  jira/              client, triage, confidence, queue, service
  conversation/      store (transcripts), context (follow-up resolution)
scripts/             build_index, build_vectors, ask, serve, jira, smoke_deepseek
web/index.html       single-file UI (no build, no CDN)
config/              settings.example.yaml, secrets.example.yaml
testdata/            corpus, adversarial, scenarios, golden, tools/check_fixtures.py
tests/               315 offline tests plus fake LLM gateway and fake Jira
docs/                design documents (Chinese, by design)
docs/en/README.md    this document
docs/pitch/          English sales pitch
```

The Chinese documents are Chinese **on purpose**: they are the design record and review artifact, and translating
them would fork the source of truth. This document is the code-verified functional description and takes
precedence where the two disagree about what the code does.

| Document | Content |
|---|---|
| `docs/README.md` | One-page conclusions, index, three-minute architecture |
| `docs/01-context-and-requirements.md` | Pain points, personas, knowledge assets, F/NFR, scope, success metrics |
| `docs/02-architecture.md` | Principles, context and container views, key flows, topology, failure matrix |
| `docs/03-tech-selection.md` | Selection criteria, comparisons, rejected options, dependency budget, CVE SLA, ADRs |
| `docs/04-data-model.md` | DDL, visibility model, hybrid-retrieval SQL, index version switching, contracts, capacity |
| `docs/05-ingestion.md` | Incremental discovery, secret gate, MDX, code scope, staleness, chunking, cost, tickets |
| `docs/06-retrieval-and-answering.md` | Query understanding, troubleshooting path, assembly, prompt, citations, degradation |
| `docs/07-security.md` | Identity, three-layer isolation, four-layer injection defence, redaction, supply chain, ticket gates |
| `docs/08-operations-and-eval.md` | Observability, golden-set construction from real tickets, gates, cost, runbook |
| `docs/09-roadmap-and-risks.md` | Phases and exit conditions, first code path, risk register, Q1-Q8, anti-patterns |
| `docs/10-model-capability-layer.md` | Probes, capability matrix, three tiers, dimension coupling, degradation, evaluation |
| `docs/learning/README.md` | Principle-oriented explainers: LLM mechanics, prompting, RAG, accuracy, evaluation |
| `testdata/README.md` | Fixture inventory, canonical terminology, deliberate test arrangements, CI usage |
| `docs/architecture-report/architecture-report.html` | Single-file management report, no external dependencies |
