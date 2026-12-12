"""Configuration loading.

Precedence (later overrides earlier): built-in defaults < ``config/settings.example.yaml``
< ``config/settings.local.yaml`` < ``config/secrets.yaml`` (secrets only) < environment variables.

**All API keys live in a single file**: ``config/secrets.yaml``. It is read once at startup by this
module and then injected into the LLM / embedding / rerank endpoint configs. That file is gitignored;
the template ``config/secrets.example.yaml`` is committed and must keep empty values. Environment
variables still win (CI, containers, ad-hoc debugging), and the path can be overridden with
``SA_SECRETS``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml

from .embeddings import EmbeddingConfig
from .llm.config import ModelConfig, RerankEndpointConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.local.yaml"
EXAMPLE_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.example.yaml"
SECRETS_PATH = PROJECT_ROOT / "config" / "secrets.yaml"


def _merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = _merge(dict(result[key]), value)
        else:
            result[key] = value
    return result


def _section(data: Mapping[str, Any], *keys: str) -> Mapping[str, Any]:
    node: Any = data
    for key in keys:
        node = (node or {}).get(key) if isinstance(node, Mapping) else None
    return node if isinstance(node, Mapping) else {}


def _env_str(name: str) -> str:
    return os.environ.get(name, "").strip()


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class SecretsSettings:
    """Centrally managed endpoint secrets. Values only; nothing else is configured here.

    Three reasons to keep secrets in their own file instead of inlining them in settings.local.yaml:
    1. Rotating a key touches one place, so you cannot end up half-updated (new LLM key, stale
       embedding key);
    2. Smaller blast radius: file permissions, backups and mount strategy for the secret file can be
       handled separately from ordinary config;
    3. Container deployments can point ``SA_SECRETS`` at a mounted secret without overriding the
       whole config.
    """

    llm_api_key: str = ""
    embed_api_key: str = ""
    rerank_api_key: str = ""
    jira_api_token: str = ""
    source_path: Path | None = None

    @property
    def loaded(self) -> bool:
        return self.source_path is not None

    def present(self) -> dict[str, bool]:
        """For startup logging: reports presence only, never values."""
        return {
            "llm": bool(self.llm_api_key),
            "embed": bool(self.embed_api_key),
            "rerank": bool(self.rerank_api_key),
            "jira": bool(self.jira_api_token),
        }


def _load_secrets(path: Path) -> SecretsSettings:
    """Read the secrets file.

    A missing file is normal (environment variables are enough); a file that exists but does not
    parse **fails immediately**: starting up with a half-loaded key merely defers the failure to the
    first call, where the only signal is usually a bare 401 - far more expensive to debug than one
    line at startup saying the secrets file could not be parsed.
    """
    if not path.exists():
        return SecretsSettings()

    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (yaml.YAMLError, OSError) as exc:
        # Do not surface the parser's original message: it may echo the offending line (with a key)
        raise ValueError(f"cannot parse secrets file: {path} ({type(exc).__name__})") from None

    if not isinstance(loaded, Mapping):
        raise ValueError(f"secrets file must be a YAML mapping: {path}")

    llm = _section(loaded, "llm")
    embed = _section(loaded, "embed")
    rerank = _section(loaded, "rerank")
    jira = _section(loaded, "jira")
    return SecretsSettings(
        # Accept both nested (consistent with the settings sections) and flat (less typing when the
        # file only holds a few lines)
        llm_api_key=str(llm.get("api_key") or loaded.get("llm_api_key") or "").strip(),
        embed_api_key=str(embed.get("api_key") or loaded.get("embed_api_key") or "").strip(),
        rerank_api_key=str(rerank.get("api_key") or loaded.get("rerank_api_key") or "").strip(),
        jira_api_token=str(jira.get("api_token") or loaded.get("jira_api_token") or "").strip(),
        source_path=path,
    )


@dataclass(frozen=True)
class LLMSettings:
    base_url: str = "https://api.deepseek.com/v1"
    model: str = "deepseek-chat"
    api_key: str = ""
    timeout_s: float = 60.0
    json_mode: bool = True

    def resolved_api_key(self, override_env: tuple[str, ...] = ("LLM_API_KEY", "DEEPSEEK_API_KEY")) -> str:
        for name in override_env:
            value = os.environ.get(name, "").strip()
            if value:
                return value
        return self.api_key.strip()

    def to_model_config(self, timeout_s: float | None = None) -> ModelConfig:
        return ModelConfig(
            model=self.model,
            base_url=self.base_url,
            api_key=self.resolved_api_key(),
            timeout_s=self.timeout_s if timeout_s is None else timeout_s,
            json_mode=self.json_mode,
        )


@dataclass(frozen=True)
class L1Settings:
    url: str = ""
    model: str = "bge-reranker"
    api_key: str = ""
    timeout_s: float = 1.5
    top_n: int = 12
    score_direction: str = "higher"

    @property
    def enabled(self) -> bool:
        return bool(self.url.strip())

    def to_endpoint_config(self) -> RerankEndpointConfig | None:
        if not self.enabled:
            return None
        return RerankEndpointConfig(
            url=self.url,
            model=self.model,
            # The environment wins over the secrets file / config: no file edit needed when debugging
            api_key=os.environ.get("RERANK_API_KEY", "").strip() or self.api_key,
            timeout_s=self.timeout_s,
            top_n=self.top_n,
            score_direction=self.score_direction,
        )


@dataclass(frozen=True)
class L2Settings:
    enabled: bool = True
    timeout_s: float = 3.0
    shortlist: int = 30
    max_chars: int = 160
    retries: int = 1


@dataclass(frozen=True)
class RetrievalSettings:
    top_k: int = 8
    candidate_k: int = 40
    rrf_k: int = 60
    identifier: bool = True
    keyword: bool = True
    trigram: bool = True
    # Vector-recall switch. true does not mean "vectors are always used": the embedding endpoint must
    # also be reachable and a vector index must exist, otherwise SearchService skips it and records
    # an event (docs/10 §3).
    vector: bool = True


@dataclass(frozen=True)
class EmbedSettings:
    """Embedding endpoint config.

    Off by default: whether the gateway exposes ``/embeddings`` is unconfirmed, and enabling it by
    default would add one guaranteed-to-fail call to every search. Once the endpoint is known, set
    ``enabled`` to true, fill in ``base_url``/``model`` and run ``python scripts/build_vectors.py``;
    until then behaviour is identical to the three-way lexical version.
    """

    enabled: bool = False
    base_url: str = ""
    model: str = "text-embedding-3-small"
    api_key: str = ""
    timeout_s: float = 10.0
    batch_size: int = 32
    # 0 = infer automatically; when known it is enforced, so vectors of the wrong dimension are never
    # silently compared (docs/10 §2.3)
    dim: int = 0
    index_path: Path = PROJECT_ROOT / "data" / "index" / "vectors.json"

    @property
    def active(self) -> bool:
        return self.enabled and bool(self.base_url.strip()) and bool(self.model.strip())

    def resolved_api_key(self) -> str:
        return os.environ.get("EMBED_API_KEY", "").strip() or self.api_key.strip()

    def to_embed_config(self) -> EmbeddingConfig:
        return EmbeddingConfig(
            model=self.model,
            base_url=self.base_url,
            api_key=self.resolved_api_key(),
            timeout_s=self.timeout_s,
            batch_size=self.batch_size,
            dim=self.dim,
        )


@dataclass(frozen=True)
class StoreSettings:
    """Persistence config.

    ``kind=json`` is the default, so local runs and CI need no external service;
    ``kind=pg`` requires ``psycopg`` plus a DSN and fails at startup when either is missing instead
    of silently degrading to in-memory storage.
    """

    kind: str = "json"
    root: Path = PROJECT_ROOT / "data" / "store"
    dsn: str = ""
    schema_path: Path = PROJECT_ROOT / "support_assistant" / "store" / "schema.sql"


@dataclass(frozen=True)
class ApiSettings:
    host: str = "127.0.0.1"
    port: int = 8080
    # Query and body limits come from docs/07: every external input needs a hard boundary, otherwise a
    # single large request can stall the single-process server
    max_body_bytes: int = 32 * 1024
    max_query_chars: int = 2000
    default_top_k: int = 8
    max_top_k: int = 30
    static_dir: Path = PROJECT_ROOT / "web"
    # The tenant may only come from a request header written by the authenticated gateway, never from
    # a request body field (docs/04 §3)
    tenant_header: str = "X-Tenant-Id"


@dataclass(frozen=True)
class JiraSettings:
    """Jira ticket integration config.

    Off by default, with ``auto_send`` also False: connecting to an external system that can speak to
    customers requires the operator to flip two explicit switches, otherwise the system only produces
    drafts and waits for human confirmation (docs/07).
    """

    enabled: bool = False
    base_url: str = ""
    # basic = Cloud (email + API token); bearer = Server/DC personal access token; none is for a fake
    # internal service only
    auth: str = "basic"
    email: str = ""
    # The token comes from config/secrets.yaml (jira.api_token) or the JIRA_API_TOKEN env var;
    # repr=False keeps the token out of logs that print the whole config on error
    api_token: str = field(default="", repr=False)
    api_version: int = 2
    # Empty means the default JQL is derived from projects; when both are empty, sync is impossible
    jql: str = ""
    projects: tuple[str, ...] = ()
    max_results: int = 10
    # Master switch for automatic replies. Even when true it only applies to projects in the allowlist
    auto_send: bool = False
    # Minimum confidence (0..1, see jira/confidence.py) before a draft may be sent without a human.
    # Separate from the boolean gates: a draft must satisfy both. 0.70 lets a solid draft from an
    # L3-only deployment through; raise it to 0.75+ when only "high" drafts may be sent. Note this is
    # policy, not the level label - levels stay fixed at 0.75/0.50 inside confidence.py
    auto_send_min_confidence: float = 0.70
    # Minimum requirements before an automatic send: citation count, body length cap, and whether the
    # draft may lean primarily on deprecated documents
    min_citations: int = 1
    max_draft_chars: int = 4000
    require_no_deprecated: bool = True
    # Label applied to the ticket after a successful send (leave empty to skip labels and need only
    # comment permission)
    mark_label: str = ""
    queue_path: Path = PROJECT_ROOT / "data" / "jira" / "drafts.jsonl"
    # Where the runtime switch is persisted: the state toggled from the UI/API lives here and survives
    # restarts
    state_path: Path = PROJECT_ROOT / "data" / "jira" / "state.json"
    tenant_id: str = ""
    timeout_s: float = 15.0

    @property
    def configured(self) -> bool:
        """Credentials and URL are complete, so a client can be assembled (independent of the switch)."""
        if not self.base_url.strip():
            return False
        # Without a token, do not assemble Jira at all: run in "tickets not enabled" mode instead of
        # returning 401 on every sync
        return self.auth == "none" or bool(self.api_token.strip())

    @property
    def active(self) -> bool:
        """Initial state from config; the runtime toggle can override it (see JiraService.is_enabled)."""
        return self.enabled and self.configured

    def resolved_jql(self) -> str:
        if self.jql.strip():
            return self.jql.strip()
        if self.projects:
            projects = ", ".join(project for project in self.projects)
            # Unfinished tickets only; oldest update first, so long-unanswered tickets come first
            return f"project in ({projects}) AND statusCategory != Done ORDER BY updated ASC"
        return ""


@dataclass(frozen=True)
class IngestSettings:
    root: Path = PROJECT_ROOT / "testdata"
    docs_root: Path = PROJECT_ROOT / "testdata" / "corpus" / "docs"
    adversarial_root: Path = PROJECT_ROOT / "testdata" / "adversarial"
    index_path: Path = PROJECT_ROOT / "data" / "index" / "index.json"
    max_chunk_chars: int = 1200
    min_chunk_chars: int = 80


@dataclass(frozen=True)
class AnswerSettings:
    max_context_chars: int = 6000
    max_tokens: int = 900
    temperature: float = 0.2
    min_candidates: int = 1
    # docs/06 §4: at most 3 chunks per document, so one long document cannot monopolise every slot
    max_chunks_per_doc: int = 3
    # docs/06 §4: near-duplicate threshold (term-set Jaccard)
    dedup_threshold: float = 0.9
    # How many earlier turns are shown to the model so it can resolve "it" / "that field". Facts
    # must still come from the material; history only disambiguates references.
    history_turns: int = 4


@dataclass(frozen=True)
class ChatSettings:
    """Conversation memory.

    On by default: it needs no external service, and a support assistant that forgets the previous
    sentence forces the user to retype context that both sides already have. Turn it off to keep the
    service stateless (the endpoint then behaves like ``/v1/ask`` plus a generated id).
    """

    enabled: bool = True
    root: Path = PROJECT_ROOT / "data" / "chat"
    # Turns sent to the model as history; larger costs tokens on every turn
    history_turns: int = 4
    # Turns kept on disk per conversation; older ones are dropped on append
    max_turns: int = 50
    # Rewrite follow-ups with one small model call; without a key the deterministic carry-over runs
    rewrite: bool = True
    # A follow-up rewrite is a search query, not an answer: keep it short so it cannot drift
    max_rewrite_chars: int = 300
    timeout_s: float = 8.0


@dataclass(frozen=True)
class Settings:
    llm: LLMSettings = field(default_factory=LLMSettings)
    rerank_l1: L1Settings = field(default_factory=L1Settings)
    rerank_l2: L2Settings = field(default_factory=L2Settings)
    retrieval: RetrievalSettings = field(default_factory=RetrievalSettings)
    ingest: IngestSettings = field(default_factory=IngestSettings)
    answer: AnswerSettings = field(default_factory=AnswerSettings)
    embed: EmbedSettings = field(default_factory=EmbedSettings)
    store: StoreSettings = field(default_factory=StoreSettings)
    api: ApiSettings = field(default_factory=ApiSettings)
    jira: JiraSettings = field(default_factory=JiraSettings)
    chat: ChatSettings = field(default_factory=ChatSettings)
    secrets: SecretsSettings = field(default_factory=SecretsSettings)
    source_path: Path | None = None

    @property
    def api_key(self) -> str:
        return self.llm.resolved_api_key()

    @property
    def has_api_key(self) -> bool:
        return bool(self.api_key)

    def masked_api_key(self) -> str:
        key = self.api_key
        if not key:
            return "<not configured>"
        if len(key) <= 8:
            return "*" * len(key)
        return f"{key[:4]}...{key[-4:]}"

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Settings":
        candidate = Path(path) if path else Path(os.environ.get("SA_SETTINGS") or DEFAULT_CONFIG_PATH)
        if not candidate.exists() and path is None:
            candidate = EXAMPLE_CONFIG_PATH

        data: dict[str, Any] = {}
        if candidate.exists():
            loaded = yaml.safe_load(candidate.read_text(encoding="utf-8")) or {}
            if isinstance(loaded, Mapping):
                data = dict(loaded)

        llm = _section(data, "llm")
        l1 = _section(data, "rerank", "l1")
        l2 = _section(data, "rerank", "l2")
        retrieval = _section(data, "retrieval")
        recall = _section(data, "retrieval", "recall")
        ingest = _section(data, "ingest")
        answer = _section(data, "answer")
        embed = _section(data, "embed")
        store = _section(data, "store")
        api = _section(data, "api")
        jira = _section(data, "jira")
        chat = _section(data, "chat")

        def resolve(raw: Any, default: Path) -> Path:
            if not raw:
                return default
            value = Path(str(raw))
            return value if value.is_absolute() else PROJECT_ROOT / value

        default_ingest = IngestSettings()
        default_embed = EmbedSettings()
        default_store = StoreSettings()
        default_api = ApiSettings()
        default_jira = JiraSettings()
        default_chat = ChatSettings()
        env = os.environ

        # Read the secrets file first, inject afterwards: every endpoint sees the same "current key",
        # so a rotation can never be half-applied
        secrets_path = Path(env.get("SA_SECRETS") or SECRETS_PATH)
        secrets = _load_secrets(secrets_path)

        # LLM: environment > secrets > settings (api_key in settings is kept for backwards compat)
        llm_api_key = secrets.llm_api_key or str(llm.get("api_key") or "")
        # Embeddings: environment > dedicated secrets > settings > reuse the LLM key (most gateways
        # share one credential)
        embed_api_key = (
            _env_str("EMBED_API_KEY")
            or secrets.embed_api_key
            or str(embed.get("api_key") or "")
            or _env_str("LLM_API_KEY")
            or _env_str("DEEPSEEK_API_KEY")
            or secrets.llm_api_key
            or str(llm.get("api_key") or "")
        )
        rerank_api_key = secrets.rerank_api_key or str(l1.get("api_key") or "")
        jira_projects_raw = env.get("JIRA_PROJECTS") or jira.get("projects") or ()
        if isinstance(jira_projects_raw, str):
            jira_projects = tuple(part.strip() for part in jira_projects_raw.split(",") if part.strip())
        else:
            jira_projects = tuple(str(part).strip() for part in jira_projects_raw if str(part).strip())

        return cls(
            llm=LLMSettings(
                base_url=str(env.get("LLM_BASE_URL") or llm.get("base_url", LLMSettings.base_url)),
                model=str(env.get("LLM_MODEL") or llm.get("model", LLMSettings.model)),
                api_key=llm_api_key,
                timeout_s=float(env.get("LLM_TIMEOUT_S") or llm.get("timeout_s", 60)),
                json_mode=bool(llm.get("json_mode", True)),
            ),
            rerank_l1=L1Settings(
                url=str(l1.get("url") or ""),
                model=str(l1.get("model", "bge-reranker")),
                api_key=rerank_api_key,
                timeout_s=float(l1.get("timeout_s", 1.5)),
                top_n=int(l1.get("top_n", 12)),
                score_direction=str(l1.get("score_direction", "higher")),
            ),
            rerank_l2=L2Settings(
                enabled=bool(l2.get("enabled", True)),
                timeout_s=float(os.environ.get("L2_TIMEOUT_S") or l2.get("timeout_s", 3.0)),
                shortlist=int(l2.get("shortlist", 30)),
                max_chars=int(l2.get("max_chars", 160)),
                retries=int(l2.get("retries", 1)),
            ),
            retrieval=RetrievalSettings(
                top_k=int(retrieval.get("top_k", 8)),
                candidate_k=int(retrieval.get("candidate_k", 40)),
                rrf_k=int(retrieval.get("rrf_k", 60)),
                identifier=bool(recall.get("identifier", True)),
                keyword=bool(recall.get("keyword", True)),
                trigram=bool(recall.get("trigram", True)),
                vector=bool(recall.get("vector", True)),
            ),
            ingest=IngestSettings(
                root=resolve(ingest.get("root"), default_ingest.root),
                docs_root=resolve(ingest.get("docs_root"), default_ingest.docs_root),
                adversarial_root=resolve(ingest.get("adversarial_root"), default_ingest.adversarial_root),
                index_path=resolve(ingest.get("index_path"), default_ingest.index_path),
                max_chunk_chars=int(ingest.get("max_chunk_chars", 1200)),
                min_chunk_chars=int(ingest.get("min_chunk_chars", 80)),
            ),
            answer=AnswerSettings(
                max_context_chars=int(answer.get("max_context_chars", 6000)),
                max_tokens=int(answer.get("max_tokens", 900)),
                temperature=float(answer.get("temperature", 0.2)),
                min_candidates=int(answer.get("min_candidates", 1)),
                max_chunks_per_doc=int(answer.get("max_chunks_per_doc", 3)),
                dedup_threshold=float(answer.get("dedup_threshold", 0.9)),
                history_turns=int(answer.get("history_turns", 4)),
            ),
            embed=EmbedSettings(
                enabled=_env_bool("EMBED_ENABLED", bool(embed.get("enabled", False))),
                # Empty means reuse llm.base_url: most corporate gateways share one host for chat, so
                # one fewer field to get wrong
                base_url=str(_env_str("EMBED_BASE_URL") or embed.get("base_url") or llm.get("base_url", LLMSettings.base_url)),
                model=str(_env_str("EMBED_MODEL") or embed.get("model", default_embed.model)),
                # Always taken from the embed_api_key computed above (secrets win; otherwise reuse the
                # LLM key)
                api_key=embed_api_key,
                timeout_s=float(_env_str("EMBED_TIMEOUT_S") or embed.get("timeout_s", 10)),
                batch_size=int(embed.get("batch_size", 32)),
                dim=int(embed.get("dim", 0)),
                index_path=resolve(embed.get("index_path"), default_embed.index_path),
            ),
            store=StoreSettings(
                kind=str(_env_str("SA_STORE_KIND") or store.get("kind", "json")).lower(),
                root=resolve(store.get("root"), default_store.root),
                dsn=str(_env_str("SA_STORE_DSN") or os.environ.get("DATABASE_URL", "") or store.get("dsn", "")),
                schema_path=resolve(store.get("schema_path"), default_store.schema_path),
            ),
            api=ApiSettings(
                host=str(_env_str("SA_API_HOST") or api.get("host", "127.0.0.1")),
                port=int(_env_str("SA_API_PORT") or api.get("port", 8080)),
                max_body_bytes=int(api.get("max_body_bytes", 32 * 1024)),
                max_query_chars=int(api.get("max_query_chars", 2000)),
                default_top_k=int(api.get("default_top_k", 8)),
                max_top_k=int(api.get("max_top_k", 30)),
                static_dir=resolve(api.get("static_dir"), default_api.static_dir),
                tenant_header=str(api.get("tenant_header", default_api.tenant_header)),
            ),
            jira=JiraSettings(
                enabled=_env_bool("JIRA_ENABLED", bool(jira.get("enabled", False))),
                base_url=str(_env_str("JIRA_BASE_URL") or jira.get("base_url", "")).rstrip("/"),
                auth=str(_env_str("JIRA_AUTH") or jira.get("auth", "basic")).lower(),
                email=str(_env_str("JIRA_EMAIL") or jira.get("email", "")),
                api_token=str(_env_str("JIRA_API_TOKEN") or secrets.jira_api_token),
                api_version=int(_env_str("JIRA_API_VERSION") or jira.get("api_version", 2)),
                jql=str(_env_str("JIRA_JQL") or jira.get("jql", "")),
                projects=jira_projects,
                max_results=int(jira.get("max_results", 10)),
                auto_send=_env_bool("JIRA_AUTO_SEND", bool(jira.get("auto_send", False))),
                auto_send_min_confidence=float(jira.get("auto_send_min_confidence", 0.70)),
                min_citations=int(jira.get("min_citations", 1)),
                max_draft_chars=int(jira.get("max_draft_chars", 4000)),
                require_no_deprecated=bool(jira.get("require_no_deprecated", True)),
                mark_label=str(jira.get("mark_label", "")),
                queue_path=resolve(jira.get("queue_path"), default_jira.queue_path),
                state_path=resolve(jira.get("state_path"), default_jira.state_path),
                tenant_id=str(jira.get("tenant_id", "")),
                timeout_s=float(jira.get("timeout_s", 15)),
            ),
            chat=ChatSettings(
                enabled=_env_bool("SA_CHAT_ENABLED", bool(chat.get("enabled", True))),
                root=resolve(chat.get("root"), default_chat.root),
                history_turns=int(chat.get("history_turns", 4)),
                max_turns=int(chat.get("max_turns", 50)),
                rewrite=bool(chat.get("rewrite", True)),
                max_rewrite_chars=int(chat.get("max_rewrite_chars", 300)),
                timeout_s=float(chat.get("timeout_s", 8)),
            ),
            secrets=secrets,
            source_path=candidate if candidate.exists() else None,
        )
