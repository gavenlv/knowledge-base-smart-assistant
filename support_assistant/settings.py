"""配置加载。

优先级（后者覆盖前者）：内置默认值 < ``config/settings.example.yaml`` < ``config/settings.local.yaml``
< ``config/secrets.yaml``（只放密钥）< 环境变量。

**所有 API Key 集中在一个文件**：``config/secrets.yaml``。启动时由本模块读取一次，再注入到
LLM / 嵌入 / rerank 三个端点配置里。它已被 .gitignore 忽略；模板 ``config/secrets.example.yaml``
可提交且值必须为空。环境变量仍可覆盖（CI/容器/临时排查），路径可用 ``SA_SECRETS`` 改写。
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
    """集中管理的端点密钥。只保存值，不参与任何其他配置。

    单独成文件而不是塞进 settings.local.yaml 的三个理由：
    1. 换 Key 只改一处，不会出现「LLM 换了、嵌入还是旧 Key」这种半更新状态；
    2. 泄露面更小：密钥文件的读写权限、备份与挂载方式可以和普通配置分开处理；
    3. 容器部署时可以用 ``SA_SECRETS`` 指向挂载的 secret，不需要覆盖整份配置。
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
        """给启动日志用：只报告「有没有」，不报告值。"""
        return {
            "llm": bool(self.llm_api_key),
            "embed": bool(self.embed_api_key),
            "rerank": bool(self.rerank_api_key),
            "jira": bool(self.jira_api_token),
        }


def _load_secrets(path: Path) -> SecretsSettings:
    """读取密钥文件。

    文件不存在是正常情况（完全可以用环境变量）；存在但格式不对则**直接失败**：
    带着半个 Key 启动，故障会推迟到第一次调用才暴露，且错误信息往往只有 401，
    排查成本远高于启动时报一行「密钥文件解析失败」。
    """
    if not path.exists():
        return SecretsSettings()

    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (yaml.YAMLError, OSError) as exc:
        # 不把解析器的原始信息带出来：它可能回显出错行（含密钥）
        raise ValueError(f"密钥文件无法解析：{path}（{type(exc).__name__}）") from None

    if not isinstance(loaded, Mapping):
        raise ValueError(f"密钥文件必须是 YAML 映射：{path}")

    llm = _section(loaded, "llm")
    embed = _section(loaded, "embed")
    rerank = _section(loaded, "rerank")
    jira = _section(loaded, "jira")
    return SecretsSettings(
        # 同时支持嵌套（与 settings 段一致）与扁平（单文件只放几行时更省事）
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
            # 环境变量优先于密钥文件/配置：临时排查时不必改文件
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
    # 向量路开关。true 不等于「一定用向量」：还需要嵌入端点可用且向量索引存在，
    # 否则 SearchService 自动跳过并打点（docs/10 §3）。
    vector: bool = True


@dataclass(frozen=True)
class EmbedSettings:
    """嵌入端点配置。

    默认关闭：Q3 未确认网关是否提供 ``/embeddings``，默认开启会让每次检索都多一次必然失败的调用。
    拿到端点信息后把 ``enabled`` 置 true、填好 ``base_url``/``model``，再跑
    ``python scripts/build_vectors.py`` 即可；在此之前系统行为与三路召回版本完全一致。
    """

    enabled: bool = False
    base_url: str = ""
    model: str = "text-embedding-3-small"
    api_key: str = ""
    timeout_s: float = 10.0
    batch_size: int = 32
    # 0 = 自动推断；已知时强制校验，避免维度不同的向量硬算（docs/10 §2.3）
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
    """持久化配置。

    ``kind=json`` 是默认值：本地与 CI 不需要任何服务就能跑；
    ``kind=pg`` 需要额外安装 ``psycopg`` 并给出 DSN，缺失时启动直接报错而不是静默退化成内存。
    """

    kind: str = "json"
    root: Path = PROJECT_ROOT / "data" / "store"
    dsn: str = ""
    schema_path: Path = PROJECT_ROOT / "support_assistant" / "store" / "schema.sql"


@dataclass(frozen=True)
class ApiSettings:
    host: str = "127.0.0.1"
    port: int = 8080
    # 查询与请求体上限来自 docs/07：所有外部输入都要有硬边界，否则一次大请求就能拖垮单进程
    max_body_bytes: int = 32 * 1024
    max_query_chars: int = 2000
    default_top_k: int = 8
    max_top_k: int = 30
    static_dir: Path = PROJECT_ROOT / "web"
    # 租户只能来自已验签的接入层写入的请求头，绝不接受请求体字段（docs/04 §3）
    tenant_header: str = "X-Tenant-Id"


@dataclass(frozen=True)
class JiraSettings:
    """Jira 工单对接配置。

    默认关闭且 ``auto_send`` 默认 False：接入外部系统并且能自动对外发言，
    必须由使用者明确打开两道开关，否则只生成草稿等待人工确认（docs/07）。
    """

    enabled: bool = False
    base_url: str = ""
    # basic = Cloud（email + API Token）；bearer = Server/DC 的 Personal Access Token；none 仅用于内网测试
    auth: str = "basic"
    email: str = ""
    # 密钥来自 config/secrets.yaml 的 jira.api_token（或环境变量 JIRA_API_TOKEN）；
    # repr=False 避免异常日志把整份配置打印出来时带上 token
    api_token: str = field(default="", repr=False)
    api_version: int = 2
    # 留空则由 projects 生成默认 JQL；两者都为空则无法同步
    jql: str = ""
    projects: tuple[str, ...] = ()
    max_results: int = 10
    # 自动回复总开关。即使为 true，也只对 projects 白名单里的项目生效
    auto_send: bool = False
    # 自动发送前的最低要求：引用数、正文长度上限、是否禁止以废弃文档为主要依据
    min_citations: int = 1
    max_draft_chars: int = 4000
    require_no_deprecated: bool = True
    # 发送成功后给工单打的标签（留空则不写标签，只需评论权限）
    mark_label: str = ""
    queue_path: Path = PROJECT_ROOT / "data" / "jira" / "drafts.jsonl"
    # 运行期开关的持久化位置：界面/接口 toggle 后的状态存这里，重启后保持
    state_path: Path = PROJECT_ROOT / "data" / "jira" / "state.json"
    tenant_id: str = ""
    timeout_s: float = 15.0

    @property
    def configured(self) -> bool:
        """凭据与地址齐全，可以装配客户端（与是否打开无关）。"""
        if not self.base_url.strip():
            return False
        # 缺 token 时不装配 Jira：让服务以「工单未启用」运行，而不是每次同步都 401
        return self.auth == "none" or bool(self.api_token.strip())

    @property
    def active(self) -> bool:
        """配置层面的初始状态；运行期可被 toggle 改写（见 JiraService.is_enabled）。"""
        return self.enabled and self.configured

    def resolved_jql(self) -> str:
        if self.jql.strip():
            return self.jql.strip()
        if self.projects:
            projects = ", ".join(project for project in self.projects)
            # 只取未完成工单；按更新时间升序，先处理久未响应的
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
    # docs/06 §4：单文档最多 3 段，避免一篇长文档垄断全部引用槽
    max_chunks_per_doc: int = 3
    # docs/06 §4：近重复段落去重阈值（词集合 Jaccard）
    dedup_threshold: float = 0.9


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
            return "<未配置>"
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
        env = os.environ

        # 密钥文件先读、后注入：所有端点用的是同一份「当前密钥」，不会出现只更新了一半的情况
        secrets_path = Path(env.get("SA_SECRETS") or SECRETS_PATH)
        secrets = _load_secrets(secrets_path)

        # LLM：环境变量 > secrets > settings（settings 里的 api_key 仅作向后兼容）
        llm_api_key = secrets.llm_api_key or str(llm.get("api_key") or "")
        # 嵌入：环境变量 > 专用 secrets > settings > 复用 LLM 的 Key（多数网关同一套鉴权）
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
            ),
            embed=EmbedSettings(
                enabled=_env_bool("EMBED_ENABLED", bool(embed.get("enabled", False))),
                # 留空则复用 llm.base_url：多数公司网关与 chat 同域，少配一项就少一处配错
                base_url=str(_env_str("EMBED_BASE_URL") or embed.get("base_url") or llm.get("base_url", LLMSettings.base_url)),
                model=str(_env_str("EMBED_MODEL") or embed.get("model", default_embed.model)),
                # 统一来自上面算好的 embed_api_key（secrets 优先，未单独配则复用 LLM Key）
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
                min_citations=int(jira.get("min_citations", 1)),
                max_draft_chars=int(jira.get("max_draft_chars", 4000)),
                require_no_deprecated=bool(jira.get("require_no_deprecated", True)),
                mark_label=str(jira.get("mark_label", "")),
                queue_path=resolve(jira.get("queue_path"), default_jira.queue_path),
                state_path=resolve(jira.get("state_path"), default_jira.state_path),
                tenant_id=str(jira.get("tenant_id", "")),
                timeout_s=float(jira.get("timeout_s", 15)),
            ),
            secrets=secrets,
            source_path=candidate if candidate.exists() else None,
        )
