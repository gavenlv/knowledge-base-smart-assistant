"""存储层：把「索引快照 + 审计事件」从检索代码里分出来。

两个实现，同一个接口：

| 实现 | 依赖 | 适用 | 数据位置 |
|---|---|---|---|
| ``JsonStore`` | 标准库 | 本地、CI、单实例 | ``data/store/*.jsonl`` + ``data/index/index.json`` |
| ``PgStore`` | ``psycopg``（可选） | 多实例、需要 SQL 查询与长期留痕 | PostgreSQL（``schema.sql``） |

为什么默认 JSON 而不是「先上 PG」：依赖预算是这个项目的硬约束（docs/03），
本地与回归测试不应该为了跑通一次检索而先起一个数据库。接口一致意味着切换到 PG
只改 ``store.kind`` 一个配置项，检索代码零改动。

PG 驱动缺失时**明确报错**而不是悄悄退回 JSON：生产上「以为写了库、其实写在本地文件」
是比启动失败严重得多的故障。
"""

from __future__ import annotations

from typing import Any, Mapping, Protocol, runtime_checkable

from ..settings import Settings


class StoreUnavailable(RuntimeError):
    """存储后端不可用（缺驱动、缺 DSN、schema 执行失败）。

    与检索的降级不同：检索可以没有向量，但审计留痕不能假装成功。
    """


@runtime_checkable
class Store(Protocol):
    kind: str

    def load_index(self) -> dict[str, Any] | None:
        ...

    def save_index(self, payload: Mapping[str, Any]) -> None:
        ...

    def documents(self, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        ...

    def count_documents(self) -> int:
        ...

    def record_search(self, event: Mapping[str, Any]) -> None:
        ...

    def record_feedback(self, feedback: Mapping[str, Any]) -> None:
        ...

    def close(self) -> None:
        ...


# 放在 StoreUnavailable 之后导入：pg_store 需要 ``from . import StoreUnavailable``，
# 若先导入子模块，这里定义的异常还没绑定到模块上。
from .json_store import JsonStore  # noqa: E402
from .pg_store import PgStore  # noqa: E402


def build_store(settings: Settings) -> Store:
    kind = settings.store.kind.strip().lower()
    if kind == "json":
        return JsonStore(settings.store.root, index_path=settings.ingest.index_path)
    if kind == "pg":
        return PgStore(settings.store.dsn, schema_path=settings.store.schema_path)
    raise StoreUnavailable(f"未知 store.kind：{settings.store.kind!r}（可选 json / pg）")


__all__ = ["JsonStore", "PgStore", "Store", "StoreUnavailable", "build_store"]
