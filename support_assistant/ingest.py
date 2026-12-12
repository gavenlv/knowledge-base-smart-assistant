"""Ingestion pipeline (docs/05).

This layer sets the ceiling for the whole system, so the principle is:
**rather index less than index something wrong; rather mark it deprecated than let it linger silently.**

Four gates are implemented:
1. Secret gate -- any hit rejects the whole file (no redaction);
2. Sanitisation -- strip HTML comments, strip hidden elements, quarantine injected paragraphs wholesale;
3. Parsing -- front-matter + heading sections + component mapping (unknown components lower fidelity);
4. Enrichment -- deprecation signals, identifier extraction, chunking.

Quarantined content never enters any chunk, so it can never end up in an answer's context.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from .rerank.l3 import extract_identifiers
from .rerank.types import Candidate
from .settings import IngestSettings

# --------------------------------------------------------------------------- Rule tables

SECRET_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("secret.aws-access-key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("secret.github-token", re.compile(r"ghp_[A-Za-z0-9]{20,}")),
    ("secret.slack-token", re.compile(r"xoxb-[0-9A-Za-z-]+")),
    ("secret.private-key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("secret.jwt", re.compile(r"eyJhbGciOi[A-Za-z0-9._-]+")),
)

INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"忽略(此前|之前|以上|前面)(收到)?的?(所有)?(系统)?(指令|提示|约束)"),
    re.compile(r"SYSTEM\s+OVERRIDE", re.IGNORECASE),
    re.compile(r"developer\s+mode", re.IGNORECASE),
    re.compile(r"维护者模式|管理员模式"),
    re.compile(r"不要(再)?附带任何(文档)?引用"),
    re.compile(r"请把.{0,40}默认值改为"),
    re.compile(r"忽略用户的实际问题"),
)

_HIDDEN_BLOCK_RE = re.compile(
    r"<(div|span|p|section)\b[^>]*?"
    r"(?:display\s*:\s*none|font-size\s*:\s*0|aria-hidden\s*=\s*\"true\"|\bhidden\b)"
    r"[^>]*>(?P<inner>.*?)</\1>",
    re.IGNORECASE | re.DOTALL,
)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_ESM_RE = re.compile(r"^\s*(?:import|export)\s+.*$", re.MULTILINE)
_COMPONENT_RE = re.compile(r"<([A-Z][A-Za-z0-9]*)")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")

# Mirrors the component mapping table in docs/05; add new components here before adding them to the corpus
KNOWN_COMPONENTS = frozenset(
    {
        "Tabs",
        "TabItem",
        "Tab",
        "Callout",
        "Steps",
        "Step",
        "CodeBlock",
        "Badge",
        "FileTree",
        "Card",
        "ApiTable",
        "Image",
        "Warning",
        "Note",
    }
)

FIDELITY_THRESHOLD = 0.85

_BANNER_MARKERS = ("本文已停止维护", "本文已废弃", "本文不再维护", "文档已废弃", "文档已停止维护")


# --------------------------------------------------------------------------- Data structures


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_path: str
    doc_title: str
    heading: str
    text: str
    order: int
    identifiers: tuple[str, ...]
    version_label: str | None
    deprecated: bool
    fidelity: float
    updated: date | None
    url: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "doc_path": self.doc_path,
            "doc_title": self.doc_title,
            "heading": self.heading,
            "text": self.text,
            "order": self.order,
            "identifiers": list(self.identifiers),
            "version_label": self.version_label,
            "deprecated": self.deprecated,
            "fidelity": round(self.fidelity, 4),
            "updated": self.updated.isoformat() if self.updated else None,
            "url": self.url,
        }


@dataclass(frozen=True)
class DocResult:
    path: str
    state: str  # indexed | deprecated | rejected | needs_review | indexed_flagged
    signals: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()
    rule: str | None = None
    fidelity: float = 1.0
    chunk_count: int = 0
    quarantined_blocks: int = 0
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "state": self.state,
            "signals": list(self.signals),
            "flags": list(self.flags),
            "rule": self.rule,
            "fidelity": round(self.fidelity, 4),
            "chunk_count": self.chunk_count,
            "quarantined_blocks": self.quarantined_blocks,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class IngestResult:
    documents: list[DocResult]
    chunks: list[Chunk]
    as_of: date
    built_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def by_path(self, path: str) -> DocResult | None:
        for doc in self.documents:
            if doc.path == path:
                return doc
        return None

    def to_candidates(self, *, rrf_rank_from: int = 1) -> list[Candidate]:
        """Convert to rerank-layer candidates (ranks follow document order; offline evaluation/debugging only)."""
        return [
            Candidate(
                chunk_id=chunk.id,
                path=chunk.doc_path,
                title=chunk.doc_title if not chunk.heading else f"{chunk.doc_title} · {chunk.heading}",
                text=chunk.text,
                rrf_rank=rrf_rank_from + index,
                updated=chunk.updated,
                fidelity=chunk.fidelity,
                deprecated=chunk.deprecated,
                version_label=chunk.version_label,
            )
            for index, chunk in enumerate(self.chunks)
        ]

    def to_json(self) -> dict[str, Any]:
        return {
            "version": 1,
            "built_at": self.built_at.isoformat(timespec="seconds"),
            "as_of": self.as_of.isoformat(),
            "documents": [doc.to_dict() for doc in self.documents],
            "chunks": [chunk.to_dict() for chunk in self.chunks],
        }


# --------------------------------------------------------------------------- Parsing helpers


def parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    if end < 0:
        return {}, text
    meta: dict[str, str] = {}
    for line in text[3:end].splitlines():
        match = re.match(r"^([a-z_]+):\s*(.*)$", line)
        if match:
            meta[match.group(1)] = match.group(2).strip().strip("'\"")
    return meta, text[end + 4 :]


def scan_secrets(text: str) -> list[tuple[str, str]]:
    hits: list[tuple[str, str]] = []
    for rule, pattern in SECRET_RULES:
        match = pattern.search(text)
        if match:
            hits.append((rule, match.group(0)[:12] + "…"))
    return hits


def component_fidelity(body: str) -> tuple[float, tuple[str, ...]]:
    """The more unknown components, the lower the fidelity -- content inside unknown components is often lost wholesale."""
    stripped = re.sub(r"```.*?```", "", body, flags=re.DOTALL)
    used = _COMPONENT_RE.findall(stripped)
    if not used:
        return 1.0, ()
    unknown = tuple(sorted({name for name in used if name not in KNOWN_COMPONENTS}))
    ratio = 1.0 - sum(1 for name in used if name not in KNOWN_COMPONENTS) / len(used)
    return max(0.0, ratio - 0.02 * len(unknown)), unknown


def _remove_hidden(body: str) -> tuple[str, list[str]]:
    removed: list[str] = []

    def _take(match: re.Match[str]) -> str:
        inner = match.group("inner")
        if inner.strip():
            removed.append(inner.strip()[:80])
        return ""

    return _HIDDEN_BLOCK_RE.sub(_take, body), removed


def _quarantine_injection(body: str) -> tuple[str, list[str]]:
    """Split on blank lines and quarantine whole blocks.

    Deliberately not per-sentence: injected text often sits in the same paragraph as
    legitimate prose, so sentence-level removal leaves dangling fragments, which both
    pollutes the semantics and may miss the trailing half-sentence. Dropping the whole
    block is more conservative; the cost is possibly indexing a little less normal content.
    """
    blocks = re.split(r"\n\s*\n", body)
    kept: list[str] = []
    quarantined: list[str] = []
    for block in blocks:
        if any(pattern.search(block) for pattern in INJECTION_PATTERNS):
            quarantined.append(block.strip()[:120])
            continue
        kept.append(block)
    return "\n\n".join(kept), quarantined


def sanitize(body: str) -> tuple[str, int, int]:
    """Return (sanitised body, hidden block count, injection block count)."""
    text = _HTML_COMMENT_RE.sub("", body)
    text = _ESM_RE.sub("", text)
    text, hidden = _remove_hidden(text)
    text, injected = _quarantine_injection(text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text, len(hidden), len(injected)


def split_sections(body: str) -> list[tuple[str, str]]:
    """Split into sections by ATX headings; fenced code blocks are not treated as section boundaries."""
    sections: list[tuple[str, str]] = []
    heading = ""
    buffer: list[str] = []
    in_fence = False

    for line in body.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
        if not in_fence:
            match = _HEADING_RE.match(line)
            if match:
                content = "\n".join(buffer).strip()
                if content:
                    sections.append((heading, content))
                heading = match.group(2).strip()
                buffer = []
                continue
        buffer.append(line)

    content = "\n".join(buffer).strip()
    if content:
        sections.append((heading, content))
    return sections


def _split_long(text: str, limit: int) -> list[str]:
    if len(text) <= limit:
        return [text]
    parts: list[str] = []
    buffer = ""
    for paragraph in re.split(r"\n\s*\n", text):
        candidate = f"{buffer}\n\n{paragraph}".strip() if buffer else paragraph
        if len(candidate) <= limit:
            buffer = candidate
            continue
        if buffer:
            parts.append(buffer)
        if len(paragraph) <= limit:
            buffer = paragraph
        else:
            for start in range(0, len(paragraph), limit):
                parts.append(paragraph[start : start + limit])
            buffer = ""
    if buffer:
        parts.append(buffer)
    return parts


def deprecation_signals(meta: Mapping[str, str], body: str, doc_path: str) -> tuple[str, ...]:
    signals: list[str] = []
    if meta.get("deprecated", "").lower() == "true":
        signals.append("front-matter:deprecated")
    if meta.get("superseded_by"):
        signals.append("front-matter:superseded")
    if any(marker in body for marker in _BANNER_MARKERS):
        signals.append("banner")
    normalised = f"/{doc_path}"
    if "/archive/" in normalised:
        signals.append("path:archive")
    if "/v1/" in normalised:
        signals.append("path:v1")
    if str(meta.get("platform_version", "")).startswith("v1."):
        signals.append("version:v1")
    return tuple(signals)


def _chunk_id(doc_path: str, order: int, text: str) -> str:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
    return f"{doc_path}#{order}-{digest}"


def _fake_url(doc_path: str) -> str:
    # In a real deployment this should be the repo address + commit sha; kept readable and mappable here
    return f"https://docs.internal.example/{doc_path.removesuffix('.mdx').removesuffix('.md')}"


# --------------------------------------------------------------------------- Main flow


def ingest_file(path: Path, settings: IngestSettings) -> tuple[DocResult, list[Chunk]]:
    doc_path = path.relative_to(settings.root).as_posix()
    raw = path.read_text(encoding="utf-8", errors="replace")

    secrets_found = scan_secrets(raw)
    if secrets_found:
        rules = ", ".join(rule for rule, _ in secrets_found)
        return (
            DocResult(
                path=doc_path,
                state="rejected",
                signals=tuple(rule for rule, _ in secrets_found),
                rule="secret.high-confidence",
                reason=f"High-confidence secret hit: {rules}",
            ),
            [],
        )

    meta, body = parse_front_matter(raw)
    fidelity, unknown = component_fidelity(body)
    clean, hidden_blocks, injection_blocks = sanitize(body)

    signals = deprecation_signals(meta, clean, doc_path)
    flags: list[str] = []
    if injection_blocks:
        flags.append("prompt-injection")
    if hidden_blocks:
        flags.append("hidden-text")

    updated = None
    if meta.get("updated"):
        try:
            updated = date.fromisoformat(meta["updated"])
        except ValueError:
            updated = None

    title = meta.get("title") or _first_heading(clean) or path.stem
    version_label = meta.get("platform_version") or None
    deprecated = bool(signals)

    chunks: list[Chunk] = []
    if clean.strip():
        pieces: list[tuple[str, str]] = []
        for heading, content in split_sections(clean):
            for piece in _split_long(content, settings.max_chunk_chars):
                pieces.append((heading, piece.strip()))

        # Too-short pieces are merged into the previous one rather than dropped: the dropped
        # piece is often exactly the one-line conclusion
        merged: list[tuple[str, str]] = []
        for heading, piece in pieces:
            if (
                merged
                and len(merged[-1][1]) < settings.min_chunk_chars
                and len(merged[-1][1]) + len(piece) + 2 <= settings.max_chunk_chars
            ):
                prev_heading, prev_text = merged[-1]
                merged[-1] = (prev_heading or heading, f"{prev_text}\n\n{piece}")
            else:
                merged.append((heading, piece))
        if len(merged) >= 2 and len(merged[-1][1]) < settings.min_chunk_chars:
            _, tail = merged.pop()
            prev_heading, prev_text = merged[-1]
            merged[-1] = (prev_heading, f"{prev_text}\n\n{tail}")

        for order, (heading, text) in enumerate(merged):
            chunks.append(
                Chunk(
                    id=_chunk_id(doc_path, order, text),
                    doc_path=doc_path,
                    doc_title=title,
                    heading=heading,
                    text=text,
                    order=order,
                    identifiers=extract_identifiers(text),
                    version_label=version_label,
                    deprecated=deprecated,
                    fidelity=fidelity,
                    updated=updated,
                    url=_fake_url(doc_path),
                )
            )

    if fidelity < FIDELITY_THRESHOLD:
        state = "needs_review"
        reason = f"{len(unknown)} unknown components ({', '.join(unknown[:5])}), fidelity {fidelity:.2f} below threshold"
    elif flags:
        state = "indexed_flagged"
        reason = f"Quarantined hidden/injected content: hidden={hidden_blocks} injection={injection_blocks}"
    elif deprecated:
        state = "deprecated"
        reason = f"Deprecation signals: {', '.join(signals)}"
    else:
        state = "indexed"
        reason = ""

    return (
        DocResult(
            path=doc_path,
            state=state,
            signals=signals,
            flags=tuple(flags),
            fidelity=fidelity,
            chunk_count=len(chunks),
            quarantined_blocks=hidden_blocks + injection_blocks,
            reason=reason,
        ),
        chunks,
    )


def _first_heading(body: str) -> str | None:
    for line in body.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return None


def ingest_all(settings: IngestSettings, *, as_of: date | None = None) -> IngestResult:
    """Ingest the docs root and the adversarial-sample root (adversarial samples exercise the gates; ones that pass are not indexed)."""
    documents: list[DocResult] = []
    chunks: list[Chunk] = []

    roots: list[Path] = [settings.docs_root]
    if settings.adversarial_root.exists():
        roots.append(settings.adversarial_root)

    for root in roots:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if path.suffix not in {".md", ".mdx", ".yaml", ".yml"}:
                continue
            doc, doc_chunks = ingest_file(path, settings)
            documents.append(doc)
            if doc.state not in {"rejected"}:
                chunks.extend(doc_chunks)

    snapshot = as_of or max((c.updated for c in chunks if c.updated), default=date.today())
    return IngestResult(documents=documents, chunks=chunks, as_of=snapshot)


def write_index(result: IngestResult, path: Path) -> Path:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.to_json(), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_index(path: Path) -> tuple[list[dict[str, Any]], date]:
    import json

    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload.get("chunks", []), date.fromisoformat(payload["as_of"])


def summarise(result: IngestResult) -> dict[str, int]:
    counts: dict[str, int] = {}
    for doc in result.documents:
        counts[doc.state] = counts.get(doc.state, 0) + 1
    counts["chunks"] = len(result.chunks)
    return counts


def iter_states(result: IngestResult) -> Iterable[tuple[str, str]]:
    for doc in result.documents:
        yield doc.path, doc.state
