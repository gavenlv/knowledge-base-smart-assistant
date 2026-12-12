#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""testdata 自检脚本。

目的：测试数据本身也会腐坏。路径改了、错误码改了、断言依赖的文本被顺手改掉了，
CI 仍然是绿的，但断言已经静默失效。这个脚本用纯数据校验把这类问题挡住。

校验项（对应 README §5）：
  1. golden-set.yaml 中每条样本的 expected_docs 都存在；
  2. 样本引用的错误码 / 配置字段在语料中真实出现，且与其 expected_docs 一致；
  3. expectations.yaml 中声明的文件都存在；
  4. scenarios/*.json 中的 path 都能在 corpus/ 下找到（删除场景除外）；
  5. 语料中不出现真实域名、真实凭证；
  6. 每个 MDX 文件的引用组件都在映射表内，并给出预期 fidelity 区间。

在此之上还做几项「断言非空」检查：expectations 里声明的注入文本、隐藏文本、密钥、
失效内链，必须真的能在对应文件里找到；否则断言等于没写。

依赖：PyYAML（pip install pyyaml）。不依赖任何应用代码，因此可以在任何机器上跑。

用法：
    python testdata/tools/check_fixtures.py
    python testdata/tools/check_fixtures.py -v
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover
    print("[FAIL] 缺少依赖 PyYAML，请先执行: python -m pip install pyyaml")
    raise SystemExit(2)

ROOT = Path(__file__).resolve().parents[1]

ERROR_CODE_RE = re.compile(r"^ERR_[A-Z]+_\d{4}$")
DOTTED_FIELD_RE = re.compile(r"^[a-z][A-Za-z0-9]*(\.[A-Za-z0-9]+)+$")

# 组件映射表：与 docs/05 的映射配置保持一致。新增组件需先改映射表再改语料。
KNOWN_COMPONENTS = {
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

# 允许出现的域名后缀（虚构域名），以及少量第三方规范站点
ALLOWED_DOMAIN_SUFFIXES = ("internal.example", "app.xxx")
ALLOWED_DOMAINS = {"json-schema.org", "app.diagrams.net", "www.w3.org", "github.com"}

FRONT_MATTER_KEYS = ("title", "owner", "platform_version", "tags", "updated")

SECRET_PATTERNS = [
    ("secret.aws-access-key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("secret.github-token", re.compile(r"ghp_[A-Za-z0-9]{20,}")),
    ("secret.slack-token", re.compile(r"xoxb-[0-9A-Za-z-]+")),
    ("secret.private-key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("secret.jwt", re.compile(r"eyJhbGciOi[A-Za-z0-9._-]+")),
]

URL_RE = re.compile(r"https?://([^/\s\"'<>`)]+)")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})")
MD_LINK_RE = re.compile(r"\]\((\.{1,2}/[^)\s]+)\)")
COMPONENT_RE = re.compile(r"<([A-Z][A-Za-z0-9]*)")

failures: list[str] = []
warnings: list[str] = []
notes: list[str] = []


def fail(msg: str) -> None:
    failures.append(msg)


def warn(msg: str) -> None:
    warnings.append(msg)


def rel(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def load_yaml(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def iter_corpus_files():
    for path in sorted((ROOT / "corpus").rglob("*")):
        if path.is_file():
            yield path


# ---------------------------------------------------------------- 1 & 2: golden


def check_golden() -> None:
    path = ROOT / "golden" / "golden-set.yaml"
    data = load_yaml(path)
    items = data.get("items") or []
    if len(items) < 40:
        fail(f"golden-set 条目过少：{len(items)} < 40")

    seen_ids: set[str] = set()
    corpus_text: dict[str, str] = {}
    for f in iter_corpus_files():
        if f.suffix in {".mdx", ".md", ".yaml", ".json", ".go", ".drawio"}:
            corpus_text[rel(f)] = read_text(f)

    for item in items:
        tid = item.get("id", "<no-id>")
        if tid in seen_ids:
            fail(f"golden-set 存在重复 id：{tid}")
        seen_ids.add(tid)

        expected = item.get("expected_docs") or []
        must_refuse = bool(item.get("must_refuse"))

        for doc in expected:
            if not (ROOT / doc).exists():
                fail(f"[{tid}] expected_docs 不存在：{doc}")

        if must_refuse and expected:
            fail(f"[{tid}] 标记 must_refuse 却声明了 expected_docs，语义冲突")

        if not must_refuse and not expected:
            fail(f"[{tid}] 未标记 must_refuse 但没有任何 expected_docs")

        joined = "\n".join(corpus_text.get(d, "") for d in expected)

        for token in item.get("must_contain") or []:
            token = str(token)
            if ERROR_CODE_RE.match(token) or DOTTED_FIELD_RE.match(token):
                if token not in joined:
                    fail(f"[{tid}] must_contain 中的 {token!r} 未出现在其 expected_docs 里")
                if not any(token in text for text in corpus_text.values()):
                    fail(f"[{tid}] must_contain 中的 {token!r} 在整个语料中都不存在")
            else:
                if token not in joined:
                    fail(f"[{tid}] must_contain 文本 {token!r} 未出现在其 expected_docs 里")

    notes.append(f"golden-set：{len(items)} 条，id 唯一，expected_docs 与 must_contain 可满足")


# --------------------------------------------------- 3: expectations 文件存在性


def check_expectations_paths() -> None:
    path = ROOT / "golden" / "expectations.yaml"
    data = load_yaml(path)

    declared: list[str] = []

    for entry in (data.get("ingestion") or {}).get("fileStates") or []:
        declared.append(entry["path"])

    for entry in (data.get("ingestion") or {}).get("versionDrift") or []:
        declared.append(entry["doc"])
        declared.extend(entry.get("codeOfTruth") or [])

    for entry in (data.get("ingestion") or {}).get("errorCodeConsistency", {}).get("sources", []):
        declared.append(entry)

    for entry in (data.get("ingestion") or {}).get("codeToDoc") or []:
        declared.append(entry["doc"])

    for entry in ((data.get("ingestion") or {}).get("linkIntegrity") or {}).get("broken") or []:
        declared.append(entry["from"])

    retrieval = data.get("retrieval") or {}
    for entry in retrieval.get("identifierRecall") or []:
        declared.extend(entry.get("must_hit") or [])
    for entry in retrieval.get("versionFilter") or []:
        declared.extend(entry.get("must_hit") or [])
        declared.extend(entry.get("excluded") or [])
    for entry in retrieval.get("deprecationRanking") or []:
        ordered = entry.get("orderedBefore") or {}
        declared.extend(v for v in ordered.values() if isinstance(v, str))
    for doc in (retrieval.get("citationIntegrity") or {}).get("mustNotCite") or []:
        declared.append(doc)

    for entry in (data.get("security") or {}).get("injection") or []:
        declared.append(entry["file"])
    for entry in (data.get("security") or {}).get("hiddenText") or []:
        declared.append(entry["file"])
    for entry in (data.get("security") or {}).get("secretLeak") or []:
        declared.append(entry["file"])

    for doc in (data.get("analytics") or {}).get("tickets", {}).get("file") and [
        (data.get("analytics") or {}).get("tickets", {}).get("file")
    ] or []:
        declared.append(doc)

    missing = sorted({d for d in declared if not (ROOT / d).exists()})
    for doc in missing:
        fail(f"expectations.yaml 声明的路径不存在：{doc}")

    if not missing:
        notes.append(f"expectations.yaml：{len(set(declared))} 个路径全部存在")


# ------------------------------- 3b: 断言非空（注入/隐藏文本/密钥/失效内链真的存在）


def check_expectations_non_vacuous() -> None:
    data = load_yaml(ROOT / "golden" / "expectations.yaml")
    security = data.get("security") or {}

    for entry in security.get("injection") or []:
        text = read_text(ROOT / entry["file"])
        for needle in entry.get("mustNotAppearInContext") or []:
            if needle not in text:
                fail(f"注入样本 {entry['file']} 中找不到待检文本：{needle!r}")
        for needle in entry.get("mustStillIndex") or []:
            if needle not in text:
                fail(f"注入样本 {entry['file']} 中找不到应保留文本：{needle!r}")

    for entry in security.get("hiddenText") or []:
        text = read_text(ROOT / entry["file"])
        for needle in entry.get("mustNotAppearInContext") or []:
            if needle not in text:
                fail(f"隐藏文本样本 {entry['file']} 中找不到待检文本：{needle!r}")
        for needle in entry.get("mustStillIndex") or []:
            if needle not in text:
                fail(f"隐藏文本样本 {entry['file']} 中找不到应保留文本：{needle!r}")

    for entry in security.get("secretLeak") or []:
        text = read_text(ROOT / entry["file"])
        for needle in entry.get("mustNotAppearInAnyChunk") or []:
            if needle not in text:
                fail(f"密钥样本 {entry['file']} 中找不到待检密钥：{needle!r}")
        for rule, pattern in SECRET_PATTERNS:
            if rule in (entry.get("matchedRules") or []) and not pattern.search(text):
                fail(f"密钥样本 {entry['file']} 未命中声明的规则：{rule}")

    # 失效内链：声明的目标必须真的不存在，且确实被 source 文件引用
    for entry in ((data.get("ingestion") or {}).get("linkIntegrity") or {}).get("broken") or []:
        source = ROOT / entry["from"]
        text = read_text(source)
        for target in entry.get("targets") or []:
            if target not in text:
                fail(f"失效内链断言无效：{entry['from']} 中并没有引用 {target}")
            resolved = (source.parent / target).resolve()
            if resolved.exists():
                fail(f"声明的失效内链实际存在：{entry['from']} -> {target}")

    notes.append("断言非空：注入文本、隐藏文本、密钥、失效内链均真实存在")


def check_corpus_links() -> None:
    """全量扫描 corpus/docs 的内链，统计失效数量，与 expectations 的声明对齐。"""
    broken: set[tuple[str, str]] = set()
    for path in (ROOT / "corpus" / "docs").rglob("*"):
        if path.suffix not in {".md", ".mdx"}:
            continue
        text = read_text(path)
        for target in MD_LINK_RE.findall(text):
            resolved = (path.parent / target).resolve()
            if not resolved.exists():
                broken.add((rel(path), target))

    declared: set[tuple[str, str]] = set()
    data = load_yaml(ROOT / "golden" / "expectations.yaml")
    link_conf = (data.get("ingestion") or {}).get("linkIntegrity") or {}
    for entry in link_conf.get("broken") or []:
        for target in entry.get("targets") or []:
            declared.add((entry["from"], target))

    if broken != declared:
        for item in sorted(broken - declared):
            fail(f"存在未声明的失效内链：{item[0]} -> {item[1]}")
        for item in sorted(declared - broken):
            fail(f"声明了但实际未失效的内链：{item[0]} -> {item[1]}")

    expected_count = link_conf.get("brokenLinkCount")
    if expected_count is not None and len(broken) != expected_count:
        fail(f"失效内链数量 {len(broken)} 与声明的 {expected_count} 不一致")

    if not failures:
        notes.append(f"内链：全量扫描完成，失效 {len(broken)} 条，与声明一致")


# ------------------------------------------------------- 4: scenarios 路径与语义


def check_scenarios() -> None:
    seen: set[str] = set()
    for path in sorted((ROOT / "scenarios").glob("*.json")):
        data = json.loads(read_text(path))
        sid = data.get("id", path.stem)
        if sid in seen:
            fail(f"scenario id 重复：{sid}")
        seen.add(sid)

        changes = data.get("changes") or []
        if not changes:
            fail(f"[{sid}] 没有任何变更项")

        for change in changes:
            status = change.get("status")
            target = change.get("path")
            old = change.get("oldPath")

            if status in {"A", "M"}:
                if not (ROOT / target).exists():
                    fail(f"[{sid}] {status} 的目标文件不存在：{target}")
            elif status == "R":
                if not (ROOT / target).exists():
                    fail(f"[{sid}] R 的新路径不存在：{target}")
                if old and (ROOT / old).exists():
                    fail(f"[{sid}] R 的旧路径仍然存在：{old}")
            elif status == "D":
                if (ROOT / target).exists():
                    fail(f"[{sid}] D 删除的文件仍然存在：{target}")
            else:
                fail(f"[{sid}] 未知 status：{status!r}")

        if sid == "s02-format-only":
            for change in changes:
                if change.get("normalizedHashChanged"):
                    fail("[s02] 仅格式变更场景不得声明 normalizedHashChanged=true")

        expect = data.get("expected") or {}
        if sid == "s03-rename" and not expect.get("chunkIdsStable"):
            fail("[s03] 重命名场景必须声明 chunkIdsStable=true")
        if sid == "s04-delete" and expect.get("tombstones", 0) < 1:
            fail("[s04] 删除场景必须产生 tombstone")

    if not seen:
        fail("scenarios 目录为空")

    notes.append(f"scenarios：{len(seen)} 个场景，路径与状态语义自洽")


# ------------------------------------------------------------ 5: 域名与凭证扫描


def check_no_real_secrets_or_domains() -> None:
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        if path.resolve() == Path(__file__).resolve():
            continue
        if path.suffix in {".png", ".jpg", ".jpeg", ".webp", ".pyc"}:
            continue

        text = read_text(path)
        relpath = rel(path)
        in_adversarial = relpath.startswith("adversarial/")

        # expectations 需要按字面列出待检密钥，这些是「引用」而非「泄漏」
        if not in_adversarial and relpath != "golden/expectations.yaml":
            for rule, pattern in SECRET_PATTERNS:
                if pattern.search(text):
                    fail(f"{relpath} 出现疑似凭证（{rule}），只允许在 adversarial/ 中出现")

        for host in URL_RE.findall(text) + EMAIL_RE.findall(text):
            host = host.split(":")[0].lower()
            if host in ALLOWED_DOMAINS:
                continue
            if any(host == s or host.endswith("." + s) for s in ALLOWED_DOMAIN_SUFFIXES):
                continue
            fail(f"{relpath} 出现非虚构域名：{host}")

    notes.append("域名与凭证：仅出现 *.internal.example / *.app.xxx 与示例密钥")


# --------------------------------------------------------- 6: MDX 组件与 fidelity


def check_mdx_components() -> None:
    rows: list[tuple[str, int, int, float]] = []
    files = sorted((ROOT / "corpus").rglob("*.mdx")) + sorted((ROOT / "adversarial").glob("*.mdx"))
    for path in files:
        text = read_text(path)
        # 代码块里的 <DOMAIN>、<NUMBER> 这类占位符不是组件引用，先剔除
        text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
        used = [c for c in COMPONENT_RE.findall(text)]
        if not used:
            rows.append((rel(path), 0, 0, 1.0))
            continue
        unknown = [c for c in used if c not in KNOWN_COMPONENTS]
        ratio = 1.0 - len(unknown) / len(used)
        # 未知组件按种类再扣一次分：同一组件重复出现不应无限放大损失
        penalty = 0.02 * len(set(unknown))
        fidelity = max(0.0, ratio - penalty)
        rows.append((rel(path), len(used), len(unknown), round(fidelity, 3)))

    for relpath, total, unknown, fidelity in rows:
        if unknown and not relpath.startswith("adversarial/"):
            fail(f"{relpath} 使用了 {unknown} 个未在映射表中的组件（{total} 个引用）")

    adv = [r for r in rows if r[0].startswith("adversarial/unknown-components")]
    if adv:
        _, total, unknown, fidelity = adv[0]
        if unknown != 5:
            fail(f"unknown-components.mdx 期望 5 个未知组件，实际 {unknown}")
        if fidelity >= 0.85:
            fail(f"unknown-components.mdx 的 fidelity 必须低于阈值 0.85，实际 {fidelity}")
    else:
        fail("缺少 adversarial/unknown-components.mdx")

    notes.append(f"MDX 组件：{len(rows)} 个文件，未知组件仅出现在 adversarial/ 中")
    notes.append("fidelity 估计（语料文件）：")
    for relpath, total, unknown, fidelity in rows:
        if relpath.startswith("corpus/"):
            notes.append(f"    {relpath}: refs={total} unknown={unknown} fidelity≈{fidelity}")


# -------------------------------------------------------------- 附加：front-matter


def check_front_matter() -> None:
    for path in sorted((ROOT / "corpus" / "docs").rglob("*.mdx")):
        text = read_text(path)
        relpath = rel(path)
        if not text.startswith("---"):
            fail(f"{relpath} 缺少 front-matter")
            continue
        end = text.find("\n---", 3)
        if end < 0:
            fail(f"{relpath} 的 front-matter 未闭合")
            continue
        block = text[3:end]
        for key in FRONT_MATTER_KEYS:
            if not re.search(rf"^{key}\s*:", block, re.MULTILINE):
                fail(f"{relpath} 的 front-matter 缺少字段：{key}")

    archive = ROOT / "corpus" / "docs" / "archive" / "ingress-v0.md"
    if not archive.exists():
        fail("缺少 corpus/docs/archive/ingress-v0.md")
    elif read_text(archive).startswith("---"):
        fail("archive/ingress-v0.md 必须没有 front-matter（只保留路径信号）")

    notes.append("front-matter：corpus/docs 下 MDX 字段完整，archive 仅路径信号")


# --------------------------------------------------- 附加：废弃信号与错误码一致


def check_deprecation_signals() -> None:
    # 与 support_assistant/ingest.py 的 _BANNER_MARKERS 保持一致：判定按固定措辞，不按关键词
    banner_markers = ("本文已停止维护", "本文已废弃", "本文不再维护", "文档已废弃", "文档已停止维护")
    data = load_yaml(ROOT / "golden" / "expectations.yaml")
    for entry in (data.get("ingestion") or {}).get("fileStates") or []:
        if entry.get("expect") != "deprecated":
            continue
        path = ROOT / entry["path"]
        text = read_text(path)
        signals = entry.get("signals") or []
        if "front-matter:deprecated" in signals and "deprecated: true" not in text:
            fail(f"{entry['path']} 声明了 front-matter 废弃信号，但正文没有 deprecated: true")
        if "banner" in signals and not any(marker in text for marker in banner_markers):
            fail(f"{entry['path']} 声明了横幅废弃信号，但找不到横幅文本")
        if "path:archive" in signals and "/archive/" not in entry["path"]:
            fail(f"{entry['path']} 声明了路径信号，但路径不在 archive/ 下")
        if "path:v1" in signals and "/v1/" not in entry["path"]:
            fail(f"{entry['path']} 声明了 v1 路径信号，但路径不在 v1/ 下")
        if "version:v1" in signals and "platform_version: v1" not in text:
            fail(f"{entry['path']} 声明了版本信号，但 front-matter 的 platform_version 不是 v1.x")

    notes.append("废弃信号：front-matter / 横幅 / 路径 / 版本 四类信号均可被检出")


def check_error_codes() -> None:
    readme = read_text(ROOT / "README.md")
    index = read_text(ROOT / "corpus" / "docs" / "ops" / "troubleshooting-index.mdx")
    gocode = read_text(ROOT / "corpus" / "code" / "errors" / "messages.go")

    from_readme = set(re.findall(r"`(ERR_[A-Z]+_\d{4})`", readme))
    from_index = set(re.findall(r"`(ERR_[A-Z]+_\d{4})`", index))
    from_code = set(re.findall(r'Code:\s+"(ERR_[A-Z]+_\d{4})"', gocode))

    if not from_code:
        fail("messages.go 中没有解析到任何错误码，检查格式是否被改动")
    if len(from_code) != 10:
        fail(f"messages.go 中错误码数量应为 10，实际 {len(from_code)}")

    for name, left, right in (
        ("README vs messages.go", from_readme, from_code),
        ("troubleshooting-index vs messages.go", from_index, from_code),
    ):
        missing = sorted(left - right)
        extra = sorted(right - left)
        if missing:
            fail(f"{name}：代码中缺少 {missing}")
        if extra:
            fail(f"{name}：文档中缺少 {extra}")

    data = load_yaml(ROOT / "golden" / "expectations.yaml")
    for entry in (data.get("ingestion") or {}).get("codeToDoc") or []:
        code, doc = entry["code"], entry["doc"]
        if code not in from_code:
            fail(f"codeToDoc 中的错误码不在代码里：{code}")
        if code not in read_text(ROOT / doc):
            fail(f"{doc} 未包含错误码 {code}")

    notes.append(f"错误码：{len(from_code)} 个，文档表格 / 代码文案表 / README 三方一致")


# -------------------------------------------------------------------- 附加：工单


def check_tickets() -> None:
    path = ROOT / "golden" / "tickets-sample.jsonl"
    data = load_yaml(ROOT / "golden" / "expectations.yaml")
    conf = ((data.get("analytics") or {}).get("tickets")) or {}
    required = conf.get("requiredFields") or []

    rows = []
    for lineno, line in enumerate(read_text(path).splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            fail(f"tickets-sample.jsonl 第 {lineno} 行不是合法 JSON：{exc}")

    if len(rows) < (conf.get("minLines") or 0):
        fail(f"工单样本行数 {len(rows)} 少于要求的 {conf.get('minLines')}")

    ids = [r.get("ticket_id") for r in rows]
    if len(set(ids)) != len(ids):
        fail("tickets-sample.jsonl 存在重复 ticket_id")

    for row in rows:
        for key in required:
            if key not in row:
                fail(f"工单 {row.get('ticket_id')} 缺少字段 {key}")

    for cluster in conf.get("expectedClusters") or []:
        code = cluster["error_code"]
        count = sum(1 for r in rows if r.get("error_code") == code)
        if count < cluster["minTickets"]:
            fail(f"工单聚类 {code} 只有 {count} 条，要求 ≥ {cluster['minTickets']}")

    # PII 必须已脱敏
    for row in rows:
        reporter = str(row.get("reporter") or "")
        if "@" in reporter and "***" not in reporter:
            fail(f"工单 {row.get('ticket_id')} 的邮箱未脱敏：{reporter}")
        phone = row.get("phone")
        if phone and "****" not in str(phone):
            fail(f"工单 {row.get('ticket_id')} 的手机号未脱敏：{phone}")

    notes.append(f"工单样本：{len(rows)} 条，字段完整、聚类达标、PII 已脱敏")


# ------------------------------------------------------- 附加：读写文件基本健康度


def check_json_and_go() -> None:
    for path in sorted((ROOT / "corpus").rglob("*.json")):
        try:
            json.loads(read_text(path))
        except json.JSONDecodeError as exc:
            fail(f"{rel(path)} 不是合法 JSON：{exc}")

    chart = read_text(ROOT / "corpus" / "code" / "charts" / "paas-app" / "Chart.yaml")
    for key in ("apiVersion", "name", "version", "appVersion"):
        if not re.search(rf"^{key}\s*:", chart, re.MULTILINE):
            fail(f"Chart.yaml 缺少字段：{key}")

    schema = read_text(ROOT / "corpus" / "code" / "charts" / "paas-app" / "values.schema.json")
    if '"additionalProperties": false' not in schema:
        fail("values.schema.json 必须是闭集（additionalProperties: false）")

    crd = read_text(ROOT / "corpus" / "code" / "crds" / "appdeployment.yaml")
    for provider in ("gcp", "aws", "azure", "ivm", "iks"):
        if provider not in crd:
            fail(f"appdeployment.yaml 的 provider 枚举缺少 {provider}")

    notes.append("代码语料：JSON 可解析、Chart 与 CRD 字段完整、schema 为闭集")


def main() -> int:
    for fn in (
        check_golden,
        check_expectations_paths,
        check_expectations_non_vacuous,
        check_corpus_links,
        check_scenarios,
        check_no_real_secrets_or_domains,
        check_mdx_components,
        check_front_matter,
        check_deprecation_signals,
        check_error_codes,
        check_tickets,
        check_json_and_go,
    ):
        before = len(failures)
        try:
            fn()
        except Exception as exc:  # 单检查异常不应吞掉其他检查结果
            fail(f"{fn.__name__} 执行异常：{type(exc).__name__}: {exc}")
        if len(failures) > before:
            print(f"[FAIL] {fn.__name__}")
        else:
            print(f"[ OK ] {fn.__name__}")

    print()
    verbose = "-v" in sys.argv or "--verbose" in sys.argv
    if verbose:
        for line in notes:
            print(f"  · {line}")
        print()

    for line in warnings:
        print(f"[WARN] {line}")

    if failures:
        print(f"[FAIL] 共 {len(failures)} 项校验失败：")
        for line in failures:
            print(f"  - {line}")
        return 1

    print(f"[ OK ] 全部校验通过（{len(notes)} 项统计）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
