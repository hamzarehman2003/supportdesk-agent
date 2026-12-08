"""Turn raw MkDocs Markdown pages into clean, header-aware chunks.

The docs are written for MkDocs Material, not for an LLM, so plain text splitting
gives poor chunks. This module:

* inlines code examples that the docs pull in with ``{* path/to/file.py ln[1:9] *}``
* converts admonitions (``/// tip``, ``!!! note``) and mkdocstrings directives to prose
* strips HTML used for terminal animations, links, images and attribute lists
* splits on headings, never inside a fenced code block, and records the heading
  path and anchor so every chunk can be cited with a deep link
"""

from __future__ import annotations

import html
import re
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

from supportdesk.ingestion.sources import Source

MAX_CHARS = 1400  # ~350 tokens: inside the 512-token window of bge-small
MIN_CHARS = 150  # smaller chunks are merged into a neighbour
OVERLAP_CHARS = 300  # carry the previous prose block over when it is this short
MAX_INCLUDE_LINES = 80
MIN_PAGE_CHARS = 200

_NAMESPACE = uuid.UUID("6f1d2a36-3c0e-4a57-9d0e-5b8f0c1a7e11")

_HTML_TAGS = (
    "div|span|font|u|b|i|a|img|br|hr|abbr|small|p|table|thead|tbody|tr|td|th|ul|ol|li|em|strong|"
    "details|summary|code|pre|h[1-6]|section|figure|figcaption|style|script|svg|path|iframe|"
    "video|source|sup|sub|kbd|center|button|input|label|form|nav|header|footer|main|article"
)
_TAG_RE = re.compile(rf"</?(?:{_HTML_TAGS})\b[^<>]*>", re.IGNORECASE)
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_FRONT_MATTER_RE = re.compile(r"\A---\n.*?\n---\n", re.DOTALL)
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*(?:\{\s*#([\w\-.:]+)\s*\})?\s*$")
_INCLUDE_RE = re.compile(r"^\s*\{\*\s*(\S+)\s*(.*?)\s*\*\}\s*$")
_LN_RE = re.compile(r"ln\[([\d:,\s]+)\]")
_SLASH_ADMONITION_RE = re.compile(r"^\s*///\s*([\w-]+)?\s*(?:\|\s*(.*))?$")
_BANG_ADMONITION_RE = re.compile(r"^(\s*)(?:!!!|\?\?\?\+?)\s*([\w-]+)\s*(?:\"(.*)\")?\s*$")
_TAB_RE = re.compile(r"^(\s*)===\s*\"(.*)\"\s*$")
_DIRECTIVE_RE = re.compile(r"^:::\s+(\S+)\s*$")
_ATTR_LINE_RE = re.compile(r"^\s*\{\s*[#.:][^}]*\}\s*$")
_IMAGE_RE = re.compile(r"!\[[^\]]*\]\((?:[^()]|\([^()]*\))*\)")
_LINK_RE = re.compile(r"\[([^\]]+)\]\((?:[^()]|\([^()]*\))*\)(?:\{[^}]*\})?")
_REF_LINK_RE = re.compile(r"\[([^\]]+)\]\[[^\]]*\]")
_FENCE_RE = re.compile(r"^\s*(```+|~~~+)\s*([\w+-]*)(?=\s|\{|$)")


@dataclass
class Chunk:
    id: str
    source: str
    product: str
    page_path: str  # e.g. "fastapi/tutorial/first-steps.md"; the unit used for Recall@k
    page_title: str
    section: str  # heading path below the page title, e.g. "Path Parameters > Order matters"
    url: str
    text: str
    chunk_index: int

    @property
    def embed_text(self) -> str:
        """Text that is embedded: the chunk prefixed with where it comes from."""
        header = f"{self.product} documentation: {self.page_title}"
        if self.section:
            header += f" > {self.section}"
        return f"{header}\n\n{self.text}"

    def to_dict(self) -> dict:
        return asdict(self)


def slugify(heading: str) -> str:
    text = re.sub(r"[`*_]", "", heading).strip().lower()
    text = re.sub(r"[^\w\s-]", "", text)
    return re.sub(r"[\s]+", "-", text).strip("-")


def page_url(source: Source, rel_path: str, anchor: str = "") -> str:
    path = rel_path.replace("\\", "/")
    path = path[: -len(".md")]
    if path == "index":
        path = ""
    elif path.endswith("/index"):
        path = path[: -len("index")]
    else:
        path += "/"
    return f"{source.base_url}{path}" + (f"#{anchor}" if anchor else "")


def _read_include(repo_root: Path, raw_path: str, options: str) -> tuple[str, str] | None:
    """Resolve ``{* ../../docs_src/x/tutorial001.py ln[1:9] *}`` to (language, code)."""
    marker = raw_path.replace("\\", "/").find("docs_src/")
    if marker == -1:
        return None
    file = repo_root / raw_path.replace("\\", "/")[marker:]
    if not file.is_file():
        return None
    lines = file.read_text(encoding="utf-8", errors="replace").splitlines()
    selected: list[str] = []
    ln = _LN_RE.search(options)
    if ln:
        for part in ln.group(1).split(","):
            bounds = [b.strip() for b in part.split(":")]
            start = int(bounds[0]) if bounds[0] else 1
            end = int(bounds[-1]) if bounds[-1] else len(lines)
            if start <= 0:  # ln[0] means "the whole file"
                selected = lines[:]
                break
            selected.extend(lines[start - 1 : end])
    else:
        selected = lines
    if len(selected) > MAX_INCLUDE_LINES:
        selected = [*selected[:MAX_INCLUDE_LINES], "# ... (truncated)"]
    language = {".py": "python", ".toml": "toml", ".sh": "bash", ".json": "json"}.get(
        file.suffix, ""
    )
    return language, "\n".join(selected).strip("\n")


def _clean_inline(line: str) -> str:
    line = _IMAGE_RE.sub("", line)
    line = _LINK_RE.sub(r"\1", line)
    line = _REF_LINK_RE.sub(r"\1", line)
    line = _TAG_RE.sub("", line)
    return html.unescape(line)


def clean_markdown(raw: str, repo_root: Path) -> list[str]:
    """Return cleaned lines. Headings are kept as Markdown headings for the chunker."""
    raw = raw.replace("\r\n", "\n")
    raw = _FRONT_MATTER_RE.sub("", raw)
    raw = _COMMENT_RE.sub("", raw)

    out: list[str] = []
    seen_includes: set[tuple[str, str]] = set()
    in_fence = False
    fence_marker = ""
    lines = raw.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1

        fence = _FENCE_RE.match(line)
        if fence:
            marker = fence.group(1)[0] * 3
            if not in_fence:
                in_fence, fence_marker = True, marker
                out.append(f"```{fence.group(2).lower()}")
            elif marker == fence_marker:
                in_fence = False
                out.append("```")
            else:
                out.append(line)
            continue
        if in_fence:
            # Terminal animations are HTML inside a console block; keep only the text.
            out.append(html.unescape(_TAG_RE.sub("", line)))
            continue

        include = _INCLUDE_RE.match(line)
        if include:
            key = (include.group(1), (_LN_RE.search(include.group(2)) or [""])[0])
            if key in seen_includes:
                continue  # the same example shown again with different highlights
            seen_includes.add(key)
            resolved = _read_include(repo_root, include.group(1), include.group(2))
            if resolved:
                language, code = resolved
                out.extend([f"```{language}", *code.split("\n"), "```"])
            continue

        directive = _DIRECTIVE_RE.match(line)
        if directive:
            members: list[str] = []
            while i < len(lines) and (lines[i].startswith("    ") or not lines[i].strip()):
                if not lines[i].strip() and not (
                    i + 1 < len(lines) and lines[i + 1].startswith("    ")
                ):
                    break
                item = lines[i].strip()
                if item.startswith("- "):
                    members.append(item[2:])
                i += 1
            sentence = f"API reference for `{directive.group(1)}`."
            if members:
                sentence += " Members: " + ", ".join(members) + "."
            out.append(sentence)
            continue

        slash = _SLASH_ADMONITION_RE.match(line)
        if slash and line.strip().startswith("///"):
            kind, title = slash.group(1), slash.group(2)
            if kind:  # opening line; a bare "///" closes the block and is dropped
                label = kind.replace("-", " ").capitalize()
                out.append(f"{label} ({title.strip()}):" if title else f"{label}:")
            continue

        bang = _BANG_ADMONITION_RE.match(line)
        if bang:
            label = bang.group(3) or bang.group(2).capitalize()
            out.append(f"{bang.group(1)}{label}:")
            continue

        tab = _TAB_RE.match(line)
        if tab:
            out.append(f"{tab.group(1)}{tab.group(2)}:")
            continue

        if _ATTR_LINE_RE.match(line):
            continue

        heading = _HEADING_RE.match(line)
        if heading:
            out.append(line.rstrip())  # the chunker parses and strips the {#anchor}
            continue

        out.append(_clean_inline(line).rstrip())
    return out


def _split_blocks(lines: list[str]) -> list[str]:
    """Group lines into blocks: a fenced code block is one block, prose splits on blank lines."""
    blocks: list[str] = []
    current: list[str] = []
    in_fence = False
    for line in lines:
        if line.lstrip().startswith("```"):
            if not in_fence:
                if current and not current[-1].strip():
                    blocks.append("\n".join(current).strip("\n"))
                    current = []
                in_fence = True
                current.append(line)
            else:
                in_fence = False
                current.append(line)
                blocks.append("\n".join(current).strip("\n"))
                current = []
            continue
        if in_fence:
            current.append(line)
        elif not line.strip():
            if current:
                current.append(line)
        else:
            if current and not current[-1].strip():
                blocks.append("\n".join(current).strip("\n"))
                current = []
            current.append(line)
    if current:
        blocks.append("\n".join(current).strip("\n"))
    return [b for b in blocks if b.strip()]


def _split_long_block(block: str) -> list[str]:
    """Split one oversized block on line boundaries, re-wrapping code in fences."""
    lines = block.split("\n")
    is_code = lines[0].lstrip().startswith("```")
    opener = lines[0] if is_code else ""
    body = lines
    if is_code:
        body = lines[1:]
        if body and body[-1].lstrip().startswith("```"):
            body = body[:-1]
    pieces: list[str] = []
    current: list[str] = []
    size = 0
    for line in body:
        line = line[:MAX_CHARS]
        if size + len(line) + 1 > MAX_CHARS - 20 and current:
            pieces.append("\n".join(current))
            current, size = [], 0
        current.append(line)
        size += len(line) + 1
    if current:
        pieces.append("\n".join(current))
    if is_code:
        return [f"{opener}\n{piece}\n```" for piece in pieces]
    return pieces


def _pack(blocks: list[str]) -> list[str]:
    """Greedily pack blocks into chunks of at most MAX_CHARS."""
    flat: list[str] = []
    for block in blocks:
        flat.extend(_split_long_block(block) if len(block) > MAX_CHARS else [block])

    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for block in flat:
        if current and size + len(block) + 2 > MAX_CHARS:
            chunks.append("\n\n".join(current))
            last = current[-1]
            carry = len(last) <= OVERLAP_CHARS and not last.lstrip().startswith("```")
            current = [last] if carry and len(last) + len(block) + 2 <= MAX_CHARS else []
            size = sum(len(b) + 2 for b in current)
        current.append(block)
        size += len(block) + 2
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def chunk_page(source: Source, rel_path: str, raw: str, repo_root: Path) -> list[Chunk]:
    lines = clean_markdown(raw, repo_root)
    rel_path = rel_path.replace("\\", "/")
    page_path = f"{source.name}/{rel_path}"

    # Split into sections on headings (never inside a code fence).
    sections: list[tuple[list[str], str, list[str]]] = []  # (heading stack, anchor, lines)
    stack: list[tuple[int, str]] = []
    anchor = ""
    body: list[str] = []
    title = ""
    in_fence = False
    for line in lines:
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        heading = None if in_fence else _HEADING_RE.match(line)
        if not heading:
            body.append(line)
            continue
        if any(b.strip() for b in body):
            sections.append(([t for _, t in stack], anchor, body))
        body = []
        level = len(heading.group(1))
        text = re.sub(r"[`*]", "", _clean_inline(heading.group(2))).strip()
        if level == 1 and not title:
            title = text
            stack, anchor = [], ""
            continue
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, text))
        anchor = heading.group(3) or slugify(text)
    if any(b.strip() for b in body):
        sections.append(([t for _, t in stack], anchor, body))

    if not title:
        title = Path(rel_path).stem.replace("-", " ").replace("_", " ").title()
        if title.lower() == "index":
            title = source.product

    drafts: list[tuple[str, str, str]] = []  # (section label, anchor, text)
    for heading_stack, section_anchor, section_lines in sections:
        label = " > ".join(heading_stack)
        for text in _pack(_split_blocks(section_lines)):
            drafts.append((label, section_anchor, text))

    if sum(len(text) for _, _, text in drafts) < MIN_PAGE_CHARS:
        return []

    # Merge tiny chunks into the previous chunk so a lone sentence is never indexed by itself.
    merged: list[tuple[str, str, str]] = []
    for label, section_anchor, text in drafts:
        if merged and len(text) < MIN_CHARS and len(merged[-1][2]) + len(text) < MAX_CHARS * 1.2:
            prev_label, prev_anchor, prev_text = merged[-1]
            heading = label.split(" > ")[-1] if label and label != prev_label else ""
            joined = f"{prev_text}\n\n{heading + ': ' if heading else ''}{text}"
            merged[-1] = (prev_label, prev_anchor, joined)
        else:
            merged.append((label, section_anchor, text))

    chunks: list[Chunk] = []
    for index, (label, section_anchor, text) in enumerate(merged):
        chunks.append(
            Chunk(
                id=str(uuid.uuid5(_NAMESPACE, f"{page_path}#{index}")),
                source=source.name,
                product=source.product,
                page_path=page_path,
                page_title=title,
                section=label,
                url=page_url(source, rel_path, section_anchor),
                text=text,
                chunk_index=index,
            )
        )
    return chunks


def parse_source(source: Source, raw_dir: Path) -> tuple[list[Chunk], int]:
    """Chunk every page of a source. Returns (chunks, number of pages kept)."""
    repo_root = raw_dir / source.name
    docs_root = repo_root / source.docs_dir
    chunks: list[Chunk] = []
    pages = 0
    for file in sorted(docs_root.rglob("*.md")):
        rel = file.relative_to(docs_root).as_posix()
        if rel in source.exclude:
            continue
        page_chunks = chunk_page(source, rel, file.read_text(encoding="utf-8"), repo_root)
        if page_chunks:
            pages += 1
            chunks.extend(page_chunks)
    return chunks, pages
