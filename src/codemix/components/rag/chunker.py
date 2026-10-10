"""Heading-aware markdown chunking for scenario knowledge bases (Task 6).

Each heading starts a section; a chunk is one section's body (or, if it is longer than
`max_chars`, a run of whole paragraphs) prefixed with its heading path, e.g.
"Repayment extension > How to ask". Ids are `<doc>#<n>` in document order, so they
are stable until a doc's sections are reordered. HTML comments are dropped.
"""

import re
from dataclasses import dataclass
from pathlib import Path

from codemix.domain.retrieval import Chunk

CHUNKER_VERSION = 1  # bump whenever chunk boundaries or text change

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")


@dataclass(frozen=True)
class _Section:
    path: tuple[str, ...]
    body: str


def _sections(text: str) -> list[_Section]:
    stack: list[tuple[int, str]] = []
    body: list[str] = []
    out: list[_Section] = []
    in_fence = False
    for line in _COMMENT.sub("", text).splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        match = None if in_fence else _HEADING.match(line)
        if match is None:
            body.append(line)
            continue
        out.append(_Section(tuple(t for _, t in stack), "\n".join(body).strip()))
        body = []
        level = len(match.group(1))
        stack = [(lv, t) for lv, t in stack if lv < level] + [(level, match.group(2))]
    out.append(_Section(tuple(t for _, t in stack), "\n".join(body).strip()))
    return [s for s in out if s.body]


def _pack(paragraphs: list[str], max_chars: int) -> list[str]:
    """Greedily join paragraphs up to max_chars; a longer paragraph stays whole."""
    parts: list[str] = []
    for para in paragraphs:
        if parts and len(parts[-1]) + 2 + len(para) <= max_chars:
            parts[-1] = f"{parts[-1]}\n\n{para}"
        else:
            parts.append(para)
    return parts


def chunk(text: str, *, doc_id: str, source: str = "", max_chars: int = 1200) -> list[Chunk]:
    """Split one markdown document into chunks with ids `<doc_id>#0`, `#1`, ..."""
    pieces: list[str] = []
    for sec in _sections(text):
        header = " > ".join(sec.path)
        paragraphs = [p.strip() for p in _PARAGRAPH_BREAK.split(sec.body) if p.strip()]
        pieces += [f"{header}\n\n{p}" if header else p for p in _pack(paragraphs, max_chars)]
    return [Chunk(id=f"{doc_id}#{i}", text=p, source=source) for i, p in enumerate(pieces)]


def kb_files(kb_dir: str | Path) -> list[Path]:
    """Markdown files under kb_dir, in a stable order."""
    return sorted(Path(kb_dir).rglob("*.md"))


def chunk_kb(kb_dir: str | Path, *, root: str | Path | None = None) -> list[Chunk]:
    """Chunk every doc in kb_dir. Doc ids are paths relative to kb_dir without `.md`;
    `source` is the path relative to `root` (default: kb_dir's parent, the scenario)."""
    kb_dir = Path(kb_dir)
    root = Path(root) if root is not None else kb_dir.parent
    chunks: list[Chunk] = []
    for path in kb_files(kb_dir):
        doc_id = path.relative_to(kb_dir).with_suffix("").as_posix()
        source = path.relative_to(root).as_posix()
        chunks += chunk(path.read_text(encoding="utf-8"), doc_id=doc_id, source=source)
    return chunks
