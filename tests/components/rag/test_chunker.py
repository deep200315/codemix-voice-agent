from pathlib import Path

from codemix.components.rag.chunker import chunk, chunk_kb

DOC = """\
<!-- hidden note -->
# Title

Intro paragraph.

## First

Body one.

### Sub

Nested body.

```
# not a heading
```

## Second

Body two.
"""


def test_heading_paths_ids_and_sources() -> None:
    chunks = chunk(DOC, doc_id="doc", source="kb/doc.md")
    assert [c.id for c in chunks] == ["doc#0", "doc#1", "doc#2", "doc#3"]
    assert chunks[0].text == "Title\n\nIntro paragraph."
    assert chunks[1].text == "Title > First\n\nBody one."
    assert chunks[2].text.startswith("Title > First > Sub\n\nNested body.")
    assert "# not a heading" in chunks[2].text  # code fences are not headings
    assert chunks[3].text == "Title > Second\n\nBody two."
    assert all(c.source == "kb/doc.md" and c.score is None for c in chunks)


def test_comments_and_empty_sections_are_dropped() -> None:
    chunks = chunk("<!-- x -->\n# Only title\n\n## Empty\n\n## Full\ntext\n", doc_id="d")
    assert [(c.id, c.text) for c in chunks] == [("d#0", "Only title > Full\n\ntext")]


def test_long_section_splits_on_paragraphs() -> None:
    body = "\n\n".join(f"para {i} " + "x" * 40 for i in range(6))
    chunks = chunk(f"# T\n\n{body}\n", doc_id="d", max_chars=100)
    assert len(chunks) == 3
    assert all(c.text.startswith("T\n\npara") for c in chunks)
    assert "para 5" in chunks[-1].text


def test_chunking_is_deterministic() -> None:
    assert chunk(DOC, doc_id="d") == chunk(DOC, doc_id="d")


def test_chunk_kb_uses_relative_paths(tmp_path: Path) -> None:
    kb = tmp_path / "scn" / "kb"
    (kb / "sub").mkdir(parents=True)
    (kb / "b.md").write_text("# B\n\nbee\n", encoding="utf-8")
    (kb / "sub" / "a.md").write_text("# A\n\nay\n", encoding="utf-8")
    chunks = chunk_kb(kb)
    assert [(c.id, c.source) for c in chunks] == [("b#0", "kb/b.md"), ("sub/a#0", "kb/sub/a.md")]


def test_collections_kb_chunks_are_unique_and_fictional(repo_root: Path) -> None:
    kb = repo_root / "scenarios" / "collections" / "kb"
    chunks = chunk_kb(kb)
    assert len(chunks) >= 30
    assert len({c.id for c in chunks}) == len(chunks)
    assert all("FICTIONAL" in p.read_text(encoding="utf-8") for p in kb.glob("*.md"))
    assert not any("FICTIONAL" in c.text for c in chunks)  # the note is a comment
