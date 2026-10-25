import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from codemix.components.llm.scenario_prompt import ScenarioPrompt
from codemix.domain.retrieval import Chunk
from codemix.domain.sft import SftExample, SftSource
from codemix.domain.synth import SynthRow
from codemix.training.sft_data import build_sft_examples
from codemix.training.sft_export import (
    assign_splits,
    read_manifest,
    shared_templates,
    write_mlx_chat_jsonl,
)

MakeRow = Callable[..., SynthRow]
SOURCE = SftSource(
    scenario="collections", retriever="fake", embedder="none", k=2, prompt_sha256="x"
)


@pytest.fixture
def examples(
    prompt: ScenarioPrompt, retriever: Any, kb: list[Chunk], make_row: MakeRow
) -> tuple[list[SftExample], list[SftExample]]:
    # 30 train templates x 2 rows; 4 test templates x 2 rows.
    train = [make_row(f"tr-{t:02d}", turn=i) for t in range(30) for i in range(2)]
    test = [make_row(f"te-{t}", turn=i) for t in range(4) for i in range(2)]
    build = build_sft_examples
    return build(train, prompt, retriever, kb=kb, k=2), build(test, prompt, retriever, kb=kb, k=2)


def _templates(examples: list[SftExample]) -> set[str]:
    return {e.template_id for e in examples}


def test_no_template_appears_in_two_splits(
    examples: tuple[list[SftExample], list[SftExample]],
) -> None:
    train, test = examples
    splits = assign_splits(train, test, valid_frac=0.2, seed=1)
    assert len(_templates(splits["valid"])) == 6  # round(0.2 * 30)
    assert _templates(splits["valid"]) <= _templates(train)  # valid never takes test rows
    assert splits["test"] == test
    names = ("train", "valid", "test")
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            assert _templates(splits[a]).isdisjoint(_templates(splits[b])), (a, b)  # type: ignore[index]
    assert shared_templates(splits) == 0
    assert sum(len(v) for v in splits.values()) == len(train) + len(test)


def test_train_test_overlap_is_refused(
    examples: tuple[list[SftExample], list[SftExample]],
) -> None:
    train, test = examples
    with pytest.raises(ValueError, match="both train and test"):
        assign_splits(train, [*test, train[0]])


def test_writes_mlx_files_and_manifest(
    tmp_path: Path, examples: tuple[list[SftExample], list[SftExample]]
) -> None:
    train, test = examples
    manifest = write_mlx_chat_jsonl(
        train, test, tmp_path, source=SOURCE, valid_frac=0.2, seed=1, token_counter=lambda m: 7
    )
    splits = assign_splits(train, test, valid_frac=0.2, seed=1)
    for name in ("train", "valid", "test"):
        path = tmp_path / f"{name}.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines()
        assert lines == [e.mlx_line() for e in splits[name]]  # type: ignore[index]
        assert all(list(json.loads(line)) == ["messages"] for line in lines)
        stats = manifest.splits[name]  # type: ignore[index]
        assert stats.rows == len(lines) and stats.max_tokens == 7
        assert stats.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert manifest.shared_templates == 0 and manifest.max_tokens == 7
    assert manifest.splits["train"].templates == 24 and manifest.splits["test"].templates == 4
    assert manifest.gold_context["test"].rows == 8
    assert read_manifest(tmp_path) == manifest
