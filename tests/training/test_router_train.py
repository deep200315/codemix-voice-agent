from collections.abc import Callable
from pathlib import Path

import pytest

from codemix.domain.routing import TurnFeatures
from codemix.domain.routing_eval import RouterLabel
from codemix.services.routing.learned import LearnedRouter
from codemix.training.router_train import (
    read_labels,
    train_router,
    train_router_file,
    training_arrays,
    write_labels,
)

MakeLabels = Callable[..., list[RouterLabel]]
pytest.importorskip("sklearn")


def test_label_is_large_only_when_it_wins_by_more_than_delta(make_labels: MakeLabels) -> None:
    row = make_labels(1)[0].model_copy(update={"small_score": 3.0, "large_score": 3.5})
    _, y = training_arrays([row], delta=0.4)
    assert y.tolist() == [1]
    _, y = training_arrays([row], delta=0.5)
    assert y.tolist() == [0]


def test_trained_router_separates_hard_from_easy_turns(make_labels: MakeLabels) -> None:
    router = train_router(make_labels(200), delta=0.5)
    hard = TurnFeatures(
        intent="dispute", asr_confidence=0.9, turn_index=1, dispute_flag=True, utterance_length=8
    )
    easy = TurnFeatures(intent="other", asr_confidence=0.9, turn_index=1, utterance_length=8)
    assert router.prob_large(hard) > 0.8
    assert router.prob_large(easy) < 0.2


def test_single_class_labels_are_rejected(make_labels: MakeLabels) -> None:
    rows = [r.model_copy(update={"large_score": r.small_score}) for r in make_labels(20)]
    with pytest.raises(ValueError, match="both classes"):
        train_router(rows, delta=0.0)


def test_embeddings_must_agree_in_size(make_labels: MakeLabels) -> None:
    rows = make_labels(20)
    rows[0] = rows[0].model_copy(update={"embedding": (0.1, 0.2)})
    with pytest.raises(ValueError, match="embedding"):
        training_arrays(rows, delta=0.0)


def test_train_from_file_saves_a_loadable_router(make_labels: MakeLabels, tmp_path: Path) -> None:
    labels = write_labels(make_labels(120), tmp_path / "router_labels.jsonl")
    assert len(read_labels(labels)) == 120
    summary = train_router_file(labels, tmp_path / "models" / "router.json", delta=0.5)
    assert summary.n_rows == 120 and 0 < summary.n_large < 120
    assert summary.train_accuracy > 0.9
    loaded = LearnedRouter.load(summary.model_path)
    assert loaded.threshold == 0.5


def test_bad_label_lines_report_their_line_number(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    path.write_text('{"features": {}}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"labels.jsonl:1"):
        read_labels(path)
