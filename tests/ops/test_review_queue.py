import sys
import types
from pathlib import Path
from typing import Any

import pytest

from codemix.domain.dialogue import Turn
from codemix.domain.enums import Speaker
from codemix.domain.reply import AgentReply
from codemix.domain.review import ReviewItem
from codemix.ops.review_queue import ArgillaReviewQueue, JsonlReviewQueue, ReviewQueue


def _item(i: int = 0, **update: Any) -> ReviewItem:
    data: dict[str, Any] = {
        "id": f"turn-{i}",
        "reasons": ("low_confidence",),
        "config_name": "baseline",
        "caller_text": "kal dunga",
        "reply": AgentReply(text="Theek hai."),
        "history": (Turn(speaker=Speaker.AGENT, text="Namaste"),),
    }
    return ReviewItem.model_validate({**data, **update})


def test_jsonl_queue_dedups_and_labels(tmp_path: Path) -> None:
    queue = JsonlReviewQueue(tmp_path / "review" / "queue.jsonl")
    assert isinstance(queue, ReviewQueue)
    assert queue.push([_item(0), _item(1), _item(0)]) == 2
    assert queue.push([_item(1)]) == 0
    assert queue.labelled() == []

    fixed = queue.label("turn-1", corrected_text="kal de dunga")
    assert fixed.labelled and fixed.corrected_text == "kal de dunga"
    assert [i.id for i in queue.labelled()] == ["turn-1"]
    assert [i.id for i in queue.read()] == ["turn-0", "turn-1"]
    with pytest.raises(KeyError):
        queue.label("nope", corrected_text="x")


class _FakeArgilla(types.ModuleType):
    """Just enough of the argilla 2.x surface to record what the queue sends."""

    def __init__(self) -> None:
        super().__init__("argilla")
        self.logged: list[Any] = []
        self.created: list[str] = []
        fake = self

        class Records:
            def log(self, records: list[Any]) -> None:
                fake.logged.extend(records)

        class Dataset:
            def __init__(self, name: str, **_: Any) -> None:
                self.name = name
                self.records = Records()

            def create(self) -> "Dataset":
                fake.created.append(self.name)
                return self

        class Client:
            def __init__(self, **_: Any) -> None:
                pass

            def datasets(self, name: str, workspace: str | None = None) -> None:
                return None

        def record(**kw: Any) -> dict[str, Any]:
            return kw

        def make(**kw: Any) -> dict[str, Any]:
            return kw

        self.Argilla = Client
        self.Dataset = Dataset
        self.Record = record
        self.Settings = self.TextField = self.TextQuestion = make
        self.TermsMetadataProperty = make


def test_argilla_queue_logs_records(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeArgilla()
    monkeypatch.setitem(sys.modules, "argilla", fake)
    queue = ArgillaReviewQueue("review", api_url="http://localhost:6900")
    assert queue.push([_item(0, failures=("forbidden",))]) == 1
    assert fake.created == ["review"]
    (rec,) = fake.logged
    assert rec["id"] == "turn-0"
    assert rec["fields"]["caller_text"] == "kal dunga"
    assert "agent: Namaste" in rec["fields"]["context"]
    assert "forbidden" in rec["fields"]["context"]
    assert rec["metadata"] == {"reason": "low_confidence", "config": "baseline"}


def test_argilla_missing_gives_an_install_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "argilla", None)  # import raises ImportError
    with pytest.raises(ImportError, match=r"\[ops\]"):
        ArgillaReviewQueue().push([_item()])
    assert ArgillaReviewQueue().push([]) == 0
