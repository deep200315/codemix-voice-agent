"""Where review items go: a JSONL file by default, an Argilla dataset when it is installed."""

import importlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from codemix.domain.reply import AgentReply
from codemix.domain.review import ReviewItem


@runtime_checkable
class ReviewQueue(Protocol):
    def push(self, items: Sequence[ReviewItem]) -> int:
        """Queue items; returns how many were new."""
        ...


class JsonlReviewQueue:
    """One item per line. Pushing an id that is already queued is a no-op, so reruns are safe."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def read(self) -> list[ReviewItem]:
        if not self.path.exists():
            return []
        text = self.path.read_text(encoding="utf-8")
        return [ReviewItem.model_validate_json(ln) for ln in text.splitlines() if ln.strip()]

    def push(self, items: Sequence[ReviewItem]) -> int:
        seen = {i.id for i in self.read()}
        new = []
        for item in items:
            if item.id not in seen:
                seen.add(item.id)
                new.append(item)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.writelines(i.model_dump_json() + "\n" for i in new)
        return len(new)

    def label(
        self,
        item_id: str,
        *,
        corrected_text: str | None = None,
        corrected_reply: AgentReply | None = None,
    ) -> ReviewItem:
        """Record an annotator's correction (rewrites the file atomically)."""
        items = self.read()
        index = next((n for n, i in enumerate(items) if i.id == item_id), None)
        if index is None:
            raise KeyError(item_id)
        update = {"corrected_text": corrected_text, "corrected_reply": corrected_reply}
        items[index] = items[index].model_copy(update=update)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text("".join(i.model_dump_json() + "\n" for i in items), encoding="utf-8")
        tmp.replace(self.path)
        return items[index]

    def labelled(self) -> list[ReviewItem]:
        return [i for i in self.read() if i.labelled]


def _context(item: ReviewItem) -> str:
    turns = [f"{t.speaker}: {t.text}" for t in item.history]
    turns += [f"failed checks: {', '.join(item.failures)}"] if item.failures else []
    return "\n".join(turns) or "-"


class ArgillaReviewQueue:
    """An Argilla 2.x dataset (`argilla` ships in the [ops] extra; imported on first push)."""

    def __init__(
        self,
        dataset: str = "codemix-review",
        *,
        workspace: str | None = None,
        api_url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.dataset_name = dataset
        self.workspace = workspace
        self.api_url = api_url
        self.api_key = api_key

    def _rg(self) -> Any:
        try:
            return importlib.import_module("argilla")
        except ImportError as e:
            raise ImportError(
                "ArgillaReviewQueue needs argilla: pip install -e '.[ops]' "
                "(or use JsonlReviewQueue)"
            ) from e

    def _dataset(self, rg: Any) -> Any:
        client = rg.Argilla(api_url=self.api_url, api_key=self.api_key)
        found = client.datasets(name=self.dataset_name, workspace=self.workspace)
        if found is not None:
            return found
        settings = rg.Settings(
            fields=[rg.TextField(name=n) for n in ("caller_text", "reply", "context")],
            questions=[
                rg.TextQuestion(name="corrected_text", required=False),
                rg.TextQuestion(name="corrected_reply", required=False),
            ],
            metadata=[rg.TermsMetadataProperty(name=n) for n in ("reason", "config")],
        )
        ds = rg.Dataset(
            name=self.dataset_name, workspace=self.workspace, settings=settings, client=client
        )
        return ds.create()

    def push(self, items: Sequence[ReviewItem]) -> int:
        if not items:
            return 0
        rg = self._rg()
        records = [
            rg.Record(
                id=i.id,
                fields={
                    "caller_text": i.caller_text or "-",
                    "reply": i.reply.to_json() if i.reply else "-",
                    "context": _context(i),
                },
                metadata={"reason": ",".join(i.reasons), "config": i.config_name},
            )
            for i in items
        ]
        self._dataset(rg).records.log(records)
        return len(records)
