"""Append-only JSONL log of scored dialogue rows, so long LLM evals can resume after a crash.

Same layout as the ASR `ProgressLog`: `<name>.jsonl` plus `<name>.meta.json`.
"""

from pathlib import Path

from pydantic import ValidationError

from codemix.domain.dialogue_eval import DialogueRowResult, DialogueRunMeta


class DialogueProgressLog:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.meta_path = self.path.with_suffix(".meta.json")

    def start(self, meta: DialogueRunMeta) -> None:
        """Begin a fresh run (truncates any previous log)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.meta_path.write_text(meta.model_dump_json(indent=2), encoding="utf-8")
        self.path.write_text("", encoding="utf-8")

    def append(self, row: DialogueRowResult) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(row.model_dump_json() + "\n")
            f.flush()

    def read(self) -> tuple[DialogueRunMeta | None, list[DialogueRowResult]]:
        meta = (
            DialogueRunMeta.model_validate_json(self.meta_path.read_text(encoding="utf-8"))
            if self.meta_path.exists()
            else None
        )
        if not self.path.exists():
            return meta, []
        lines = [ln for ln in self.path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rows = []
        for i, line in enumerate(lines):
            try:
                rows.append(DialogueRowResult.model_validate_json(line))
            except ValidationError:
                if i == len(lines) - 1:  # torn write while the run is still appending
                    break
                raise
        return meta, rows

    def resume(self, meta: DialogueRunMeta) -> list[DialogueRowResult]:
        """Rows already scored by this same run; starts a fresh log if there is none."""
        old_meta, done = self.read()
        if old_meta is None:
            self.start(meta)
            return []
        if not old_meta.same_run(meta):
            raise ValueError(f"{self.path} belongs to a different run: {old_meta}")
        return done
