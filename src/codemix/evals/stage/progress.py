"""Append-only JSONL log of decoded utterances: live dashboards and crash-safe resume."""

from pathlib import Path

from pydantic import ValidationError

from codemix.domain.asr_eval import AsrRunMeta, AsrUtterance


class ProgressLog:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.meta_path = self.path.with_suffix(".meta.json")

    def start(self, meta: AsrRunMeta) -> None:
        """Begin a fresh run (truncates any previous log)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.meta_path.write_text(meta.model_dump_json(indent=2), encoding="utf-8")
        self.path.write_text("", encoding="utf-8")

    def append(self, utt: AsrUtterance) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(utt.model_dump_json() + "\n")
            f.flush()

    def read(self) -> tuple[AsrRunMeta | None, list[AsrUtterance]]:
        meta = (
            AsrRunMeta.model_validate_json(self.meta_path.read_text(encoding="utf-8"))
            if self.meta_path.exists()
            else None
        )
        if not self.path.exists():
            return meta, []
        lines = [ln for ln in self.path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        utts = []
        for i, line in enumerate(lines):
            try:
                utts.append(AsrUtterance.model_validate_json(line))
            except ValidationError:
                if i == len(lines) - 1:  # torn write while the run is still appending
                    break
                raise
        return meta, utts
