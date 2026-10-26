"""Append-only JSONL log of (row, model) replies, so a long small-vs-large run can resume.

Same layout as `DialogueProgressLog`: `<name>.jsonl` plus `<name>.meta.json`.
"""

from pathlib import Path

from pydantic import ValidationError

from codemix.domain.router_pairs import PairRunMeta, SideReply


class PairProgressLog:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.meta_path = self.path.with_suffix(".meta.json")

    def start(self, meta: PairRunMeta) -> None:
        """Begin a fresh run (truncates any previous log)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._write_meta(meta)
        self.path.write_text("", encoding="utf-8")

    def append(self, row: SideReply) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(row.model_dump_json() + "\n")
            f.flush()

    def read(self) -> tuple[PairRunMeta | None, list[SideReply]]:
        meta = (
            PairRunMeta.model_validate_json(self.meta_path.read_text(encoding="utf-8"))
            if self.meta_path.exists()
            else None
        )
        if not self.path.exists():
            return meta, []
        lines = [ln for ln in self.path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rows = []
        for i, line in enumerate(lines):
            try:
                rows.append(SideReply.model_validate_json(line))
            except ValidationError:
                if i == len(lines) - 1:  # torn write while the run is still appending
                    break
                raise
        return meta, rows

    def resume(self, meta: PairRunMeta) -> list[SideReply]:
        """Replies already logged by this same run; starts a fresh log if there is none."""
        old_meta, done = self.read()
        if old_meta is None:
            self.start(meta)
            return []
        if not old_meta.same_run(meta):
            raise ValueError(f"{self.path} belongs to a different run: {old_meta}")
        self._write_meta(meta)  # records the new total
        self._drop_torn_tail()
        return done

    def _write_meta(self, meta: PairRunMeta) -> None:
        self.meta_path.write_text(meta.model_dump_json(indent=2), encoding="utf-8")

    def _drop_torn_tail(self) -> None:
        """Cut a half-written last line, so the next append starts on a fresh line."""
        data = self.path.read_bytes() if self.path.exists() else b""
        if data and not data.endswith(b"\n"):
            self.path.write_bytes(data[: data.rfind(b"\n") + 1])
