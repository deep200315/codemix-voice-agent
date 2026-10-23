"""Dataset manifest for a gated, split synthetic set: counts, label mix, leakage, hashes.

Committed to results/ so every fine-tuned model traces back to the exact data (plan §8.5).
"""

import hashlib
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from pydantic import Field

from codemix.domain.base import DomainModel
from codemix.domain.synth import SynthRow


class SplitStats(DomainModel):
    rows: int
    dialogues: int
    templates: int
    by_lang: dict[str, int]
    by_situation: dict[str, int]
    by_emotion: dict[str, int]
    by_action: dict[str, int]
    cited_share: float = Field(description="Share of replies citing at least one KB chunk")
    mean_history_turns: float


class SynthDatasetStats(DomainModel):
    train: SplitStats
    test: SplitStats
    rejected: int
    shared_templates: int = Field(description="Templates in both splits; must be 0")
    files: dict[str, str] = Field(default_factory=dict, description="file name -> sha256")


def _counts(values: Sequence[str]) -> dict[str, int]:
    return dict(sorted(Counter(values).items()))


def split_stats(rows: Sequence[SynthRow]) -> SplitStats:
    n = len(rows)
    return SplitStats(
        rows=n,
        dialogues=len({r.dialogue_id for r in rows}),
        templates=len({r.template_id for r in rows}),
        by_lang=_counts([r.persona.lang.value for r in rows]),
        by_situation=_counts([r.situation for r in rows]),
        by_emotion=_counts([r.reply.emotion.value for r in rows]),
        by_action=_counts([r.reply.action.value for r in rows]),
        cited_share=sum(bool(r.reply.citations) for r in rows) / n if n else 0.0,
        mean_history_turns=sum(len(r.history) for r in rows) / n if n else 0.0,
    )


def dataset_stats(
    train: Sequence[SynthRow], test: Sequence[SynthRow], *, rejected: int
) -> SynthDatasetStats:
    shared = {r.template_id for r in train} & {r.template_id for r in test}
    return SynthDatasetStats(
        train=split_stats(train),
        test=split_stats(test),
        rejected=rejected,
        shared_templates=len(shared),
    )


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pct_row(name: str, train: dict[str, int], test: dict[str, int], nt: int, ns: int) -> str:
    keys = sorted(set(train) | set(test))
    cells = ", ".join(
        f"{k} {100 * train.get(k, 0) / nt:.0f}% / {100 * test.get(k, 0) / ns:.0f}%" for k in keys
    )
    return f"| {name} | {cells} |"


def to_markdown(s: SynthDatasetStats) -> str:
    tr, te = s.train, s.test
    nt, ns = max(tr.rows, 1), max(te.rows, 1)
    return "\n".join(
        [
            "### Synthetic dialogues (train / test)",
            "",
            "| | train | test |",
            "|---|---|---|",
            f"| rows | {tr.rows} | {te.rows} |",
            f"| dialogues | {tr.dialogues} | {te.dialogues} |",
            f"| templates | {tr.templates} | {te.templates} |",
            f"| replies citing the KB | {tr.cited_share:.0%} | {te.cited_share:.0%} |",
            f"| mean history turns | {tr.mean_history_turns:.1f} | {te.mean_history_turns:.1f} |",
            "",
            f"Rejected by the quality gate: {s.rejected}. "
            f"Templates shared by train and test: **{s.shared_templates}**.",
            "",
            "| label | train % / test % |",
            "|---|---|",
            _pct_row("language", tr.by_lang, te.by_lang, nt, ns),
            _pct_row("emotion", tr.by_emotion, te.by_emotion, nt, ns),
            _pct_row("action", tr.by_action, te.by_action, nt, ns),
            "",
        ]
    )
