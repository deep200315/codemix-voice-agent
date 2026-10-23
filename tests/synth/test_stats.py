from pathlib import Path

import pytest

from codemix.domain.dialogue import Turn
from codemix.domain.enums import Action, Emotion, Lang, Speaker
from codemix.domain.reply import AgentReply
from codemix.domain.synth import SynthPersona, SynthRow
from codemix.synth.stats import dataset_stats, file_sha256, to_markdown


def row(tid: str, lang: Lang, emotion: Emotion, cites: tuple[str, ...] = ()) -> SynthRow:
    return SynthRow(
        template_id=tid,
        dialogue_id=f"{tid}-d",
        scenario="collections",
        persona=SynthPersona(lang=lang, english_share=0.5, mood="calm", age_band="26-40"),
        situation="salary_delay",
        history=(
            Turn(speaker=Speaker.AGENT, text="namaste"),
            Turn(speaker=Speaker.USER, text="haan"),
        ),
        reply=AgentReply(text="ji", emotion=emotion, action=Action.CONTINUE, citations=cites),
    )


def test_stats_counts_distributions_and_leakage() -> None:
    train = [
        row("a", Lang.HI_EN, Emotion.EMPATHETIC, ("late_fees#1",)),
        row("b", Lang.TE_EN, Emotion.NEUTRAL),
    ]
    test = [row("c", Lang.HI_EN, Emotion.NEUTRAL)]
    s = dataset_stats(train, test, rejected=1)
    assert (s.train.rows, s.test.rows, s.rejected) == (2, 1, 1)
    assert s.train.templates == 2 and s.shared_templates == 0
    assert s.train.by_lang == {"hi-en": 1, "te-en": 1}
    assert s.train.by_emotion["empathetic"] == 1
    assert s.train.cited_share == pytest.approx(0.5)
    assert s.train.mean_history_turns == 2.0
    assert "| rows |" in to_markdown(s)


def test_shared_templates_are_reported() -> None:
    s = dataset_stats(
        [row("a", Lang.HI_EN, Emotion.NEUTRAL)], [row("a", Lang.HI_EN, Emotion.NEUTRAL)], rejected=0
    )
    assert s.shared_templates == 1


def test_file_sha256(tmp_path: Path) -> None:
    p = tmp_path / "x.jsonl"
    p.write_text("abc", encoding="utf-8")
    assert file_sha256(p).startswith("ba7816bf")
