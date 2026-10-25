from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from codemix.domain.asr_eval import AsrUtterance, ErrorCounts
from codemix.domain.dialogue import Turn
from codemix.domain.drift import ReferenceWindow
from codemix.domain.enums import Lang, Route, Speaker
from codemix.domain.reply import AgentReply
from codemix.domain.synth import SynthPersona, SynthRow
from codemix.domain.traffic import TrafficRecord
from codemix.ops.drift.features import build_reference, extract_features
from codemix.ops.drift.sources import read_sources, to_sample

MakeRecord = Callable[..., TrafficRecord]


def _synth_row() -> SynthRow:
    return SynthRow(
        template_id="tpl-a",
        dialogue_id="tpl-a-0",
        scenario="collections",
        persona=SynthPersona(lang=Lang.TE_EN, english_share=0.4, mood="calm", age_band="26-40"),
        situation="salary_delay",
        history=(
            Turn(speaker=Speaker.AGENT, text="Namaskaram, EMI gurinchi call chesanu."),
            Turn(speaker=Speaker.USER, text="Salary inka raaledu andi"),
        ),
        reply=AgentReply(text="Sare andi."),
    )


def _asr_utt() -> AsrUtterance:
    zero = ErrorCounts.zero()
    return AsrUtterance(
        id="u1",
        tags=("code_mixed",),
        audio_s=2.0,
        ref_norm="kal dunga",
        hyp_norm="kal dunga",
        hyp_raw="kal dunga",
        confidence=0.7,
        words=zero,
        words_scoring=zero,
        chars=zero,
        decode_s=0.1,
        finished_at=datetime(2026, 10, 1, tzinfo=UTC),
    )


def test_samples_from_each_source(make_record: MakeRecord) -> None:
    live = to_sample(make_record(confidence=0.42, route=Route.LARGE))
    assert (live.text, live.asr_confidence, live.route) == (
        "kal tak payment kar dunga",
        0.42,
        Route.LARGE,
    )
    synth = to_sample(_synth_row())
    assert synth.text == "Salary inka raaledu andi"  # the last caller turn
    assert synth.lang is Lang.TE_EN and synth.asr_confidence is None
    asr = to_sample(_asr_utt())
    assert asr.asr_confidence == 0.7 and asr.lang is None


def test_cold_turns_carry_no_latency(make_record: MakeRecord) -> None:
    window = extract_features([make_record(cold=True), make_record(latency_ms=800.0)])
    assert window.scalars["latency_ms"].tolist() == pytest.approx([800.0])
    assert window.n_turns == 2


def test_missing_features_are_skipped_not_imputed(make_record: MakeRecord) -> None:
    window = extract_features([make_record(text=None, route=Route.CLARIFY), _synth_row()])
    assert window.scalars["asr_confidence"].size == 0
    assert window.scalars["indic_share"].size == 1
    assert window.categoricals["route"] == ["clarify"]
    assert window.categoricals["lang"] == ["hi-en", "te-en"]


def test_unknown_language_takes_the_best_matching_pair(make_record: MakeRecord) -> None:
    telugu = "salary inka raaledu andi"
    window = extract_features([make_record(telugu, lang=None)])
    assert window.scalars["indic_share"].tolist() == pytest.approx([0.75])


def test_build_reference_round_trips_and_caps_embeddings(make_record: MakeRecord) -> None:
    records = [make_record(f"kal {i} tak dunga", confidence=0.5 + i / 400) for i in range(100)]

    def embed(texts: list[str]) -> np.ndarray:
        return np.arange(len(texts) * 3, dtype=float).reshape(len(texts), 3)

    ref = build_reference(records, embed=embed, embedder="toy", max_embeddings=16, seed=0)
    assert ref.n_turns == 100 and ref.embedder == "toy"
    assert len(ref.embeddings) == 16 and len(ref.embeddings[0]) == 3
    conf = ref.features["asr_confidence"]
    assert conf.kind == "scalar" and len(conf.edges) == 9
    assert sum(conf.proportions) == pytest.approx(1.0)
    route = ref.features["route"]
    assert route.categories == ("small",) and route.proportions == (1.0, 0.0)
    assert "latency_ms" in ref.features
    assert ReferenceWindow.model_validate_json(ref.model_dump_json()) == ref


def test_read_sources_detects_the_row_type(tmp_path: Path, make_record: MakeRecord) -> None:
    path = tmp_path / "mixed.jsonl"
    rows = [make_record(), _synth_row(), _asr_utt()]
    path.write_text("".join(r.model_dump_json() + "\n" for r in rows), encoding="utf-8")
    assert [type(s).__name__ for s in read_sources(path)] == [
        "TrafficRecord",
        "SynthRow",
        "AsrUtterance",
    ]
