from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

gr = pytest.importorskip("gradio")

from codemix.apps.mos.app import build_blocks, build_mos_app  # noqa: E402
from codemix.apps.mos.clips import load_clips  # noqa: E402
from codemix.apps.mos.store import RatingStore  # noqa: E402
from codemix.apps.mos.study import MosStudy, RaterState  # noqa: E402
from codemix.domain.enums import Emotion  # noqa: E402


def _handlers(blocks: Any) -> dict[str, Callable[..., Any]]:
    return {fn.fn.__name__: fn.fn for fn in blocks.fns.values() if fn.fn is not None}


def test_build_mos_app_constructs_over_two_systems(manifests: list[Path], tmp_path: Path) -> None:
    app = build_mos_app(manifests, tmp_path / "ratings.jsonl")
    assert isinstance(app, gr.Blocks)
    radios = {b.label: b for b in app.blocks.values() if isinstance(b, gr.Radio)}
    mos = radios["How natural does this voice sound?"]
    assert sorted(value for _, value in mos.choices) == [1, 2, 3, 4, 5]
    emotion = radios["Which emotion does this sound like?"]
    assert [value for _, value in emotion.choices] == [e.value for e in Emotion]
    assert set(_handlers(app)) == {"on_start", "on_submit"}
    assert not (tmp_path / "ratings.jsonl").exists()


def test_handlers_clear_answers_only_after_a_recorded_rating(
    manifests: list[Path], tmp_path: Path, make_loader: Callable[[], Any]
) -> None:
    study = MosStudy(load_clips(manifests), RatingStore(tmp_path / "r.jsonl"), load=make_loader())
    handlers = _handlers(build_blocks(study))

    state, progress, audio, *_ = handlers["on_start"]("alice")
    assert isinstance(state, RaterState) and progress == "Clip 1 of 20" and audio is not None
    kept = handlers["on_submit"](state, 4, None)
    assert kept[0] == state and kept[3:5] == (4, None)
    moved = handlers["on_submit"](state, 4, "firm")
    assert moved[0].index == 1 and moved[3:5] == (None, None)
