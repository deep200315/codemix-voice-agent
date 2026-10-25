"""Blind MOS / emotion-agreement listening test over `codemix render-tts` manifests (plan.md §4)."""

from collections.abc import Sequence
from pathlib import Path

import gradio as gr

from codemix.apps.mos.clips import load_clips
from codemix.apps.mos.store import RatingStore
from codemix.apps.mos.study import GradioAudio, MosStudy, RaterState
from codemix.domain.enums import Emotion

INSTRUCTIONS = """# Voice rating
Use headphones. For each clip, rate **how natural the voice sounds** and pick **which
emotion it sounds like**. Clips come in a random order. To resume later, use the same
rater id."""

# ITU-T P.800 absolute category rating labels.
ACR_CHOICES = [
    ("5 · Excellent", 5),
    ("4 · Good", 4),
    ("3 · Fair", 3),
    ("2 · Poor", 2),
    ("1 · Bad", 1),
]
EMOTION_CHOICES = [(e.value.title(), e.value) for e in Emotion]

Outputs = tuple[RaterState, str, GradioAudio | None, int | None, str | None, str]


def build_blocks(study: MosStudy) -> gr.Blocks:
    def on_start(rater_id: str) -> Outputs:
        state, view = study.start(rater_id)
        return state, view.progress, view.audio, None, None, view.message

    def on_submit(state: RaterState, mos: int | None, emotion: str | None) -> Outputs:
        nxt, view = study.submit(state, mos, emotion)
        if nxt.index != state.index:  # moved on: clear the answers
            mos, emotion = None, None
        return nxt, view.progress, view.audio, mos, emotion, view.message

    demo = gr.Blocks(title="Voice rating", analytics_enabled=False)
    with demo:
        gr.Markdown(INSTRUCTIONS)
        state = gr.State(RaterState())
        with gr.Row():
            rater = gr.Textbox(label="Rater id", placeholder="e.g. your initials")
            start = gr.Button("Start", variant="primary")
        progress = gr.Markdown()
        audio = gr.Audio(type="numpy", label="Clip", interactive=False)
        mos = gr.Radio(ACR_CHOICES, label="How natural does this voice sound?")
        emotion = gr.Radio(EMOTION_CHOICES, label="Which emotion does this sound like?")
        submit = gr.Button("Submit and next", variant="primary")
        message = gr.Markdown()
        outputs = [state, progress, audio, mos, emotion, message]
        start.click(on_start, inputs=[rater], outputs=outputs)
        submit.click(on_submit, inputs=[state, mos, emotion], outputs=outputs)
    return demo


def build_mos_app(
    manifests: Sequence[str | Path], ratings_path: str | Path, *, seed: str = ""
) -> gr.Blocks:
    """One or more systems' manifests; every rating is appended to `ratings_path` (JSONL)."""
    return build_blocks(MosStudy(load_clips(manifests), RatingStore(ratings_path), seed=seed))
