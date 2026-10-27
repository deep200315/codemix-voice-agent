"""Gradio demo: talk to the agent, flip baseline/improved, watch per-stage latency (plan.md §5)."""

import uuid
from collections.abc import Mapping
from pathlib import Path

import gradio as gr

from codemix.apps.demo.log import DemoLog
from codemix.apps.demo.turn import LATENCY_HEADERS, GradioAudio, run_demo_turn
from codemix.apps.pipeline_cache import PipelineCache
from codemix.config.loader import load_pipeline_config

INTRO = """# Code-mixed voice agent
Hinglish / Tenglish loan-reminder calls. Record (it sends when you stop), upload a clip, or
type what the caller says, then compare **baseline** and **improved**. *Cold* marks the first
call of a stage in this process; pipelines load on first use."""


def list_scenarios(scenarios_dir: str | Path) -> list[str]:
    return sorted(p.parent.name for p in Path(scenarios_dir).glob("*/config.yaml"))


def _new_session() -> str:
    return uuid.uuid4().hex


def build_blocks(
    pipelines: PipelineCache, scenarios: list[str], log: DemoLog | None = None
) -> gr.Blocks:
    labels = pipelines.names
    default_scenario = pipelines.configs[labels[0]].scenario

    def on_send(
        audio: GradioAudio | None, text: str, label: str, scenario: str | None, session_id: str
    ) -> tuple[GradioAudio | None, str, str, list[list[str]], str, str, str]:
        turn = run_demo_turn(pipelines, label, scenario, audio, session_id, text=text, log=log)
        return turn.audio, turn.transcript, turn.reply, turn.latency, turn.status, "", turn.details

    def on_new_call() -> tuple[str, None, str, str, list[list[str]], str, str, str]:
        cleared = "New call: the dialogue history is cleared."
        return _new_session(), None, "", "", [], cleared, "", ""

    demo = gr.Blocks(title="Codemix voice agent", analytics_enabled=False)
    with demo:
        gr.Markdown(INTRO)
        session = gr.State(_new_session)
        with gr.Row():
            with gr.Column():
                mic = gr.Audio(sources=["microphone", "upload"], type="numpy", label="Caller audio")
                typed = gr.Textbox(
                    label="...or type what the caller says (skips speech recognition)",
                    placeholder="e.g. Hello andi, ee nela salary late ayyindi",
                )
                system = gr.Radio(labels, value=labels[0], label="System")
                scenario = gr.Dropdown(
                    scenarios or [default_scenario], value=default_scenario, label="Scenario"
                )
                with gr.Row():
                    send = gr.Button("Send", variant="primary")
                    new_call = gr.Button("New call")
                status = gr.Markdown()
            with gr.Column():
                reply_audio = gr.Audio(
                    type="numpy", label="Agent reply", interactive=False, autoplay=True
                )
                transcript = gr.Markdown(label="Transcript")
                reply = gr.Markdown(label="Reply")
                latency = gr.Dataframe(
                    headers=LATENCY_HEADERS, label="Latency per stage", interactive=False
                )
                with gr.Accordion("Turn details (what the caller doesn't see)", open=False):
                    details = gr.Markdown()
        inputs = [mic, typed, system, scenario, session]
        outputs = [reply_audio, transcript, reply, latency, status, typed, details]
        send.click(on_send, inputs=inputs, outputs=outputs)
        typed.submit(on_send, inputs=inputs, outputs=outputs)
        mic.stop_recording(on_send, inputs=inputs, outputs=outputs)
        new_call.click(on_new_call, outputs=[session, *outputs])
    return demo


def build_demo(
    configs: Mapping[str, str | Path],
    scenarios_dir: str | Path = "scenarios",
    *,
    log_dir: str | Path | None = None,
) -> gr.Blocks:
    """`configs` maps a UI label (e.g. baseline / improved) to a pipeline YAML.

    YAMLs are validated now; models load on the first turn that uses them. With `log_dir`,
    every turn is logged in full there (`apps/demo/log.py`).
    """
    if not configs:
        raise ValueError("build_demo needs at least one config")
    loaded = {label: load_pipeline_config(path) for label, path in configs.items()}
    log = DemoLog(log_dir) if log_dir is not None else None
    return build_blocks(PipelineCache(loaded, scenarios_dir), list_scenarios(scenarios_dir), log)
