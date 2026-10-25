"""Real Qwen2.5-3B 4-bit: greedy output with the prefix KV cache equals output without it.

Runs the base model, plus a LoRA adapter when one is on disk (`models/llm_lora_mlx/collections`
or `CODEMIX_TEST_MLX_ADAPTER`).
"""

import importlib.util
import os
from pathlib import Path

import pytest

from codemix.components.llm.chat_llm import ChatLLM
from codemix.components.llm.mlx import load_mlx_runner
from codemix.components.llm.mlx_runner import MlxRunner
from codemix.components.llm.scenario_prompt import ScenarioPrompt, load_scenario_prompt
from codemix.components.rag.chunker import chunk_kb
from codemix.config.stages import MlxLLMConfig
from codemix.domain.dialogue import Turn
from codemix.domain.enums import Emotion, Lang, Speaker
from codemix.domain.llm import Message

MODEL = "mlx-community/Qwen2.5-3B-Instruct-4bit"
ROOT = Path(__file__).resolve().parents[3]
ADAPTER = Path(
    os.environ.get("CODEMIX_TEST_MLX_ADAPTER") or ROOT / "models/llm_lora_mlx/collections"
)


def _model_cached() -> bool:
    if importlib.util.find_spec("mlx_lm") is None:
        return False
    from huggingface_hub import try_to_load_from_cache

    return isinstance(try_to_load_from_cache(MODEL, "config.json"), str)


pytestmark = pytest.mark.skipif(
    not (os.environ.get("CODEMIX_SLOW") and _model_cached()),
    reason=f"loads {MODEL} from the HF cache; set CODEMIX_SLOW=1",
)
_NO_ADAPTER = not (ADAPTER / "adapters.safetensors").is_file()

# (agent line, caller reply, caller language, the six KB chunks retrieved for that turn)
DIALOGUE = [
    (
        "Namaste, Sahaj Finance se Priya bol rahi hoon. Kya main Vikram ji se baat kar rahi hoon?",
        "Haan ji, Vikram bol raha hoon. EMI ke baare mein hai kya?",
        Lang.HI_EN,
        "payment_methods#0 fair_collection_conduct#1 late_fees#0 account_information#0 "
        "fair_collection_conduct#3 privacy_security#0",
    ),
    (
        "Ji, aapki EMI 10 tarikh ko due hai. Kya aap time pe pay kar payenge?",
        "Is baar salary late aayi hai, kuch din ka time mil sakta hai?",
        Lang.HI_EN,
        "extension_policy#0 extension_policy#1 extension_policy#3 partial_payments#0 "
        "hardship_support#0 hardship_support#1",
    ),
    (
        "Ji, aap extension request kar sakte hain, due date se pehle.",
        "Aur agar 5 din late ho gaya to late fee kitna lagega?",
        Lang.HI_EN,
        "late_fees#1 late_fees#2 late_fees#3 late_fees#4 extension_policy#2 grievance_escalation#0",
    ),
    (
        "Grace period 3 din ka hai, uske baad 2% late fee lagti hai.",
        "Nenu already UPI lo pay chesanu andi, malli enduku call chestunnaru?",
        Lang.TE_EN,
        "already_paid#0 already_paid#1 already_paid#2 wrong_debit_disputes#0 "
        "payment_methods#1 wrong_debit_disputes#1",
    ),
]


@pytest.fixture(scope="module")
def scenario() -> ScenarioPrompt:
    return load_scenario_prompt("collections", ROOT / "scenarios")


@pytest.fixture(scope="module")
def prompts(scenario: ScenarioPrompt) -> list[list[Message]]:
    """The opening turn, four caller turns (the last in Tenglish), then the last one retried."""
    llm = ChatLLM(lambda *_: "", scenario, max_tokens=1, temperature=0.0)
    kb = {c.id: c for c in chunk_kb(ROOT / "scenarios" / "collections" / "kb")}
    out = [llm.messages([], [kb["fair_collection_conduct#0"]])]
    history: list[Turn] = []
    for agent, caller, lang, ids in DIALOGUE:
        history += [
            Turn(speaker=Speaker.AGENT, text=agent, emotion=Emotion.NEUTRAL),
            Turn(speaker=Speaker.USER, text=caller, lang=lang),
        ]
        out.append(llm.messages(history, [kb[i] for i in ids.split()]))
    return [*out, out[-1]]


@pytest.fixture(
    scope="module",
    params=[
        pytest.param(None, id="base"),
        pytest.param(
            str(ADAPTER),
            id="lora",
            marks=pytest.mark.skipif(_NO_ADAPTER, reason=f"no LoRA adapter at {ADAPTER}"),
        ),
    ],
)
def runners(
    request: pytest.FixtureRequest, scenario: ScenarioPrompt
) -> tuple[MlxRunner, MlxRunner]:
    cached = load_mlx_runner(MlxLLMConfig(model=MODEL, adapter=request.param), scenario)
    return cached.with_prefix_cache(False), cached


def test_cached_greedy_output_is_token_identical(
    runners: tuple[MlxRunner, MlxRunner], prompts: list[list[Message]]
) -> None:
    uncached, cached = runners
    reused = []
    for messages in prompts:
        want = uncached.generate(messages, 200, 0.0)
        got = cached.generate(messages, 200, 0.0)
        assert got.token_ids == want.token_ids and got.text == want.text
        assert want.reused_tokens == 0
        reused.append(got.reused_tokens)
    # Hinglish turns reuse the static system text; Tenglish changes its Language section,
    # so its first turn prefills a second (shorter) prefix that the retry then reuses.
    assert reused[0] == 0 and min(reused[1:4]) > 200
    assert reused[4] == 0 < reused[5] < reused[1]
