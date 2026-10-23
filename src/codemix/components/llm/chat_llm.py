"""Shared `LLM` implementation: prompt builder -> chat backend -> reply parser.

Backends (Qwen/transformers, MLX, OpenAI-compatible HTTP) differ only in their `ChatFn`.
"""

from collections.abc import Callable, Sequence

from codemix.components.llm.citations import normalize_citations
from codemix.components.llm.prompt_builder import build_messages
from codemix.components.llm.reply_parser import ParseResult, parse_reply_with_status
from codemix.components.llm.scenario_prompt import ScenarioPrompt, load_scenario_prompt
from codemix.config.settings import get_settings
from codemix.domain.dialogue import Turn
from codemix.domain.llm import Message
from codemix.domain.reply import AgentReply
from codemix.domain.retrieval import Chunk

# (messages, max_tokens, temperature) -> raw completion text
ChatFn = Callable[[Sequence[Message], int, float], str]


def default_prompt(scenario: str) -> ScenarioPrompt:
    """The named scenario pack from `AppSettings.scenarios_dir`."""
    return load_scenario_prompt(scenario, get_settings().scenarios_dir)


class ChatLLM:
    def __init__(
        self, chat_fn: ChatFn, prompt: ScenarioPrompt, *, max_tokens: int, temperature: float
    ) -> None:
        self._chat = chat_fn
        self.prompt = prompt
        self.max_tokens = max_tokens
        self.temperature = temperature

    def messages(self, history: Sequence[Turn], context: Sequence[Chunk]) -> list[Message]:
        p = self.prompt
        return build_messages(p.scenario, p.system_prompt, history, context)

    def reply_with_status(self, history: Sequence[Turn], context: Sequence[Chunk]) -> ParseResult:
        """The reply plus whether the raw output met the schema (for the cascade, §6.2)."""
        raw = self._chat(self.messages(history, context), self.max_tokens, self.temperature)
        result = parse_reply_with_status(raw, allowed_actions=self.prompt.scenario.allowed_actions)
        cites = normalize_citations(result.reply.citations, context)
        if cites == result.reply.citations:
            return result
        return result.model_copy(
            update={"reply": result.reply.model_copy(update={"citations": cites})}
        )

    def reply(self, history: Sequence[Turn], context: Sequence[Chunk]) -> AgentReply:
        return self.reply_with_status(history, context).reply
