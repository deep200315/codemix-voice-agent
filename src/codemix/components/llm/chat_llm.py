"""Shared `LLM` implementation: prompt builder -> chat backend -> reply parser.

Backends (Qwen/transformers, MLX, OpenAI-compatible HTTP) differ only in their chat function:
a `ChatFn` returns the text, a `CompletionFn` may return a `Completion` that also says why
generation stopped, which `reply_with_status` passes on as `ParseResult.finish_reason`.
"""

from collections.abc import Callable, Sequence

from codemix.components.llm.citations import normalize_citations
from codemix.components.llm.reply_parser import ParseResult, parse_reply_with_status
from codemix.components.llm.scenario_prompt import ScenarioPrompt, load_scenario_prompt
from codemix.config.settings import get_settings
from codemix.domain.dialogue import Turn
from codemix.domain.llm import Completion, Message
from codemix.domain.reply import AgentReply
from codemix.domain.retrieval import Chunk

# (messages, max_tokens, temperature) -> raw completion text
ChatFn = Callable[[Sequence[Message], int, float], str]
# The same, optionally with the finish reason (every ChatFn is a CompletionFn)
CompletionFn = Callable[[Sequence[Message], int, float], str | Completion]


def default_prompt(scenario: str) -> ScenarioPrompt:
    """The named scenario pack from `AppSettings.scenarios_dir`."""
    return load_scenario_prompt(scenario, get_settings().scenarios_dir)


class ChatLLM:
    def __init__(
        self,
        chat_fn: CompletionFn,
        prompt: ScenarioPrompt,
        *,
        max_tokens: int,
        temperature: float,
    ) -> None:
        self._chat = chat_fn
        self.prompt = prompt
        self.max_tokens = max_tokens
        self.temperature = temperature

    def messages(self, history: Sequence[Turn], context: Sequence[Chunk]) -> list[Message]:
        return self.prompt.messages(history, context)

    def reply_with_status(self, history: Sequence[Turn], context: Sequence[Chunk]) -> ParseResult:
        """The reply, its schema status (for the cascade, §6.2) and the finish reason."""
        out = self._chat(self.messages(history, context), self.max_tokens, self.temperature)
        done = out if isinstance(out, Completion) else Completion(text=out)
        allowed = self.prompt.scenario.allowed_actions
        result = parse_reply_with_status(done.text, allowed_actions=allowed)
        update: dict[str, object] = {"finish_reason": done.finish_reason}
        cites = normalize_citations(result.reply.citations, context)
        if cites != result.reply.citations:
            update["reply"] = result.reply.model_copy(update={"citations": cites})
        return result.model_copy(update=update)

    def reply(self, history: Sequence[Turn], context: Sequence[Chunk]) -> AgentReply:
        return self.reply_with_status(history, context).reply
