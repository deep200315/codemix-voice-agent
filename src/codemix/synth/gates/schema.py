"""Schema gate: the row parsed, and its structure is usable for supervised fine-tuning."""

from codemix.config.scenario import ScenarioConfig
from codemix.domain.enums import Speaker
from codemix.domain.synth import Rejection, SynthRow, UnparsedRow


class SchemaGate:
    def __init__(self, scenario: ScenarioConfig) -> None:
        self.allowed_actions = frozenset(scenario.allowed_actions)

    def __call__(self, row: SynthRow | UnparsedRow) -> Rejection | None:
        if isinstance(row, UnparsedRow):
            return Rejection(reason="schema", detail=f"unparsed: {row.error}")
        if not row.history:
            return Rejection(reason="schema", detail="empty history")
        if row.history[-1].speaker is not Speaker.USER:
            return Rejection(reason="schema", detail="history must end with a caller turn")
        if not row.reply.text:
            return Rejection(reason="schema", detail="empty reply")
        if row.reply.action not in self.allowed_actions:
            return Rejection(
                reason="schema", detail=f"action {row.reply.action.value!r} not allowed"
            )
        return None
