"""The reply JSON schema shown to the model and used for constrained decoding (plan.md §2.1)."""

import copy
from collections.abc import Collection
from typing import Any

from codemix.domain.enums import Action
from codemix.domain.reply import AgentReply

_BASE: dict[str, Any] = AgentReply.model_json_schema()


def reply_schema(allowed_actions: Collection[Action] | None = None) -> dict[str, Any]:
    """`AgentReply.model_json_schema()`, with the action enum narrowed to `allowed_actions`.

    Order follows the `Action` enum so the prompt text is stable across runs.
    """
    schema = copy.deepcopy(_BASE)
    if allowed_actions is not None:
        schema["$defs"]["Action"]["enum"] = [a.value for a in Action if a in allowed_actions]
    return schema
