from codemix.components.llm.schema import reply_schema
from codemix.domain.enums import Action
from codemix.domain.reply import AgentReply


def test_default_is_the_model_schema() -> None:
    assert reply_schema() == AgentReply.model_json_schema()


def test_narrows_actions_in_enum_order_without_mutating_base() -> None:
    schema = reply_schema({Action.END_CALL, Action.CONTINUE})
    assert schema["$defs"]["Action"]["enum"] == ["continue", "end_call"]
    assert len(reply_schema()["$defs"]["Action"]["enum"]) == len(Action)
