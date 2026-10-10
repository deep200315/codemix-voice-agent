import pytest
from pydantic import ValidationError

from codemix.domain.llm import Message


def test_message_as_dict() -> None:
    assert Message(role="user", content=" hi ").as_dict() == {"role": "user", "content": "hi"}


def test_rejects_unknown_role() -> None:
    with pytest.raises(ValidationError):
        Message(role="tool", content="x")
