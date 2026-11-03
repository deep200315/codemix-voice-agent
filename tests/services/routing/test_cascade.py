from collections.abc import Callable
from typing import Any

import pytest

from codemix.domain.enums import Route
from codemix.domain.reply import AgentReply
from codemix.services.routing.cascade import run_cascade

MakeLLM = Callable[..., Any]


def test_schema_invalid_small_reply_cascades_to_large_exactly_once(
    make_status_llm: MakeLLM,
) -> None:
    small = make_status_llm(("Sorry, here is some prose", False))
    large = make_status_llm(("Ji, 14 din ka extension mil sakta hai.", True))
    result = run_cascade(Route.SMALL, small, large, [], [])
    assert len(small.calls) == 1 and len(large.calls) == 1
    assert result.cascaded and result.route is Route.LARGE and result.ok
    assert result.reply.text == "Ji, 14 din ka extension mil sakta hai."
    assert result.error == "no JSON" and result.llm_calls == 2


def test_failing_large_retry_is_not_repeated(make_status_llm: MakeLLM) -> None:
    small = make_status_llm(("bad", False))
    large = make_status_llm(("also bad", False))
    result = run_cascade(Route.SMALL, small, large, [], [])
    assert len(large.calls) == 1
    assert result.cascaded and not result.ok and result.reply.text == "also bad"


def test_valid_small_reply_never_calls_large(make_status_llm: MakeLLM, failing_llm: Any) -> None:
    result = run_cascade(Route.SMALL, make_status_llm(), failing_llm, [], [])
    assert not result.cascaded and result.route is Route.SMALL and result.llm_calls == 1


def test_large_route_and_disabled_retries_do_not_cascade(
    make_status_llm: MakeLLM, failing_llm: Any
) -> None:
    large = make_status_llm(("bad", False))
    assert not run_cascade(Route.LARGE, failing_llm, large, [], []).cascaded
    small = make_status_llm(("bad", False))
    result = run_cascade(Route.SMALL, small, failing_llm, [], [], retries=0)
    assert not result.cascaded and not result.ok


def test_plain_llm_is_trusted(failing_llm: Any) -> None:
    class Plain:
        def reply(self, history: Any, context: Any) -> AgentReply:
            return AgentReply(text="Ji.")

    result = run_cascade(Route.SMALL, Plain(), failing_llm, [], [])
    assert result.ok and not result.cascaded


def test_only_model_routes(make_status_llm: MakeLLM) -> None:
    with pytest.raises(ValueError, match="no model"):
        run_cascade(Route.HUMAN, make_status_llm(), make_status_llm(), [], [])


def test_finish_reason_is_the_spoken_replys(make_status_llm: MakeLLM) -> None:
    small = make_status_llm(("bad", False, "length"))
    large = make_status_llm(("Ji, 14 din ka extension mil sakta hai.", True, "stop"))
    assert run_cascade(Route.SMALL, small, large, [], []).finish_reason == "stop"
    alone = run_cascade(Route.SMALL, small, large, [], [], retries=0)
    assert alone.finish_reason == "length"
