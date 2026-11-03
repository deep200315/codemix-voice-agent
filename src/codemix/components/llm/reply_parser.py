"""Turns raw LLM output into an `AgentReply`. Never raises (plan.md §2.1, Task 5).

`parse_reply_with_status` also reports whether the output met the schema, so the turn
router's cascade (plan.md §6.2) can retry a schema failure on the large model.

Without a usable JSON object, the fields are recovered from YAML-like `text: ... emotion:
... action: ... citations: [...]` output, else the prose is the text. (On 314 real MUCS
recordings the off-the-shelf 3B wrote 54 replies that way, and TTS would have read out the
keys.)
"""

import re
from collections.abc import Collection
from enum import StrEnum
from typing import Any, TypeVar

from codemix.components.llm.json_extract import extract_json_candidates, loads_lenient, strip_markup
from codemix.domain.base import DomainModel
from codemix.domain.enums import Action, Emotion
from codemix.domain.reply import AgentReply

# Hinglish "sorry, could you say that again?": safe to speak whatever went wrong.
FALLBACK_TEXT = "Maaf kijiye, kya aap dobara bata sakte hain?"

_LITERALS = frozenset({"null", "none", "true", "false"})
_E = TypeVar("_E", bound=StrEnum)
_TEXT_FIELD = re.compile(r'"text"\s*:\s*"((?:[^"\\]|\\.)*)(?:"|\Z)', re.DOTALL)
# `text:` must open the output; the other keys must follow whitespace or a comma.
_KV_KEYS = ("text", "emotion", "action", "citations")
_KV_MARK = re.compile(r'(?:^|(?<=[\s,]))"?(text|emotion|action|citations)"?\s*:\s*', re.IGNORECASE)


class ParseResult(DomainModel):
    reply: AgentReply
    ok: bool
    error: str | None = None
    # Why the backend stopped generating ("stop", "length"); None when it cannot tell.
    finish_reason: str | None = None


def parse_reply(raw: str, *, allowed_actions: Collection[Action] | None = None) -> AgentReply:
    """Best-effort `AgentReply` from raw model output."""
    return parse_reply_with_status(raw, allowed_actions=allowed_actions).reply


def parse_reply_with_status(
    raw: str, *, allowed_actions: Collection[Action] | None = None
) -> ParseResult:
    """Like `parse_reply`, plus `ok=False` and a reason when the output broke the schema."""
    for cand in extract_json_candidates(raw):
        obj = loads_lenient(cand)
        if isinstance(obj, dict) and _usable_text(obj.get("text")):
            return _from_object(obj, allowed_actions)
    fields = _key_values(raw)
    if fields is not None:  # still a schema failure, but nothing but the text gets spoken
        res = _from_object(fields, allowed_actions)
        error = "; ".join(e for e in ("key: value lines instead of JSON", res.error) if e)
        return ParseResult(reply=res.reply, ok=False, error=error)
    return ParseResult(reply=AgentReply(text=_fallback_text(raw)), ok=False, error=_why(raw))


_JSON_KEY = re.compile(r'"(?:text|emotion|action|citations)"\s*:')


def leaks_schema(text: str) -> bool:
    """True when reply text still carries schema syntax (JSON keys or `text: ... emotion:`).

    A parsed reply's text is what TTS speaks, so this flags output a caller would hear as
    "text colon ... emotion colon firm".
    """
    return _key_values(text) is not None or bool(_JSON_KEY.search(text))


def _key_values(raw: str) -> dict[str, Any] | None:
    """Fields of `text: ... emotion: ... action: ...` output, or None if it is not that shape.

    Needs `text:` first plus at least one other key, so prose that merely contains a colon
    stays prose. Values may be quoted; the first occurrence of a key wins.
    """
    body = raw.strip().strip("`").strip()
    marks = list(_KV_MARK.finditer(body))
    if not marks or marks[0].start() != 0 or marks[0].group(1).lower() != "text":
        return None
    fields: dict[str, Any] = {}
    for mark, nxt in zip(marks, [*marks[1:], None], strict=True):
        key = mark.group(1).lower()
        value = body[mark.end() : nxt.start() if nxt else len(body)].strip().rstrip(",").strip()
        if key == "citations":
            fields.setdefault(key, _bracket_list(value) if value.startswith("[") else value)
        else:
            fields.setdefault(key, value.strip('"').strip("'").strip())
    if len(fields) < 2 or not _usable_text(fields.get("text")):
        return None
    return fields


def _bracket_list(value: str) -> Any:
    """`["a#1", "b#2"]` as JSON, or `[a#1, b#2]` split on commas."""
    parsed = loads_lenient(value)
    if isinstance(parsed, list):
        return parsed
    inner = value.strip().removeprefix("[").split("]", 1)[0]
    return [c.strip().strip("\"'") for c in inner.split(",") if c.strip()]


def _usable_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _from_object(obj: dict[str, Any], allowed: Collection[Action] | None) -> ParseResult:
    errors: list[str] = []
    emotion = _coerce(Emotion, obj.get("emotion"), Emotion.NEUTRAL, "emotion", errors)
    action = _coerce(Action, obj.get("action"), Action.CONTINUE, "action", errors)
    if allowed is not None and action not in allowed:
        errors.append(f"action {action.value!r} not allowed")
        action = Action.CONTINUE
    reply = AgentReply(
        text=obj["text"],
        emotion=emotion,
        action=action,
        citations=_citations(obj.get("citations"), errors),
    )
    return ParseResult(reply=reply, ok=not errors, error="; ".join(errors) or None)


def _coerce(enum: type[_E], value: Any, default: _E, field: str, errors: list[str]) -> _E:
    if value is None:
        return default
    if isinstance(value, str):
        key = re.sub(r"[\s-]+", "_", value.strip().lower())
        try:
            return enum(key)
        except ValueError:
            pass
    errors.append(f"invalid {field} {value!r}")
    return default


def _citations(value: Any, errors: list[str]) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        errors.append(f"citations must be a list, got {type(value).__name__}")
        return ()
    return tuple(c.strip() for c in value if isinstance(c, str) and c.strip())


def _fallback_text(raw: str) -> str:
    m = _TEXT_FIELD.search(raw)
    if m:
        salvaged = loads_lenient(f'"{m.group(1).rstrip(chr(92))}"')
        if _usable_text(salvaged):
            return str(salvaged).strip()
    prose = strip_markup(raw)
    if not any(ch.isalpha() for ch in prose) or prose.lower() in _LITERALS:
        return FALLBACK_TEXT
    return prose


def _why(raw: str) -> str:
    if not raw.strip():
        return "empty output"
    if any(isinstance(loads_lenient(c), dict) for c in extract_json_candidates(raw)):
        return "JSON object has no usable 'text' field"
    return "no JSON object found"
