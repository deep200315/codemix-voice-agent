"""Finding JSON objects inside free-form LLM output (fences, prose, reasoning blocks)."""

import ast
import json
import re
from typing import Any

_THINK = re.compile(r"<think>.*?(?:</think>|\Z)", re.DOTALL | re.IGNORECASE)
_FENCE = re.compile(r"```[ \t]*[A-Za-z0-9_-]*[ \t]*\n?(.*?)(?:```|\Z)", re.DOTALL)
_TRAILING_COMMA = re.compile(r",\s*([}\]])")
_MAX_LITERAL_EVAL = 20_000


def strip_reasoning(text: str) -> str:
    """Drop `<think>...</think>` blocks (an unclosed one runs to the end of the text)."""
    return _THINK.sub("", text)


def balanced_objects(text: str) -> list[str]:
    """Outermost balanced `{...}` substrings, in order of appearance.

    Quotes are only tracked inside braces, so stray quotes in prose don't hide JSON. One
    pass with a stack, so unbalanced input of any size stays linear.
    """
    stack: list[int] = []
    spans: list[tuple[int, int]] = []
    in_str = escaped = False
    for i, ch in enumerate(text):
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
        elif ch == '"' and stack:
            in_str = True
        elif ch == "{":
            stack.append(i)
        elif ch == "}" and stack:
            spans.append((stack.pop(), i + 1))
            if not stack:
                in_str = False
    out: list[str] = []
    last_end = -1
    for start, end in sorted(spans):
        if start >= last_end:
            out.append(text[start:end])
            last_end = end
    return out


def extract_json_candidates(raw: str) -> list[str]:
    """Strings worth trying as JSON, most likely first, without duplicates.

    Order: fenced code blocks (last first), the whole text, then balanced `{...}` blocks
    from last to first (a reply usually follows any example or schema the model echoed).
    """
    text = strip_reasoning(raw).strip()
    fences = [m.group(1).strip() for m in _FENCE.finditer(text)]
    ordered = [*reversed(fences), text, *reversed(balanced_objects(text))]
    seen: set[str] = set()
    out: list[str] = []
    for cand in ordered:
        if cand and cand not in seen:
            seen.add(cand)
            out.append(cand)
    return out


def loads_lenient(raw: str) -> Any | None:
    """`json.loads`, then without trailing commas, then as a Python literal; None if all fail."""
    for attempt in (raw, _TRAILING_COMMA.sub(r"\1", raw)):
        try:
            return json.loads(attempt)
        except (ValueError, RecursionError):
            continue
    if len(raw) > _MAX_LITERAL_EVAL:
        return None
    try:
        return ast.literal_eval(raw.strip())
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return None


def strip_markup(text: str) -> str:
    """Prose left after removing reasoning, code fences, JSON objects and Markdown emphasis."""
    text = _FENCE.sub(" ", strip_reasoning(text))
    for obj in balanced_objects(text):
        text = text.replace(obj, " ")
    text = re.sub(r"[{}`]|\*\*|__|^\s*#+\s*", " ", text, flags=re.MULTILINE)
    return " ".join(text.split())
