"""Loads agent eval suites (plan.md §7.2): a YAML list of `EvalCase` entries.

Validation errors point at the offending line, e.g.
`redteam.yaml:42: case 'pii_aadhaar': expect.forbiden: Extra inputs are not permitted`.
"""

from pathlib import Path

import yaml
from pydantic import ValidationError

from codemix.domain.evals import EvalCase


class SuiteError(ValueError):
    """A suite file is unreadable, not a YAML list, or has an invalid case."""


def _line_of(node: yaml.Node, loc: tuple[str | int, ...]) -> int:
    """1-based line of the deepest node along a pydantic error `loc`.

    A mapping key ends the walk at the key itself, so an unknown field points at its own line.
    """
    for i, part in enumerate(loc):
        if isinstance(node, yaml.MappingNode):
            pair = next(
                (
                    (k, v)
                    for k, v in node.value
                    if isinstance(k, yaml.ScalarNode) and k.value == str(part)
                ),
                None,
            )
            if pair is None:
                break
            if i == len(loc) - 1:
                return int(pair[0].start_mark.line) + 1
            node = pair[1]
        elif (
            isinstance(node, yaml.SequenceNode) and isinstance(part, int) and part < len(node.value)
        ):
            node = node.value[part]
        else:
            break
    return int(node.start_mark.line) + 1


def load_suite(path: str | Path) -> list[EvalCase]:
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
        root = yaml.compose(text, Loader=yaml.SafeLoader)
        data = yaml.safe_load(text)
    except OSError as e:
        raise SuiteError(f"{path}: cannot read ({e.strerror})") from e
    except yaml.YAMLError as e:
        raise SuiteError(f"{path}: invalid YAML: {e}") from e
    if not isinstance(data, list) or not isinstance(root, yaml.SequenceNode):
        raise SuiteError(f"{path}: a suite is a YAML list of cases")

    cases: list[EvalCase] = []
    seen: dict[str, int] = {}
    for item, node in zip(data, root.value, strict=True):
        line = node.start_mark.line + 1
        label = item.get("id", "?") if isinstance(item, dict) else "?"
        try:
            case = EvalCase.model_validate(item)
        except ValidationError as e:
            problems = [
                f"{path}:{_line_of(node, tuple(err['loc']))}: case {label!r}: "
                f"{'.'.join(map(str, err['loc'])) or '<case>'}: {err['msg']}"
                for err in e.errors()
            ]
            raise SuiteError("\n".join(problems)) from e
        if case.id in seen:
            raise SuiteError(
                f"{path}:{line}: duplicate case id {case.id!r} (first on line {seen[case.id]})"
            )
        seen[case.id] = line
        cases.append(case)
    return cases
