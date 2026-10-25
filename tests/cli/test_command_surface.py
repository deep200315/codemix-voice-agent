"""The `codemix` command surface (names, order, params, defaults, help) matches a snapshot.

The snapshot was taken from the single-module CLI before it was split into `codemix.cli.*`,
so any drift in a command's name, option, default or help text fails here. After an
intended change to the surface, regenerate it and review the diff:

    PYTHONPATH=src python tests/cli/test_command_surface.py
"""

import json
import re
import subprocess
import sys
from enum import Enum
from pathlib import Path, PurePath
from typing import Any

import pytest
import typer.main

from codemix.cli import app

SNAPSHOT = Path(__file__).with_name("command_surface.json")


def _jsonable(value: object) -> Any:
    """JSON form that keeps Path vs str and enums distinct; anything else by repr."""
    if type(value).__name__ == "DefaultPlaceholder":  # typer.models: an unset app-level setting
        return {"placeholder": _jsonable(getattr(value, "value", None))}
    if isinstance(value, Enum):  # before str: StrEnum members are str too
        return {"enum": f"{type(value).__name__}.{value.name}", "value": _jsonable(value.value)}
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, PurePath):
        return {"path": value.as_posix()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    return {"repr": re.sub(r" at 0x[0-9a-f]+", "", repr(value))}


def _type(t: Any) -> dict[str, Any]:
    """A click ParamType by class and public attributes (range bounds, choices, path flags)."""
    attrs = {k: v for k, v in sorted(vars(t).items()) if not k.startswith("_") and not callable(v)}
    return {"class": type(t).__name__, "name": t.name, **_jsonable(attrs)}


# Typer vendors click as typer._click, so params and commands are typed loosely here.
def _param(p: Any) -> dict[str, Any]:
    info = {
        "name": p.name,
        "kind": p.param_type_name,
        "opts": list(p.opts),
        "secondary_opts": list(p.secondary_opts),
        "type": _type(p.type),
        "required": p.required,
        "default": _jsonable(p.default),
        "nargs": p.nargs,
        "multiple": p.multiple,
        "envvar": _jsonable(p.envvar),
        "metavar": p.metavar,
        "help": getattr(p, "help", None),
        "hidden": getattr(p, "hidden", False),
        "show_default": _jsonable(getattr(p, "show_default", None)),
        "is_flag": getattr(p, "is_flag", False),
        "flag_value": _jsonable(getattr(p, "flag_value", None)),
        "count": getattr(p, "count", False),
        "prompt": getattr(p, "prompt", None),
        "show_choices": getattr(p, "show_choices", None),
        "show_envvar": getattr(p, "show_envvar", None),
        "rich_help_panel": getattr(p, "rich_help_panel", None),
    }
    return {k: _jsonable(v) for k, v in info.items()}


def _command(name: str, cmd: Any) -> dict[str, Any]:
    info = {
        "name": name,
        "help": cmd.help,
        "short_help": cmd.short_help,
        "epilog": cmd.epilog,
        "hidden": cmd.hidden,
        "deprecated": _jsonable(cmd.deprecated),
        "no_args_is_help": cmd.no_args_is_help,
        "context_settings": _jsonable(cmd.context_settings),
        "options_metavar": cmd.options_metavar,
        "add_help_option": cmd.add_help_option,
        "rich_markup_mode": getattr(cmd, "rich_markup_mode", None),
        "rich_help_panel": getattr(cmd, "rich_help_panel", None),
    }
    return {**{k: _jsonable(v) for k, v in info.items()}, "params": [_param(p) for p in cmd.params]}


def surface() -> dict[str, Any]:
    group: Any = typer.main.get_command(app)
    root = _command("codemix", group)
    for attr in ("invoke_without_command", "subcommand_metavar", "suggest_commands"):
        root[attr] = _jsonable(getattr(group, attr, None))
    root["commands"] = [_command(n, c) for n, c in group.commands.items()]
    return root


@pytest.fixture(scope="module")
def expected() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    return data


@pytest.fixture(scope="module")
def actual() -> dict[str, Any]:
    return surface()


def test_command_names_and_order(expected: dict[str, Any], actual: dict[str, Any]) -> None:
    assert [c["name"] for c in actual["commands"]] == [c["name"] for c in expected["commands"]]


def test_root_group(expected: dict[str, Any], actual: dict[str, Any]) -> None:
    strip = {"commands"}
    assert {k: v for k, v in actual.items() if k not in strip} == {
        k: v for k, v in expected.items() if k not in strip
    }


def test_every_command_matches_snapshot(expected: dict[str, Any], actual: dict[str, Any]) -> None:
    by_name = {c["name"]: c for c in actual["commands"]}
    for want in expected["commands"]:
        assert by_name.get(want["name"]) == want, want["name"]


def test_snapshot_is_not_trivial(expected: dict[str, Any]) -> None:
    names = [c["name"] for c in expected["commands"]]
    assert len(names) == len(set(names)) == 32
    assert sum(len(c["params"]) for c in expected["commands"]) > 150


# `codemix --help` must not pull in ML / serving stacks: commands import them lazily.
_HEAVY = ("numpy", "torch", "transformers", "faiss", "sklearn", "mlx", "mlx_lm", "gradio")
_HEAVY += ("uvicorn", "fastapi", "soundfile", "faster_whisper", "FlagEmbedding", "opentelemetry")
_HELP_PROBE = f"""
import sys
from typer.testing import CliRunner
from codemix.cli import app
result = CliRunner().invoke(app, ["--help"])
assert result.exit_code == 0, result.output
print(",".join(sorted(m for m in {_HEAVY!r} if m in sys.modules)))
"""


def test_help_imports_no_heavy_libraries() -> None:
    out = subprocess.run(
        [sys.executable, "-c", _HELP_PROBE], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == ""


if __name__ == "__main__":
    SNAPSHOT.write_text(json.dumps(surface(), indent=2, ensure_ascii=False) + "\n", "utf-8")
    sys.stdout.write(f"wrote {SNAPSHOT}\n")
