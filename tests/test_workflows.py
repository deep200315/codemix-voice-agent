"""The GitHub workflows (plan.md §8.3) only call `codemix` commands that exist."""

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import typer.main
import yaml

from codemix.cli import app
from codemix.config.loader import load_scenario
from codemix.synth.gate import gate
from codemix.synth.jsonl import read_jsonl

WORKFLOWS = ("ci.yml", "nightly.yml")
_COMMAND = re.compile(r"\bcodemix\s+([a-z][a-z0-9-]*)")
_INVOCATION = re.compile(r"\bcodemix\s+([a-z][a-z0-9-]*)([^|;&)]*)")
_OPTION = re.compile(r"(?<![\w-])(--[a-z][a-z0-9-]*)")


def _load(repo_root: Path, name: str) -> dict[Any, Any]:
    data: dict[Any, Any] = yaml.safe_load((repo_root / ".github" / "workflows" / name).read_text())
    return data


def _scripts(workflow: dict[Any, Any]) -> Iterator[str]:
    for job in workflow["jobs"].values():
        for step in job.get("steps", []):
            if "run" in step:
                yield step["run"]


def _lines(workflow: dict[Any, Any]) -> Iterator[str]:
    """Script lines with backslash continuations joined and comments dropped."""
    for script in _scripts(workflow):
        for line in script.replace("\\\n", " ").splitlines():
            if not line.lstrip().startswith("#"):
                yield line


def _commands(workflow: dict[Any, Any]) -> set[str]:
    return {cmd for ln in _lines(workflow) for cmd in _COMMAND.findall(ln)}


def _option_uses(workflow: dict[Any, Any]) -> set[tuple[str, str]]:
    """(command, --option) for every option written directly after a codemix command."""
    return {
        (cmd, opt)
        for ln in _lines(workflow)
        for cmd, rest in _INVOCATION.findall(ln)
        for opt in _OPTION.findall(rest)
    }


def test_triggers(repo_root: Path) -> None:
    ci = _load(repo_root, "ci.yml")
    nightly = _load(repo_root, "nightly.yml")
    # YAML 1.1 reads the bare key `on` as True.
    assert set(ci[True]) == {"pull_request", "push"} and ci[True]["push"]["branches"] == ["main"]
    assert set(nightly[True]) == {"workflow_dispatch", "schedule"}


@pytest.mark.parametrize("name", WORKFLOWS)
def test_codemix_commands_exist(repo_root: Path, name: str) -> None:
    known = set(typer.main.get_command(app).commands)  # type: ignore[attr-defined]
    used = _commands(_load(repo_root, name))
    assert used, f"{name} calls no codemix commands"
    assert used <= known, f"unknown commands in {name}: {used - known}"


@pytest.mark.parametrize("name", WORKFLOWS)
def test_codemix_options_exist(repo_root: Path, name: str) -> None:
    """Catches workflows written against an assumed CLI (e.g. `eval-agent --out`)."""
    commands = typer.main.get_command(app).commands  # type: ignore[attr-defined]
    unknown = sorted(
        (cmd, opt)
        for cmd, opt in _option_uses(_load(repo_root, name))
        if cmd in commands
        and opt != "--help"  # Click adds it to every command
        and opt not in {o for p in commands[cmd].params for o in (*p.opts, *p.secondary_opts)}
    )
    assert not unknown, f"{name} passes options its commands don't have: {unknown}"


def test_ci_runs_every_check_on_python_311(repo_root: Path) -> None:
    ci = _load(repo_root, "ci.yml")
    steps = ci["jobs"]["checks"]["steps"]
    setup = next(s for s in steps if s.get("uses", "").startswith("actions/setup-python"))
    assert setup["with"]["python-version"] == "3.11" and setup["with"]["cache"] == "pip"
    runs = [s["run"] for s in steps if "run" in s]
    for cmd in ("pip install -e '.[dev]'", "ruff check", "ruff format --check", "mypy"):
        assert any(cmd in r for r in runs), cmd
    assert {"lint-imports", "pytest"} <= set(runs)


def test_smoke_fixture_passes_the_quality_gate(repo_root: Path) -> None:
    rows = read_jsonl(repo_root / "tests" / "fixtures" / "synth_rows.jsonl", scenario="collections")
    result = gate(rows, load_scenario("collections", repo_root / "scenarios"))
    assert len(result.kept) == 6 and len(result.rejected) == 1
