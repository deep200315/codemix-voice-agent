"""External-writer mode: export template prompts in batches, ingest the written dialogues.

Lets any writer (a person, or LLM agents without an API client) fill templates while the
output still goes through `parse_dialogue` and the quality gates.
"""

import json
import random
from collections.abc import Iterable
from pathlib import Path

from codemix.config.scenario import ScenarioConfig
from codemix.config.synth import SynthSpec
from codemix.domain.synth import SynthRow, UnparsedRow
from codemix.synth.generator import DialogueParseError, parse_dialogue
from codemix.synth.prompt import build_prompt
from codemix.synth.templates import enumerate_templates


def export_batches(
    scenario: ScenarioConfig, spec: SynthSpec, out_dir: Path, *, n_batches: int, seed: int = 0
) -> list[Path]:
    """One JSONL job per template ({template_id, n_turns, prompt}), shuffled into batches."""
    rng = random.Random(seed)
    templates = rng.sample(
        enumerate_templates(scenario.name, spec), k=len(enumerate_templates(scenario.name, spec))
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for b in range(n_batches):
        path = out_dir / f"batch_{b:02d}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for t in templates[b::n_batches]:
                n_turns = rng.randint(spec.min_turns, spec.max_turns)
                job = {
                    "template_id": t.template_id,
                    "n_turns": n_turns,
                    "prompt": build_prompt(t, scenario, n_turns=n_turns),
                }
                f.write(json.dumps(job, ensure_ascii=False) + "\n")
        paths.append(path)
    return paths


def ingest_outputs(
    paths: Iterable[Path], scenario: ScenarioConfig, spec: SynthSpec
) -> list[SynthRow | UnparsedRow]:
    """Parse {template_id, dialogue} lines; anything unusable becomes an UnparsedRow."""
    by_id = {t.template_id: t for t in enumerate_templates(scenario.name, spec)}
    out: list[SynthRow | UnparsedRow] = []
    for path in paths:
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                tid, dialogue = str(item["template_id"]), item["dialogue"]
            except (json.JSONDecodeError, KeyError, TypeError) as e:
                out.append(_unparsed("?", scenario, line, f"{path.name}:{n}: {e}"))
                continue
            raw = (
                dialogue if isinstance(dialogue, str) else json.dumps(dialogue, ensure_ascii=False)
            )
            if tid not in by_id:
                out.append(_unparsed(tid, scenario, raw, f"unknown template_id {tid}"))
                continue
            try:
                out.extend(parse_dialogue(raw, by_id[tid], dialogue_id=f"{tid}-ext-{path.stem}"))
            except DialogueParseError as e:
                out.append(_unparsed(tid, scenario, raw, str(e)))
    return out


def _unparsed(tid: str, scenario: ScenarioConfig, raw: str, error: str) -> UnparsedRow:
    return UnparsedRow(template_id=tid, scenario=scenario.name, raw=raw, error=error)
