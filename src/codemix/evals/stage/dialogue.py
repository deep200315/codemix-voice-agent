"""Dialogue-LLM stage eval on held-out synthetic templates (Task 11, plan.md §4).

Each row is answered the way the live agent answers it: top-k retrieval on the caller's
last turn, then `llm.reply_with_status(history, context)`. The raw LLM output is scored,
before `DialogueManager` post-processing, so a tone rule the model ignores still shows.
Rows stream to a `DialogueProgressLog`, so a long MLX run can resume where it stopped.
"""

import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime

from codemix.components.llm.scenario_prompt import ScenarioPrompt
from codemix.domain.dialogue_eval import DialogueReport, DialogueRowResult, DialogueRunMeta
from codemix.domain.synth import SynthRow
from codemix.evals.metrics.dialogue_slices import aggregate, by_slice
from codemix.evals.stage.dialogue_progress import DialogueProgressLog
from codemix.evals.stage.dialogue_report import pick_examples
from codemix.evals.stage.dialogue_row import Clock, StatusLLM, as_status_llm, row_id, score_row
from codemix.interfaces.llm import LLM
from codemix.interfaces.retriever import Retriever
from codemix.services.dialogue.retrieval_query import DEFAULT_K
from codemix.synth.gates.policy import PolicyGate


def evaluate_dialogue(
    llm: LLM | StatusLLM,
    rows: Sequence[SynthRow],
    prompt: ScenarioPrompt,
    retriever: Retriever,
    *,
    k: int = DEFAULT_K,
    limit: int | None = None,
    progress: DialogueProgressLog | None = None,
    resume: bool = False,
    config_name: str = "",
    model: str = "",
    adapter: str | None = None,
    rows_path: str = "",
    on_progress: Callable[[int, int], None] | None = None,
    clock: Clock = time.perf_counter,
) -> DialogueReport:
    todo = list(rows)[:limit]
    ids = [row_id(r) for r in todo]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate row ids (<dialogue_id>#<history length>) in the eval rows")
    name = str(getattr(retriever, "name", type(retriever).__name__))
    meta = DialogueRunMeta(
        config_name=config_name,
        model=model,
        adapter=adapter,
        rows_path=rows_path,
        retriever=name,
        k=k,
        total=len(todo),
        started_at=datetime.now(UTC),
    )
    done: dict[str, DialogueRowResult] = {}
    if progress is not None and resume:
        done = {r.id: r for r in progress.resume(meta)}
    elif progress is not None:
        progress.start(meta)
    status_llm, gate, cold = as_status_llm(llm), PolicyGate(prompt.scenario), True
    for rid, row in zip(ids, todo, strict=True):
        if rid in done:
            continue
        done[rid] = score_row(status_llm, row, retriever, gate, k=k, cold=cold, clock=clock)
        cold = False
        if progress is not None:
            progress.append(done[rid])
        if on_progress:
            on_progress(len(done), len(todo))
    results = [done[i] for i in ids]
    return DialogueReport(
        config_name=config_name,
        model=model,
        adapter=adapter,
        rows_path=rows_path,
        retriever=name,
        k=k,
        created_at=datetime.now(UTC),
        cold_llm_ms=tuple(r.llm_ms for r in results if r.cold),
        overall=aggregate(results),
        by_lang=by_slice(results, lambda r: r.lang.value),
        by_situation=by_slice(results, lambda r: r.situation),
        examples=pick_examples(results),
        rows=tuple(results),
    )
