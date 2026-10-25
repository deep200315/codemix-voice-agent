"""Small and large model answer the same held-out turns, for router labels (Task 13, §6.2).

Each row is answered the way the live agent answers it: one top-k retrieval on the
`retrieval_query`, then `reply_with_status(history, context)`. Both models get that same
context and the same scenario prompt, so the judges compare models, not inputs. Every
(row, model) reply streams to a `PairProgressLog`, context included, so a resumed run shows
the second model exactly what the first one saw. `sequential=True` answers every row with
the small model, drops it, then loads the large one: only one model is in memory at a time.
"""

import gc
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime

from codemix.components.llm.scenario_prompt import ScenarioPrompt
from codemix.domain.router_pairs import SIDES, PairRunMeta, RouterPair, Side, SideReply
from codemix.domain.synth import SynthRow
from codemix.interfaces.llm import LLM
from codemix.interfaces.retriever import Retriever
from codemix.services.dialogue.retrieval_query import DEFAULT_K, retrieval_query
from codemix.training.router_pair_row import Clock, answer_row, pair_id, to_pair
from codemix.training.router_progress import PairProgressLog

Loader = Callable[[], LLM]
ModelSource = LLM | Loader  # a loaded model, or a loader called only when it is needed
Job = tuple[Side, str]


def build_pairs(
    rows: Sequence[SynthRow],
    small: ModelSource,
    large: ModelSource,
    retriever: Retriever,
    prompt: ScenarioPrompt,
    *,
    k: int = DEFAULT_K,
    progress: PairProgressLog | None = None,
    resume: bool = False,
    sequential: bool = True,
    small_name: str = "",
    large_name: str = "",
    rows_path: str = "",
    unload: Callable[[], object] = gc.collect,
    on_progress: Callable[[int, int], None] | None = None,
    clock: Clock = time.perf_counter,
) -> list[RouterPair]:
    """Both models' replies to every row on one shared context, in row order.

    A loader runs only if its model still has rows to answer; once a group of replies is
    done its models are dropped and `unload()` runs (pass one that also frees GPU caches).
    """
    todo = {pair_id(r): r for r in rows}
    if len(todo) != len(rows):
        raise ValueError("duplicate row ids (<dialogue_id>#<history length>) in the rows")
    meta = PairRunMeta(
        small=small_name,
        large=large_name,
        rows_path=rows_path,
        retriever=str(getattr(retriever, "name", type(retriever).__name__)),
        k=k,
        total=len(todo),
        started_at=datetime.now(UTC),
    )
    done = _start(progress, meta, resume=resume)
    contexts = {rid: r.context for (_, rid), r in done.items()}
    for rid, row in todo.items():
        if rid not in contexts:
            contexts[rid] = tuple(retriever.search(retrieval_query(row.history), k=k)[:k])
    groups = [[(s, rid) for rid in todo] for s in SIDES]
    if not sequential:
        groups = [[(s, rid) for rid in todo for s in SIDES]]
    total, n_done = 2 * len(todo), sum(rid in todo for _, rid in done)
    sources: dict[Side, ModelSource] = {"small": small, "large": large}
    for group in groups:
        pending = [job for job in group if job not in done]
        if not pending:
            continue
        models = {s: _load(sources[s], prompt, s) for s in dict.fromkeys(s for s, _ in pending)}
        for side, rid in pending:
            reply = answer_row(models[side], side, todo[rid], contexts[rid], clock=clock)
            done[(side, rid)] = reply
            if progress is not None:
                progress.append(reply)
            n_done += 1
            if on_progress:
                on_progress(n_done, total)
        del models
        unload()
    scenario = prompt.scenario.name
    return [
        to_pair(row, done[("small", rid)], done[("large", rid)], scenario=scenario)
        for rid, row in todo.items()
    ]


def _start(
    progress: PairProgressLog | None, meta: PairRunMeta, *, resume: bool
) -> dict[Job, SideReply]:
    if progress is None:
        return {}
    if not resume:
        progress.start(meta)
        return {}
    return {(r.side, r.id): r for r in progress.resume(meta)}


def _load(source: ModelSource, prompt: ScenarioPrompt, side: Side) -> LLM:
    llm = source if isinstance(source, LLM) else source()
    own = getattr(llm, "prompt", None)
    if isinstance(own, ScenarioPrompt) and own != prompt:
        raise ValueError(f"the {side} model uses a different scenario prompt than the pair run")
    return llm
