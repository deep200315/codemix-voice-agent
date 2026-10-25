"""Synthetic rows -> chat SFT examples for the dialogue LLM (Task 11).

Training must see exactly what inference sees. The prompt comes from
`ScenarioPrompt.messages`, the call `ChatLLM.messages` makes, and the context is
retrieved like `RagLLMResponder` does it: top-k on the caller's last turn. If the gold
reply cites a chunk the retriever missed, that chunk is appended to the context, so the
model only ever learns to cite chunks it can see. The target is the gold `AgentReply` as
compact JSON, with citations normalized the way `ChatLLM` normalizes model output.
"""

from collections.abc import Iterable, Mapping, Sequence

from codemix.components.llm.citations import normalize_citations
from codemix.components.llm.scenario_prompt import ScenarioPrompt
from codemix.domain.dialogue import Turn
from codemix.domain.enums import Speaker
from codemix.domain.llm import Message
from codemix.domain.reply import AgentReply
from codemix.domain.retrieval import Chunk
from codemix.domain.sft import GoldContextStats, SftExample
from codemix.domain.synth import SynthRow
from codemix.interfaces.retriever import Retriever


def last_caller_text(history: Sequence[Turn]) -> str:
    """The retrieval query: the latest caller turn ('' before the caller has spoken)."""
    return next((t.text for t in reversed(history) if t.speaker is Speaker.USER), "")


def assistant_json(reply: AgentReply) -> str:
    """Compact JSON in `AgentReply` field order, which `parse_reply` reads back losslessly."""
    return reply.model_dump_json()


def gold_context(
    row: SynthRow, retriever: Retriever, kb: Mapping[str, Chunk], *, k: int
) -> tuple[list[Chunk], tuple[str, ...], tuple[str, ...]]:
    """(context, appended gold ids, gold ids missing from the KB) for one row."""
    context = list(retriever.search(last_caller_text(row.history), k=k)[:k])
    seen = {c.id for c in context}
    added: list[str] = []
    unknown: list[str] = []
    for cid in dict.fromkeys(row.reply.citations):
        if cid in seen:
            continue
        if cid in kb:
            context.append(kb[cid])
            added.append(cid)
            seen.add(cid)
        else:
            unknown.append(cid)
    return context, tuple(added), tuple(unknown)


def build_sft_example(
    row: SynthRow,
    prompt: ScenarioPrompt,
    retriever: Retriever,
    *,
    kb: Mapping[str, Chunk],
    k: int = 4,
) -> SftExample:
    context, added, unknown = gold_context(row, retriever, kb, k=k)
    target = row.reply.model_copy(
        update={"citations": normalize_citations(row.reply.citations, context)}
    )
    messages = [
        *prompt.messages(row.history, context),
        Message(role="assistant", content=assistant_json(target)),
    ]
    return SftExample(
        template_id=row.template_id,
        dialogue_id=row.dialogue_id,
        lang=row.persona.lang,
        situation=row.situation,
        messages=tuple(messages),
        context_ids=tuple(c.id for c in context),
        gold_citations=row.reply.citations,
        added_gold=added,
        unknown_citations=unknown,
    )


def build_sft_examples(
    rows: Iterable[SynthRow],
    prompt: ScenarioPrompt,
    retriever: Retriever,
    *,
    kb: Iterable[Chunk] = (),
    k: int = 4,
) -> list[SftExample]:
    """One example per row. `kb` is the full chunk set (to add gold chunks by id)."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    by_id = {c.id: c for c in kb}
    return [build_sft_example(r, prompt, retriever, kb=by_id, k=k) for r in rows]


def gold_context_stats(examples: Sequence[SftExample]) -> GoldContextStats:
    return GoldContextStats(
        rows=len(examples),
        rows_citing=sum(bool(e.gold_citations) for e in examples),
        rows_gold_added=sum(bool(e.added_gold) for e in examples),
        chunks_added=sum(len(e.added_gold) for e in examples),
        unknown_citations=sum(len(e.unknown_citations) for e in examples),
    )
