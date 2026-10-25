"""`codemix prep-sft` (Task 11): mlx-lm chat SFT data with the inference prompt and context."""

from pathlib import Path
from typing import Annotated

import typer

from codemix.cli.options import (
    EMBEDDER_OPT,
    INDEX_OPT,
    MODEL_OPT,
    SFT_DIR,
    SYNTH_TEST,
    SYNTH_TRAIN,
    embedder_kind,
    synth_rows,
)
from codemix.config.settings import get_settings


def prep_sft(
    train: Annotated[Path, typer.Option(help="Gated synth train split")] = SYNTH_TRAIN,
    test: Annotated[Path, typer.Option(help="Held-out template split")] = SYNTH_TEST,
    out: Annotated[Path, typer.Option(help="Writes {train,valid,test}.jsonl here")] = SFT_DIR,
    embedder: str = EMBEDDER_OPT,
    model: str = MODEL_OPT,
    scenario: str = typer.Option("collections", help="Scenario pack name"),
    scenarios_dir: Path = Path("scenarios"),
    index_dir: Path | None = INDEX_OPT,
    k: int = typer.Option(6, min=1, help="Chunks retrieved per turn (must match inference: 6)"),
    valid_frac: float = typer.Option(0.1, help="Share of train templates held out as valid"),
    seed: int = 0,
    tokenizer: str | None = typer.Option(
        None, help="HF tokenizer for exact token counts (else a byte-based estimate)"
    ),
) -> None:
    """Build mlx-lm chat SFT data with the exact inference prompt + retrieved context."""
    import hashlib

    from codemix.components.llm.scenario_prompt import load_scenario_prompt
    from codemix.components.rag.embedder import embedder_name, make_embedder
    from codemix.components.rag.faiss_retriever import FaissRetriever
    from codemix.components.rag.index_builder import (
        build_index,
        default_index_dir,
        is_fresh,
        load_index,
    )
    from codemix.config.stages import FaissRetrieverConfig
    from codemix.domain.sft import SftSource
    from codemix.synth.stats import file_sha256
    from codemix.training.sft_data import build_sft_examples
    from codemix.training.sft_export import write_mlx_chat_jsonl
    from codemix.training.token_count import (
        APPROX_COUNTER,
        TokenCounter,
        approx_tokens,
        load_tokenizer_counter,
    )

    kind = embedder_kind(embedder)
    emb = make_embedder(kind, model)
    index = index_dir or default_index_dir(scenario, kind, get_settings().data_dir)
    if not is_fresh(index, emb):
        typer.echo(f"building index -> {index}", err=True)
        build_index(scenario, emb, scenarios_dir=scenarios_dir, out_dir=index)
    cfg = FaissRetrieverConfig(embedder=model, embedder_kind=kind, index_dir=index, k=k)
    retriever = FaissRetriever(cfg, embedder=emb)
    prompt = load_scenario_prompt(scenario, scenarios_dir)
    kb = load_index(index).chunks
    prompt_key = prompt.system_prompt + "\0" + prompt.scenario.model_dump_json()
    source = SftSource(
        scenario=scenario,
        retriever=retriever.name,
        embedder=embedder_name(emb),
        index_dir=str(index),
        k=k,
        prompt_sha256=hashlib.sha256(prompt_key.encode()).hexdigest(),
        files={str(p): file_sha256(p) for p in (train, test)},
    )
    examples = {
        name: build_sft_examples(synth_rows(path), prompt, retriever, kb=kb, k=k)
        for name, path in (("train", train), ("test", test))
    }
    counter: TokenCounter = approx_tokens
    counter_name = APPROX_COUNTER
    if tokenizer:
        counter, counter_name = load_tokenizer_counter(tokenizer), f"chat_template:{tokenizer}"
    manifest = write_mlx_chat_jsonl(
        examples["train"],
        examples["test"],
        out,
        source=source,
        valid_frac=valid_frac,
        seed=seed,
        token_counter=counter,
        token_counter_name=counter_name,
    )
    for name, st in manifest.splits.items():
        gold = manifest.gold_context[name]
        typer.echo(
            f"{name:5} {st.rows:5} rows {st.templates:4} templates  max {st.max_tokens} tokens "
            f"(mean {st.mean_tokens:.0f})  gold chunk added {gold.rows_gold_added}/"
            f"{gold.rows_citing} citing rows ({gold.gold_added_rate:.1%})"
        )
    typer.echo(
        f"shared templates {manifest.shared_templates}; longest example {manifest.max_tokens} "
        f"tokens ({counter_name}) -> {out}"
    )
