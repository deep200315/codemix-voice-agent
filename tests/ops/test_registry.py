import hashlib
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest

from codemix.config.model_refs import INDEX_FILE, read_index, resolve_model_ref
from codemix.domain.registry import ModelStage
from codemix.ops.registry import (
    RegistryError,
    list_versions,
    promote,
    register,
    rollback,
    set_stage,
)

Artifact = Callable[[str], Path]


def test_register_copies_the_artifact_and_records_lineage(
    registry_dir: Path, make_artifact: Artifact, tmp_path: Path
) -> None:
    src = make_artifact("weights-1")
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"rows": 3}', encoding="utf-8")

    mv = register(
        src,
        name="llm-collections",
        metrics={"agent.golden.success_rate": 0.8},
        data_manifest=manifest,
        notes="qlora r=16",
        registry_dir=registry_dir,
    )
    assert (mv.version, mv.stage) == (1, ModelStage.CANDIDATE)
    assert mv.data_manifest_sha256 == hashlib.sha256(b'{"rows": 3}').hexdigest()
    assert mv.metrics == {"agent.golden.success_rate": 0.8} and mv.notes == "qlora r=16"
    assert not mv.artifact_path.is_absolute()

    shutil.rmtree(src)  # the registry holds its own copy
    resolved = Path(
        resolve_model_ref("models:/llm-collections/candidate", registry_dir=registry_dir)
    )
    assert (resolved / "adapter_model.safetensors").read_text(encoding="utf-8") == "weights-1"
    assert read_index(registry_dir).versions == (mv,)


def test_versions_increment_and_files_register_too(
    registry_dir: Path, make_artifact: Artifact
) -> None:
    register(make_artifact("a"), name="llm", metrics={}, registry_dir=registry_dir)
    router = make_artifact("b").parent / "router.json"
    router.write_text("{}", encoding="utf-8")
    mv = register(router, name="router", metrics={}, registry_dir=registry_dir)
    again = register(make_artifact("c"), name="llm", metrics={}, registry_dir=registry_dir)
    assert (mv.version, again.version) == (1, 2)
    assert Path(resolve_model_ref("models:/router/1", registry_dir=registry_dir)).is_file()
    assert [v.version for v in list_versions("llm", registry_dir=registry_dir)] == [1, 2]
    assert len(list_versions(registry_dir=registry_dir)) == 3


def test_link_mode_symlinks_large_artifacts(registry_dir: Path, make_artifact: Artifact) -> None:
    src = make_artifact("big")
    mv = register(src, name="asr-hi-en", metrics={}, link=True, registry_dir=registry_dir)
    placed = registry_dir / mv.artifact_path
    assert placed.is_symlink() and placed.resolve() == src.resolve()


def test_index_writes_are_atomic(registry_dir: Path, make_artifact: Artifact) -> None:
    register(make_artifact("a"), name="llm", metrics={}, registry_dir=registry_dir)
    leftovers = [p.name for p in registry_dir.iterdir() if p.name.endswith(".tmp")]
    assert leftovers == [] and (registry_dir / INDEX_FILE).is_file()


def test_bad_inputs_leave_the_registry_untouched(registry_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(RegistryError, match="not found"):
        register(tmp_path / "nope", name="llm", metrics={}, registry_dir=registry_dir)
    src = tmp_path / "adapter"
    src.mkdir()
    with pytest.raises(RegistryError, match="name"):
        register(src, name="../escape", metrics={}, registry_dir=registry_dir)
    assert list_versions(registry_dir=registry_dir) == ()


def test_production_is_exclusive_and_history_is_kept(
    registry_dir: Path, make_artifact: Artifact
) -> None:
    for content in ("a", "b"):
        register(make_artifact(content), name="llm", metrics={}, registry_dir=registry_dir)
    set_stage("llm", 1, ModelStage.PRODUCTION, registry_dir=registry_dir)
    set_stage("llm", 2, ModelStage.PRODUCTION, registry_dir=registry_dir)
    stages = {v.version: v.stage for v in list_versions("llm", registry_dir=registry_dir)}
    assert stages == {1: ModelStage.ARCHIVED, 2: ModelStage.PRODUCTION}
    moves = [(t.version, t.from_stage, t.to_stage) for t in read_index(registry_dir).history]
    assert moves[-2:] == [
        (1, ModelStage.PRODUCTION, ModelStage.ARCHIVED),
        (2, ModelStage.CANDIDATE, ModelStage.PRODUCTION),
    ]
    with pytest.raises(RegistryError, match="no version 7"):
        set_stage("llm", 7, ModelStage.SHADOW, registry_dir=registry_dir)


def test_promote_walks_candidate_shadow_production(
    registry_dir: Path, make_artifact: Artifact
) -> None:
    register(make_artifact("a"), name="llm", metrics={}, registry_dir=registry_dir)
    assert promote("llm", 1, registry_dir=registry_dir).stage is ModelStage.SHADOW
    assert promote("llm", 1, registry_dir=registry_dir).stage is ModelStage.PRODUCTION
    with pytest.raises(RegistryError, match="already in production"):
        promote("llm", 1, registry_dir=registry_dir)

    register(make_artifact("b"), name="llm", metrics={}, registry_dir=registry_dir)
    to_prod = promote("llm", 2, to=ModelStage.PRODUCTION, registry_dir=registry_dir)
    assert to_prod.stage is ModelStage.PRODUCTION
    with pytest.raises(RegistryError, match="archived"):
        promote("llm", 1, registry_dir=registry_dir)


def test_rollback_restores_the_previous_production(
    registry_dir: Path, make_artifact: Artifact
) -> None:
    for content in ("a", "b"):
        register(make_artifact(content), name="llm", metrics={}, registry_dir=registry_dir)
    set_stage("llm", 1, ModelStage.PRODUCTION, registry_dir=registry_dir)
    with pytest.raises(RegistryError, match="no earlier production"):
        rollback("llm", registry_dir=registry_dir)

    set_stage("llm", 2, ModelStage.PRODUCTION, registry_dir=registry_dir)
    restored = rollback("llm", registry_dir=registry_dir)
    assert (restored.version, restored.stage) == (1, ModelStage.PRODUCTION)
    prod = resolve_model_ref("models:/llm/production", registry_dir=registry_dir)
    assert (Path(prod) / "adapter_model.safetensors").read_text(encoding="utf-8") == "a"
    stages = {v.version: v.stage for v in list_versions("llm", registry_dir=registry_dir)}
    assert stages[2] is ModelStage.ARCHIVED


def test_defaults_to_the_settings_registry_dir(make_artifact: Artifact) -> None:
    from codemix.config.settings import get_settings

    mv = register(make_artifact("a"), name="llm", metrics={})
    assert (get_settings().registry_dir / mv.artifact_path).is_dir()
