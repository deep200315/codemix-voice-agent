from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from codemix.domain.registry import ModelStage, ModelVersion, RegistryIndex

NOW = datetime(2026, 10, 25, tzinfo=UTC)


def mv(name: str, version: int, stage: ModelStage = ModelStage.CANDIDATE) -> ModelVersion:
    return ModelVersion(
        name=name,
        version=version,
        stage=stage,
        artifact_path=Path(f"artifacts/{name}/v{version}/adapter"),
        created_at=NOW,
    )


def test_lookups() -> None:
    index = RegistryIndex(
        versions=(
            mv("llm", 1, ModelStage.ARCHIVED),
            mv("llm", 2, ModelStage.PRODUCTION),
            mv("llm", 3),
            mv("llm", 4),
            mv("asr", 1),
        )
    )
    assert index.names() == ("asr", "llm")
    assert [v.version for v in index.for_name("llm")] == [1, 2, 3, 4]
    assert index.get("llm", 3) == mv("llm", 3)
    assert index.get("llm", 9) is None
    prod = index.in_stage("llm", ModelStage.PRODUCTION)
    assert prod is not None and prod.version == 2
    latest = index.in_stage("llm", ModelStage.CANDIDATE)
    assert latest is not None and latest.version == 4
    assert index.in_stage("asr", ModelStage.SHADOW) is None
    assert index.next_version("llm") == 5 and index.next_version("new") == 1


def test_one_version_per_exclusive_stage() -> None:
    with pytest.raises(ValidationError, match="production"):
        RegistryIndex(
            versions=(mv("llm", 1, ModelStage.PRODUCTION), mv("llm", 2, ModelStage.PRODUCTION))
        )
    RegistryIndex(versions=(mv("llm", 1, ModelStage.ARCHIVED), mv("llm", 2, ModelStage.ARCHIVED)))


def test_versions_are_unique() -> None:
    with pytest.raises(ValidationError, match="duplicate"):
        RegistryIndex(versions=(mv("llm", 1), mv("llm", 1)))


@pytest.mark.parametrize("name", ["", "a/b", "../x", "-x", "has space"])
def test_names_are_path_and_ref_safe(name: str) -> None:
    with pytest.raises(ValidationError):
        mv(name, 1)


def test_data_manifest_must_be_a_sha256() -> None:
    with pytest.raises(ValidationError):
        ModelVersion(
            name="llm",
            version=1,
            artifact_path=Path("a"),
            data_manifest_sha256="not-a-hash",
            created_at=NOW,
        )


def test_round_trip() -> None:
    index = RegistryIndex(versions=(mv("llm", 1).model_copy(update={"metrics": {"x": 0.5}}),))
    assert RegistryIndex.model_validate_json(index.model_dump_json()) == index
