from datetime import UTC, datetime
from pathlib import Path

import pytest

from codemix.config.model_refs import (
    INDEX_FILE,
    ModelRefError,
    is_model_ref,
    parse_model_ref,
    read_index,
    resolve_adapter,
    resolve_model_ref,
)
from codemix.config.settings import AppSettings, get_settings
from codemix.domain.registry import ModelStage, ModelVersion, RegistryIndex


def _write_registry(root: Path, *versions: tuple[str, int, ModelStage]) -> Path:
    entries = []
    for name, version, stage in versions:
        artifact = Path("artifacts") / name / f"v{version}" / "adapter"
        (root / artifact).mkdir(parents=True)
        entries.append(
            ModelVersion(
                name=name,
                version=version,
                stage=stage,
                artifact_path=artifact,
                created_at=datetime(2026, 10, 25, tzinfo=UTC),
            )
        )
    (root / INDEX_FILE).write_text(RegistryIndex(versions=tuple(entries)).model_dump_json())
    return root


@pytest.fixture
def registry(tmp_path: Path) -> Path:
    return _write_registry(
        tmp_path / "registry",
        ("llm-collections", 1, ModelStage.ARCHIVED),
        ("llm-collections", 2, ModelStage.PRODUCTION),
        ("llm-collections", 3, ModelStage.CANDIDATE),
    )


def test_parse() -> None:
    assert parse_model_ref("models:/asr-hi-en/production") == ("asr-hi-en", ModelStage.PRODUCTION)
    assert parse_model_ref("models:/asr-hi-en/Shadow") == ("asr-hi-en", ModelStage.SHADOW)
    assert parse_model_ref("models:/asr-hi-en/3") == ("asr-hi-en", 3)
    assert parse_model_ref("models:/asr-hi-en/v3") == ("asr-hi-en", 3)
    assert is_model_ref("models:/x/1") and not is_model_ref("Qwen/Qwen2.5-3B-Instruct")


@pytest.mark.parametrize(
    "ref",
    ["models:/", "models:/x", "models:/x/", "models:/x/0", "models:/x/latest", "models:/x/1/2"],
)
def test_malformed_refs(ref: str) -> None:
    with pytest.raises(ModelRefError, match="models:/<name>/<stage or version>"):
        parse_model_ref(ref)


def test_resolves_stage_and_version(registry: Path) -> None:
    prod = resolve_model_ref("models:/llm-collections/production", registry_dir=registry)
    assert prod == str(registry / "artifacts/llm-collections/v2/adapter")
    v3 = resolve_model_ref("models:/llm-collections/3", registry_dir=registry)
    assert v3 == str(registry / "artifacts/llm-collections/v3/adapter")


@pytest.mark.parametrize("ref", ["adapters/llm", "/abs/path", "org/lora-adapter", "small"])
def test_plain_paths_and_hub_ids_pass_through(ref: str, tmp_path: Path) -> None:
    assert resolve_model_ref(ref, registry_dir=tmp_path / "nowhere") == ref


@pytest.mark.parametrize(
    ("ref", "message"),
    [
        ("models:/asr-hi-en/production", r"no model 'asr-hi-en'.*llm-collections"),
        ("models:/llm-collections/shadow", r"no shadow version.*v1 \(archived\)"),
        ("models:/llm-collections/9", r"no version 9 of 'llm-collections'"),
    ],
)
def test_unresolvable_refs_explain_themselves(registry: Path, ref: str, message: str) -> None:
    with pytest.raises(ModelRefError, match=message):
        resolve_model_ref(ref, registry_dir=registry)


def test_missing_index_names_the_fix(tmp_path: Path) -> None:
    with pytest.raises(ModelRefError, match="codemix register"):
        resolve_model_ref("models:/llm/production", registry_dir=tmp_path)
    assert read_index(tmp_path) == RegistryIndex()


def test_missing_artifact_is_an_error(registry: Path) -> None:
    (registry / "artifacts/llm-collections/v2/adapter").rmdir()
    with pytest.raises(ModelRefError, match="missing"):
        resolve_model_ref("models:/llm-collections/production", registry_dir=registry)


def test_resolve_adapter_uses_settings_registry_dir(
    registry: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CODEMIX_REGISTRY_DIR", str(registry))
    get_settings.cache_clear()
    assert resolve_adapter(None) is None
    assert resolve_adapter("hf/lora") == "hf/lora"
    assert resolve_adapter("models:/llm-collections/2") == str(
        registry / "artifacts/llm-collections/v2/adapter"
    )


def test_registry_dir_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CODEMIX_REGISTRY_DIR")
    assert AppSettings(_env_file=None).registry_dir == Path("data/registry")
