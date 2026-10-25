"""File-based model registry: register, stage changes, promote, rollback (plan.md §8.2).

`<registry_dir>/index.json` is the source of truth. Artifacts are copied (or symlinked) to
`<registry_dir>/artifacts/<name>/v<N>/<artifact name>`, so a version never changes under a
config that points at it. MLflow, when installed, gets a mirror of each registration.
Resolving `models:/` refs is read-only and lives in `codemix.config.model_refs`.
"""

import re
import shutil
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path

from codemix.config.model_refs import read_index
from codemix.config.settings import get_settings
from codemix.domain.registry import MODEL_NAME_PATTERN, ModelStage, ModelVersion, RegistryIndex
from codemix.ops.mlflow_mirror import mirror_registration
from codemix.ops.registry_store import update_index
from codemix.synth.stats import file_sha256

ARTIFACTS_DIR = "artifacts"
_NEXT_STAGE = {ModelStage.CANDIDATE: ModelStage.SHADOW, ModelStage.SHADOW: ModelStage.PRODUCTION}
_ORDER = (ModelStage.CANDIDATE, ModelStage.SHADOW, ModelStage.PRODUCTION)


class RegistryError(RuntimeError):
    """A registry write was refused: bad input, unknown version or illegal stage move."""


def _root(registry_dir: str | Path | None) -> Path:
    return Path(registry_dir) if registry_dir is not None else get_settings().registry_dir


def _now() -> datetime:
    return datetime.now(UTC)


def register(
    artifact_path: str | Path,
    *,
    name: str,
    metrics: Mapping[str, float],
    data_manifest: str | Path | None = None,
    notes: str = "",
    link: bool = False,
    registry_dir: str | Path | None = None,
    mirror: bool = True,
) -> ModelVersion:
    """Add the artifact as the next `candidate` version of `name`."""
    src = Path(artifact_path)
    if not src.exists():
        raise RegistryError(f"artifact not found: {src}")
    if not re.match(MODEL_NAME_PATTERN, name):
        raise RegistryError(f"invalid model name {name!r}: use letters, digits, '.', '_', '-'")
    if data_manifest is not None and not Path(data_manifest).is_file():
        raise RegistryError(f"data manifest not found: {data_manifest}")
    sha = file_sha256(Path(data_manifest)) if data_manifest is not None else None
    root = _root(registry_dir)

    def add(index: RegistryIndex) -> tuple[RegistryIndex, ModelVersion]:
        version = index.next_version(name)
        mv = ModelVersion(
            name=name,
            version=version,
            artifact_path=Path(ARTIFACTS_DIR, name, f"v{version}", src.name),
            data_manifest_sha256=sha,
            metrics=dict(metrics),
            created_at=_now(),
            notes=notes,
        )
        _place(src, root / mv.artifact_path, link=link)
        return index.with_version(mv), mv

    mv = update_index(root, add)
    if mirror:
        mirror_registration(mv, root / mv.artifact_path)
    return mv


def _place(src: Path, dest: Path, *, link: bool) -> None:
    if dest.parent.exists():  # left over from a write that never reached the index
        shutil.rmtree(dest.parent)
    dest.parent.mkdir(parents=True)
    if link:
        dest.symlink_to(src.resolve(), target_is_directory=src.is_dir())
    elif src.is_dir():
        shutil.copytree(src, dest, symlinks=True)
    else:
        shutil.copy2(src, dest)


def list_versions(
    name: str | None = None, *, registry_dir: str | Path | None = None
) -> tuple[ModelVersion, ...]:
    index = read_index(_root(registry_dir))
    names = (name,) if name is not None else index.names()
    return tuple(v for n in names for v in index.for_name(n))


def _get(index: RegistryIndex, name: str, version: int) -> ModelVersion:
    mv = index.get(name, version)
    if mv is None:
        raise RegistryError(f"no version {version} of {name!r} in the registry")
    return mv


def _apply(
    name: str,
    version: int,
    registry_dir: str | Path | None,
    stage_for: Callable[[ModelVersion], ModelStage],
) -> ModelVersion:
    def change(index: RegistryIndex) -> tuple[RegistryIndex, ModelVersion]:
        mv = _get(index, name, version)
        new = index.with_stage(name, version, stage_for(mv), _now())
        return new, _get(new, name, version)

    return update_index(_root(registry_dir), change)


def set_stage(
    name: str, version: int, stage: ModelStage, *, registry_dir: str | Path | None = None
) -> ModelVersion:
    """Put a version in any stage (shadow / production displace their holder to archived)."""
    return _apply(name, version, registry_dir, lambda _: stage)


def promote(
    name: str,
    version: int,
    *,
    to: ModelStage | None = None,
    registry_dir: str | Path | None = None,
) -> ModelVersion:
    """Advance a version along candidate -> shadow -> production (one step unless `to`)."""

    def target(mv: ModelVersion) -> ModelStage:
        if mv.stage is ModelStage.PRODUCTION:
            raise RegistryError(f"{name} v{version} is already in production")
        if mv.stage is ModelStage.ARCHIVED:
            raise RegistryError(f"{name} v{version} is archived; use set_stage to revive it")
        stage = to or _NEXT_STAGE[mv.stage]
        if stage not in _ORDER or _ORDER.index(stage) <= _ORDER.index(mv.stage):
            raise RegistryError(f"cannot promote {name} v{version} from {mv.stage} to {stage}")
        return stage

    return _apply(name, version, registry_dir, target)


def rollback(name: str, *, registry_dir: str | Path | None = None) -> ModelVersion:
    """Restore the version most recently displaced from production; archive the current one."""

    def change(index: RegistryIndex) -> tuple[RegistryIndex, ModelVersion]:
        current = index.in_stage(name, ModelStage.PRODUCTION)
        for t in reversed(index.history):
            left_prod = t.name == name and t.from_stage is ModelStage.PRODUCTION
            if left_prod and (current is None or t.version != current.version):
                new = index.with_stage(name, t.version, ModelStage.PRODUCTION, _now())
                return new, _get(new, name, t.version)
        raise RegistryError(f"no earlier production version of {name!r} to roll back to")

    return update_index(_root(registry_dir), change)
