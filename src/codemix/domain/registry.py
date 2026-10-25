"""Model registry records: versions, stages and the stage history (plan.md §8.2)."""

from datetime import datetime
from enum import StrEnum
from pathlib import Path

from pydantic import Field, model_validator

from codemix.domain.base import DomainModel

# Names appear in `models:/<name>/...` refs and in artifact folder names.
MODEL_NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]*$"


class ModelStage(StrEnum):
    CANDIDATE = "candidate"
    SHADOW = "shadow"
    PRODUCTION = "production"
    ARCHIVED = "archived"


# At most one version per model may hold these stages.
EXCLUSIVE_STAGES = (ModelStage.SHADOW, ModelStage.PRODUCTION)


class ModelVersion(DomainModel):
    name: str = Field(pattern=MODEL_NAME_PATTERN)
    version: int = Field(ge=1)
    stage: ModelStage = ModelStage.CANDIDATE
    artifact_path: Path = Field(description="Relative to the registry dir, unless absolute")
    data_manifest_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    metrics: dict[str, float] = Field(default_factory=dict)
    created_at: datetime
    notes: str = ""

    @property
    def ref(self) -> str:
        return f"models:/{self.name}/{self.version}"


class StageTransition(DomainModel):
    name: str
    version: int
    from_stage: ModelStage | None = Field(description="None when the version is registered")
    to_stage: ModelStage
    at: datetime


class RegistryIndex(DomainModel):
    """The registry's source of truth (`<registry_dir>/index.json`)."""

    versions: tuple[ModelVersion, ...] = ()
    history: tuple[StageTransition, ...] = ()

    @model_validator(mode="after")
    def _consistent(self) -> "RegistryIndex":
        keys = [(v.name, v.version) for v in self.versions]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate (name, version) in registry index")
        for stage in EXCLUSIVE_STAGES:
            holders = [v.name for v in self.versions if v.stage is stage]
            dupes = sorted({n for n in holders if holders.count(n) > 1})
            if dupes:
                raise ValueError(f"more than one {stage} version for {dupes}")
        return self

    def names(self) -> tuple[str, ...]:
        return tuple(sorted({v.name for v in self.versions}))

    def for_name(self, name: str) -> tuple[ModelVersion, ...]:
        return tuple(sorted((v for v in self.versions if v.name == name), key=lambda v: v.version))

    def get(self, name: str, version: int) -> ModelVersion | None:
        return next((v for v in self.for_name(name) if v.version == version), None)

    def in_stage(self, name: str, stage: ModelStage) -> ModelVersion | None:
        """The newest version of `name` in `stage` (the only one, for exclusive stages)."""
        matches = [v for v in self.for_name(name) if v.stage is stage]
        return matches[-1] if matches else None

    def next_version(self, name: str) -> int:
        return max((v.version for v in self.for_name(name)), default=0) + 1

    def with_version(self, mv: ModelVersion) -> "RegistryIndex":
        added = StageTransition(
            name=mv.name, version=mv.version, from_stage=None, to_stage=mv.stage, at=mv.created_at
        )
        return RegistryIndex(versions=(*self.versions, mv), history=(*self.history, added))

    def with_stage(
        self, name: str, version: int, stage: ModelStage, at: datetime
    ) -> "RegistryIndex":
        """Move a version to `stage`; the previous holder of an exclusive stage is archived."""
        target = self.get(name, version)
        if target is None:
            raise ValueError(f"no version {version} of {name!r}")
        if target.stage is stage:
            return self
        moves = [(target, stage)]
        holder = self.in_stage(name, stage) if stage in EXCLUSIVE_STAGES else None
        if holder is not None:
            moves.insert(0, (holder, ModelStage.ARCHIVED))
        new_stage = {mv.version: to for mv, to in moves}
        return RegistryIndex(
            versions=tuple(
                v.model_copy(update={"stage": new_stage[v.version]})
                if v.name == name and v.version in new_stage
                else v
                for v in self.versions
            ),
            history=(
                *self.history,
                *(
                    StageTransition(
                        name=name, version=mv.version, from_stage=mv.stage, to_stage=to, at=at
                    )
                    for mv, to in moves
                ),
            ),
        )
