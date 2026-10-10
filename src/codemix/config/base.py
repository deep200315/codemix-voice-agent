from pydantic import BaseModel, ConfigDict


class ConfigModel(BaseModel):
    """Base for YAML-backed config: immutable, typos in keys are errors."""

    model_config = ConfigDict(frozen=True, extra="forbid")
