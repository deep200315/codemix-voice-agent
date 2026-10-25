"""Resolves `models:/<name>/<stage|version>` registry refs to artifact paths (plan.md §8.2).

Configs name registry versions, never local paths. Anything that is not a `models:/` ref
(a local path, an HF Hub id) passes through unchanged. Writes live in `codemix.ops.registry`.
"""

import re
from pathlib import Path

from pydantic import ValidationError

from codemix.config.settings import get_settings
from codemix.domain.registry import ModelStage, ModelVersion, RegistryIndex

MODEL_REF_PREFIX = "models:/"
INDEX_FILE = "index.json"

_SELECTOR = re.compile(r"^v?(?P<version>[1-9]\d*)$")
_FORMAT = "models:/<name>/<stage or version>"


class ModelRefError(ValueError):
    """A `models:/` ref is malformed or names nothing in the registry."""


def is_model_ref(ref: str) -> bool:
    return ref.startswith(MODEL_REF_PREFIX)


def parse_model_ref(ref: str) -> tuple[str, ModelStage | int]:
    parts = ref.removeprefix(MODEL_REF_PREFIX).split("/")
    if not is_model_ref(ref) or len(parts) != 2 or not all(parts):
        raise ModelRefError(f"{ref!r}: expected {_FORMAT}")
    name, selector = parts
    if m := _SELECTOR.match(selector):
        return name, int(m["version"])
    try:
        return name, ModelStage(selector.lower())
    except ValueError:
        stages = ", ".join(s.value for s in ModelStage)
        raise ModelRefError(
            f"{ref!r}: expected {_FORMAT}; stage is one of {stages}, version is 1, 2, ..."
        ) from None


def read_index(registry_dir: str | Path) -> RegistryIndex:
    """The registry index, or an empty one if nothing has been registered yet."""
    path = Path(registry_dir) / INDEX_FILE
    if not path.is_file():
        return RegistryIndex()
    try:
        return RegistryIndex.model_validate_json(path.read_bytes())
    except ValidationError as e:
        raise ModelRefError(f"{path}: corrupt registry index: {e}") from e


def lookup_model_ref(ref: str, *, registry_dir: str | Path) -> ModelVersion:
    """The registry entry a `models:/` ref points at."""
    name, selector = parse_model_ref(ref)
    if not (Path(registry_dir) / INDEX_FILE).is_file():
        raise ModelRefError(
            f"{ref!r}: no registry at {registry_dir} (set CODEMIX_REGISTRY_DIR, or add a "
            f"version with `codemix register <artifact> --name {name}`)"
        )
    index = read_index(registry_dir)
    versions = index.for_name(name)
    if not versions:
        known = ", ".join(index.names()) or "none"
        raise ModelRefError(f"{ref!r}: no model {name!r} in {registry_dir} (known: {known})")
    found = (
        index.get(name, selector) if isinstance(selector, int) else index.in_stage(name, selector)
    )
    if found is None:
        listing = ", ".join(f"v{v.version} ({v.stage})" for v in versions)
        what = (
            f"version {selector} of {name!r}"
            if isinstance(selector, int)
            else (f"{selector} version of {name!r}")
        )
        raise ModelRefError(f"{ref!r}: no {what}; registered: {listing}")
    return found


def artifact_location(mv: ModelVersion, registry_dir: str | Path) -> Path:
    return Path(registry_dir) / mv.artifact_path  # an absolute artifact_path wins


def resolve_model_ref(ref: str, *, registry_dir: str | Path) -> str:
    """Artifact path for a `models:/` ref; any other string is returned unchanged."""
    if not is_model_ref(ref):
        return ref
    mv = lookup_model_ref(ref, registry_dir=registry_dir)
    path = artifact_location(mv, registry_dir)
    if not path.exists():
        raise ModelRefError(f"{ref!r}: v{mv.version} artifact is missing at {path}")
    return str(path)


def resolve_adapter(ref: str | None) -> str | None:
    """`resolve_model_ref` against `AppSettings.registry_dir`; None stays None."""
    if ref is None:
        return None
    return resolve_model_ref(ref, registry_dir=get_settings().registry_dir)
