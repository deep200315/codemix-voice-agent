"""Locked read-modify-write of the registry index, with an atomic replace on save."""

import fcntl
import os
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TypeVar

from codemix.config.model_refs import INDEX_FILE, read_index
from codemix.domain.registry import RegistryIndex

LOCK_FILE = ".index.lock"
T = TypeVar("T")


@contextmanager
def index_lock(root: Path) -> Iterator[None]:
    """Serializes writers (register / stage changes) across processes on one machine."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / LOCK_FILE).open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def write_index(root: Path, index: RegistryIndex) -> None:
    """Write to a temp file in the same folder, fsync, then rename over the old index."""
    fd, tmp = tempfile.mkstemp(dir=root, prefix=".index-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(index.model_dump_json(indent=2) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, root / INDEX_FILE)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def update_index(root: Path, change: Callable[[RegistryIndex], tuple[RegistryIndex, T]]) -> T:
    """Apply `change` to the current index under the lock and save what it returns."""
    with index_lock(root):
        new_index, result = change(read_index(root))
        write_index(root, new_index)
    return result
