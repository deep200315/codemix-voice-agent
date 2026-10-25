"""`codemix fetch`: parallel, resumable download of one large file (data/fetch.py)."""

import time
from pathlib import Path
from typing import Annotated

import typer


def fetch(
    url: str,
    dest: Path,
    connections: int = typer.Option(48, min=1, help="Parallel range requests"),
    chunk_mb: int = typer.Option(8, min=1, help="Chunk size in MiB"),
    mirror: Annotated[
        list[str] | None, typer.Option(help="Same file at another URL (repeatable)")
    ] = None,
) -> None:
    """Download URL to DEST over many connections; rerun the same command to resume."""
    from codemix.data.fetch import parallel_download

    dest.parent.mkdir(parents=True, exist_ok=True)
    t0, last = time.monotonic(), [0.0]

    def progress(done: int, size: int) -> None:
        now = time.monotonic()
        if now - last[0] >= 10 or done == size:
            last[0] = now
            rate = done / max(now - t0, 1e-6) / 1e6
            typer.echo(
                f"  {done / 1e6:,.0f} / {size / 1e6:,.0f} MB ({rate:.2f} MB/s avg)", err=True
            )

    parallel_download(
        url,
        dest,
        connections=connections,
        chunk_size=chunk_mb * 1024 * 1024,
        on_progress=progress,
        mirrors=tuple(mirror or ()),
    )
    typer.echo(f"{dest} ({dest.stat().st_size:,} bytes)")
