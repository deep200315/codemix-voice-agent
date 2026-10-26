"""Parallel, resumable HTTP range downloads (stdlib only).

Some networks throttle each TCP connection (measured 2026-10-26: ~20 KB/s per connection,
16 connections = 316 KB/s), so one big file is fetched as many byte ranges at once. Chunks
are written in place into a pre-sized file; finished chunk offsets go to `<dest>.parts.json`
so a crash or a power cut resumes where it stopped.
"""

import http.client
import json
import threading
import time
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

Fetch = Callable[[str, int, int], bytes]  # (url, first byte, last byte inclusive) -> bytes


@dataclass(frozen=True)
class ChunkPlan:
    start: int
    end: int  # inclusive


def plan_chunks(size: int, *, chunk_size: int) -> list[ChunkPlan]:
    return [ChunkPlan(s, min(s + chunk_size, size) - 1) for s in range(0, size, chunk_size)]


def remote_size(url: str, *, timeout: float = 30.0) -> int:
    """Content-Length after redirects (a 1-byte range request, as some CDNs refuse HEAD)."""
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        total = resp.headers.get("Content-Range", "").rpartition("/")[2]
        return int(total) if total.isdigit() else int(resp.headers["Content-Length"])


def http_fetch(url: str, start: int, end: int, *, timeout: float = 60.0) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if resp.status != 206 and not (start == 0 and resp.status == 200):
            raise OSError(f"server ignored the range request (HTTP {resp.status})")
        data: bytes = resp.read()
        return data


def parallel_download(
    url: str,
    dest: Path,
    *,
    size: int | None = None,
    connections: int = 32,
    chunk_size: int = 8 * 1024 * 1024,
    retries: int = 20,
    fetch: Fetch = http_fetch,
    sleep: Callable[[float], None] = time.sleep,
    on_progress: Callable[[int, int], None] | None = None,
    mirrors: tuple[str, ...] = (),
) -> Path:
    """Chunks go round-robin over `url` and `mirrors`; a failing URL hands the chunk on."""
    size = remote_size(url) if size is None else size
    state = dest.with_name(dest.name + ".parts.json")
    done: set[int] = set(json.loads(state.read_text())["done"]) if state.exists() else set()
    if not dest.exists() or dest.stat().st_size != size:
        with dest.open("wb") as f:
            f.truncate(size)
        done = set()
    todo = [c for c in plan_chunks(size, chunk_size=chunk_size) if c.start not in done]
    lock = threading.Lock()
    finished = [size - sum(c.end - c.start + 1 for c in todo)]

    urls = (url, *mirrors)

    def get(chunk: ChunkPlan) -> None:
        want = chunk.end - chunk.start + 1
        first = (chunk.start // chunk_size) % len(urls)
        for attempt in range(retries):
            try:
                data = fetch(urls[(first + attempt) % len(urls)], chunk.start, chunk.end)
                if len(data) != want:
                    raise OSError(f"short chunk at {chunk.start}: {len(data)} of {want} bytes")
                break
            except (OSError, http.client.HTTPException):  # IncompleteRead is not an OSError
                if attempt == retries - 1:
                    raise
                sleep(min(30.0, 2.0**attempt))
        with lock:
            with dest.open("r+b") as f:
                f.seek(chunk.start)
                f.write(data)
            done.add(chunk.start)
            state.write_text(json.dumps({"url": url, "size": size, "done": sorted(done)}))
            finished[0] += want
            if on_progress:
                on_progress(finished[0], size)

    pool = ThreadPoolExecutor(max_workers=connections)
    try:
        for future in [pool.submit(get, c) for c in todo]:
            future.result()
    except BaseException:
        pool.shutdown(wait=True, cancel_futures=True)  # stop queued chunks; keep progress
        raise
    pool.shutdown(wait=True)
    state.unlink(missing_ok=True)
    return dest
