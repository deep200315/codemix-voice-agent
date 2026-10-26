import json
from pathlib import Path

import pytest

from codemix.data.fetch import ChunkPlan, parallel_download, plan_chunks

PAYLOAD = bytes(range(256)) * 400  # 102,400 bytes


def fake_fetcher(data: bytes, fail_once: set[int] | None = None):  # type: ignore[no-untyped-def]
    failed: set[int] = set()

    def fetch(url: str, start: int, end: int) -> bytes:
        if fail_once and start in fail_once and start not in failed:
            failed.add(start)
            raise OSError("connection reset")
        return data[start : end + 1]

    return fetch


def test_plan_covers_the_file_exactly() -> None:
    chunks = plan_chunks(10_000, chunk_size=3_000)
    assert chunks == [
        ChunkPlan(0, 2_999),
        ChunkPlan(3_000, 5_999),
        ChunkPlan(6_000, 8_999),
        ChunkPlan(9_000, 9_999),
    ]


def test_download_reassembles_and_retries(tmp_path: Path) -> None:
    dest = tmp_path / "f.bin"
    parallel_download(
        "http://x/f",
        dest,
        size=len(PAYLOAD),
        connections=8,
        chunk_size=7_000,
        fetch=fake_fetcher(PAYLOAD, fail_once={7_000, 21_000}),
        sleep=lambda s: None,
    )
    assert dest.read_bytes() == PAYLOAD
    assert not dest.with_name("f.bin.parts.json").exists()


def test_resume_skips_finished_chunks(tmp_path: Path) -> None:
    dest = tmp_path / "f.bin"
    calls: list[int] = []
    crashed: list[bool] = []
    base = fake_fetcher(PAYLOAD)

    def counting(url: str, start: int, end: int) -> bytes:
        calls.append(start)
        if start == 14_000 and not crashed:
            crashed.append(True)
            raise RuntimeError("power cut")  # not an OSError, so it is not retried
        return base(url, start, end)

    with pytest.raises(RuntimeError, match="power cut"):
        parallel_download(
            "http://x/f", dest, size=len(PAYLOAD), connections=1, chunk_size=7_000, fetch=counting
        )
    done = set(json.loads(dest.with_name("f.bin.parts.json").read_text())["done"])
    assert {0, 7_000} <= done and 14_000 not in done  # the failed chunk is not recorded
    calls.clear()
    parallel_download(
        "http://x/f", dest, size=len(PAYLOAD), connections=1, chunk_size=7_000, fetch=counting
    )
    assert 14_000 in calls and not done & set(calls)  # only unfinished chunks are fetched again
    assert dest.read_bytes() == PAYLOAD


def test_short_chunk_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(OSError, match="short"):
        parallel_download(
            "http://x/f",
            tmp_path / "f",
            size=10,
            connections=1,
            chunk_size=10,
            fetch=lambda u, s, e: b"abc",
            retries=1,
            sleep=lambda s: None,
        )


def test_mirrors_share_the_chunks(tmp_path: Path) -> None:
    seen: dict[str, int] = {}

    def fetch(url: str, start: int, end: int) -> bytes:
        seen[url] = seen.get(url, 0) + 1
        return PAYLOAD[start : end + 1]

    dest = tmp_path / "f.bin"
    parallel_download(
        "http://a/f",
        dest,
        size=len(PAYLOAD),
        connections=4,
        chunk_size=10_000,
        fetch=fetch,
        mirrors=("http://b/f",),
    )
    assert dest.read_bytes() == PAYLOAD
    assert (
        set(seen) == {"http://a/f", "http://b/f"}
        and abs(seen["http://a/f"] - seen["http://b/f"]) <= 1
    )


def test_a_failing_mirror_falls_back_to_the_others(tmp_path: Path) -> None:
    def fetch(url: str, start: int, end: int) -> bytes:
        if url == "http://dead/f":
            raise OSError("mirror down")
        return PAYLOAD[start : end + 1]

    dest = tmp_path / "f.bin"
    parallel_download(
        "http://a/f",
        dest,
        size=len(PAYLOAD),
        connections=4,
        chunk_size=10_000,
        fetch=fetch,
        mirrors=("http://dead/f",),
        sleep=lambda s: None,
    )
    assert dest.read_bytes() == PAYLOAD


def test_incomplete_read_is_retried(tmp_path: Path) -> None:
    import http.client

    failed: list[int] = []

    def fetch(url: str, start: int, end: int) -> bytes:
        if not failed:
            failed.append(start)
            raise http.client.IncompleteRead(b"partial", 100)  # not an OSError
        return PAYLOAD[start : end + 1]

    dest = tmp_path / "f.bin"
    parallel_download(
        "http://a/f",
        dest,
        size=len(PAYLOAD),
        connections=2,
        chunk_size=10_000,
        fetch=fetch,
        sleep=lambda s: None,
    )
    assert dest.read_bytes() == PAYLOAD
