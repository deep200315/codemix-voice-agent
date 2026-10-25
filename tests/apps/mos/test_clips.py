from pathlib import Path

import pytest

from codemix.apps.mos.clips import load_clips, rater_order


def test_load_clips_resolves_audio_against_each_manifest(manifests: list[Path]) -> None:
    clips = load_clips(manifests)
    assert len(clips) == 20
    assert {c.row.system for c in clips} == {"baseline", "improved"}
    first = clips[0]
    assert first.key == "baseline/neutral-hi-en-01"
    assert first.audio_path == manifests[0].parent / "wavs" / "neutral-hi-en-01.wav"


def test_missing_system_takes_the_folder_name_and_duplicates_are_rejected(
    manifests: list[Path], tmp_path: Path
) -> None:
    text = manifests[0].read_text(encoding="utf-8").replace('"system":"baseline"', '"system":""')
    unnamed = tmp_path / "v2" / "manifest.jsonl"
    unnamed.parent.mkdir()
    unnamed.write_text(text, encoding="utf-8")
    assert {c.row.system for c in load_clips([unnamed])} == {"v2"}
    with pytest.raises(ValueError, match="duplicate"):
        load_clips([manifests[0], manifests[0]])


def test_rater_order_is_random_per_rater_but_stable(manifests: list[Path]) -> None:
    clips = load_clips(manifests)
    alice = [c.key for c in rater_order(clips, "alice")]
    assert alice == [c.key for c in rater_order(clips, "alice")]
    assert alice != [c.key for c in rater_order(clips, "bob")]
    assert alice != [c.key for c in clips] and sorted(alice) == sorted(c.key for c in clips)
    systems = [k.split("/")[0] for k in alice[:10]]
    assert len(set(systems)) == 2  # systems are interleaved, not blocked
    assert alice != [c.key for c in rater_order(clips, "alice", seed="study-2")]


def test_rater_order_skips_done_clips_keeping_the_order(manifests: list[Path]) -> None:
    clips = load_clips(manifests)
    full = [c.key for c in rater_order(clips, "alice")]
    rest = [c.key for c in rater_order(clips, "alice", done=set(full[:3]))]
    assert rest == full[3:]
