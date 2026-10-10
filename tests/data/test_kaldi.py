from pathlib import Path

import pytest

from codemix.data.kaldi import read_kaldi_dir


def write(d: Path, name: str, lines: list[str]) -> None:
    (d / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_segmented_dir(tmp_path: Path) -> None:
    write(tmp_path, "text", ["u1 मेरा नाम है", "u2 click on File menu", "u3   "])
    write(tmp_path, "wav.scp", ["rec1 files/rec1.wav"])
    write(tmp_path, "segments", ["u1 rec1 0.00 2.50", "u2 rec1 2.50 4.00", "u3 rec1 4.0 5.0"])
    rows = read_kaldi_dir(tmp_path, tags=("mucs",))
    assert [r.id for r in rows] == ["u1", "u2"]  # empty transcript dropped
    assert rows[0].audio_path == tmp_path / "files/rec1.wav"
    assert (rows[1].start_s, rows[1].end_s) == (2.5, 4.0)
    assert rows[0].tags == ("mucs",)


def test_unsegmented_dir(tmp_path: Path) -> None:
    write(tmp_path, "text", ["u1 hello"])
    write(tmp_path, "wav.scp", ["u1 /abs/u1.wav"])
    (row,) = read_kaldi_dir(tmp_path)
    assert row.audio_path == Path("/abs/u1.wav")
    assert row.start_s is None


def test_piped_wav_scp_rejected(tmp_path: Path) -> None:
    write(tmp_path, "text", ["u1 hello"])
    write(tmp_path, "wav.scp", ["u1 sox x.flac -t wav - |"])
    with pytest.raises(ValueError, match="pipe"):
        read_kaldi_dir(tmp_path)


def test_audio_root(tmp_path: Path) -> None:
    write(tmp_path, "text", ["u1 hello"])
    write(tmp_path, "wav.scp", ["u1 u1.wav"])
    (row,) = read_kaldi_dir(tmp_path, audio_root=tmp_path.parent)
    assert row.audio_path == tmp_path.parent / "u1.wav"
