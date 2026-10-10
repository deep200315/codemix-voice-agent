"""Kaldi data dirs (text, wav.scp, optional segments) -> ASR manifest rows."""

from pathlib import Path

from codemix.domain.asr_eval import AsrManifestRow


def _read_table(path: Path) -> dict[str, str]:
    table = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, _, value = line.strip().partition(" ")
        if key:
            table[key] = value.strip()
    return table


def read_kaldi_dir(
    data_dir: str | Path,
    *,
    tags: tuple[str, ...] = (),
    audio_root: str | Path | None = None,
) -> list[AsrManifestRow]:
    """Rows in `text` order. Utterances with an empty transcript are skipped.

    Relative wav.scp paths resolve against `audio_root` (default: `data_dir`).
    """
    data_dir = Path(data_dir)
    root = Path(audio_root) if audio_root is not None else data_dir
    texts = _read_table(data_dir / "text")
    wavs = _read_table(data_dir / "wav.scp")
    for rec, value in wavs.items():
        if value.endswith("|"):
            raise ValueError(f"{data_dir}/wav.scp: pipe commands are not supported ({rec})")
    seg_path = data_dir / "segments"
    segments = _read_table(seg_path) if seg_path.exists() else {}

    rows = []
    for utt, text in texts.items():
        if not text:
            continue
        start_s = end_s = None
        rec = utt
        if utt in segments:
            rec, start, end = segments[utt].split()
            start_s, end_s = float(start), float(end)
        audio = Path(wavs[rec])
        rows.append(
            AsrManifestRow(
                id=utt,
                audio_path=audio if audio.is_absolute() else root / audio,
                text=text,
                tags=tags,
                start_s=start_s,
                end_s=end_s,
            )
        )
    return rows
