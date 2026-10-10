"""MUCS 2021 sub-task 2 (OpenSLR 104, CC BY-SA 4.0): Hindi-English code-switched speech.

Download: https://www.openslr.org/104/  (`make data-mucs`). Data is never committed.
"""

from pathlib import Path

from codemix.data.kaldi import read_kaldi_dir
from codemix.data.manifest import write_manifest
from codemix.data.tagging import mix_tags

URL = "https://www.openslr.org/resources/104/Hindi-English_{split}.tar.gz"


def build_mucs_manifest(split_dir: str | Path, out: str | Path) -> Path:
    """`split_dir` is the extracted `test/` (or `train/`) folder."""
    split_dir = Path(split_dir)
    rows = [
        row.model_copy(update={"tags": ("mucs", *mix_tags(row.text))})
        for row in read_kaldi_dir(split_dir / "transcripts", audio_root=split_dir)
    ]
    return write_manifest(rows, out)
