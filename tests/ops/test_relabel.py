import json
from pathlib import Path
from typing import Any

from codemix.domain.asr_eval import AsrManifestRow
from codemix.domain.reply import AgentReply
from codemix.domain.review import ReviewItem
from codemix.ops.relabel import export_relabelled


def _item(i: int, **update: Any) -> ReviewItem:
    data: dict[str, Any] = {
        "id": f"turn-{i}",
        "reasons": ("low_confidence",),
        "config_name": "baseline",
        "caller_text": "kal dunga",
        "audio_ref": f"data/audio/{i}.wav",
    }
    return ReviewItem.model_validate({**data, **update})


def test_export_writes_training_files_and_manifest(tmp_path: Path) -> None:
    items = [
        _item(0, corrected_text="kal de dunga"),
        _item(1),  # not labelled yet: left out
        _item(2, reasons=("handoff",), corrected_reply=AgentReply(text="Ji, connect karti hoon.")),
    ]
    m = export_relabelled(items, tmp_path)
    assert m.n_items == 2 and m.by_reason == {"handoff": 1, "low_confidence": 1}
    assert set(m.files) == {"relabelled.jsonl", "asr_manifest.jsonl"}
    asr = [
        AsrManifestRow.model_validate_json(ln)
        for ln in (tmp_path / "asr_manifest.jsonl").read_text().splitlines()
    ]
    assert [(r.id, r.text, str(r.audio_path)) for r in asr] == [
        ("turn-0", "kal de dunga", "data/audio/0.wav")
    ]
    on_disk = json.loads((tmp_path / "manifest.json").read_text())
    assert on_disk["manifest_hash"] == m.manifest_hash


def test_any_relabel_gets_a_new_hash(tmp_path: Path) -> None:
    base = [_item(0, corrected_text="kal de dunga"), _item(1, corrected_text="haan ji")]
    first = export_relabelled(base, tmp_path / "a")
    same = export_relabelled(list(reversed(base)), tmp_path / "b")
    assert same.manifest_hash == first.manifest_hash  # content-addressed, order-free

    changed = [base[0], _item(1, corrected_text="haan ji, pakka")]
    assert export_relabelled(changed, tmp_path / "c").manifest_hash != first.manifest_hash
    chained = export_relabelled(base, tmp_path / "d", parent=first.manifest_hash)
    assert chained.parent == first.manifest_hash
    assert chained.manifest_hash != first.manifest_hash
