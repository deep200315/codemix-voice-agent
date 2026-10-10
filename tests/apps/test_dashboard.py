import json
import threading
import urllib.request
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest

from codemix.apps.dashboard.server import make_server
from codemix.domain.asr_eval import AsrRunMeta
from codemix.evals.stage.progress import ProgressLog


@pytest.fixture
def base_url(tmp_path: Path) -> Iterator[str]:
    log = ProgressLog(tmp_path / "run.jsonl")
    log.start(
        AsrRunMeta(config_name="b", model="m", manifest="x", total=5, started_at=datetime.now(UTC))
    )
    server = make_server(log, host="127.0.0.1", port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def test_serves_page_and_summary(base_url: str) -> None:
    page = urllib.request.urlopen(base_url + "/").read().decode()
    assert "<title>" in page and "/api/summary" in page
    data = json.loads(urllib.request.urlopen(base_url + "/api/summary").read())
    assert data["total"] == 5 and data["done"] == 0


def test_unknown_path_is_404(base_url: str) -> None:
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(base_url + "/nope")
    assert e.value.code == 404
