import numpy as np
import pytest


class FakeParlerBackend:
    """Records (text, description) calls; returns 0.1 s of ones per call."""

    def __init__(self, sample_rate: int = 1_000) -> None:
        self.sample_rate = sample_rate
        self.calls: list[tuple[str, str]] = []

    def generate(self, text: str, description: str) -> np.ndarray:
        self.calls.append((text, description))
        return np.ones((1, self.sample_rate // 10), dtype=np.float64)


@pytest.fixture
def fake_backend() -> FakeParlerBackend:
    return FakeParlerBackend()
