"""Session state storage behind a small Protocol (in-memory now, Redis later)."""

from threading import Lock
from typing import Protocol, runtime_checkable

from codemix.domain.dialogue import SessionState


@runtime_checkable
class SessionStore(Protocol):
    def get(self, session_id: str) -> SessionState | None: ...

    def put(self, state: SessionState) -> None: ...

    def delete(self, session_id: str) -> None: ...


class InMemorySessionStore:
    """Process-local store keyed by session_id. States are immutable, so no copies needed."""

    def __init__(self) -> None:
        self._states: dict[str, SessionState] = {}
        self._lock = Lock()

    def get(self, session_id: str) -> SessionState | None:
        with self._lock:
            return self._states.get(session_id)

    def put(self, state: SessionState) -> None:
        with self._lock:
            self._states[state.session_id] = state

    def delete(self, session_id: str) -> None:
        with self._lock:
            self._states.pop(session_id, None)

    def __len__(self) -> int:
        return len(self._states)
