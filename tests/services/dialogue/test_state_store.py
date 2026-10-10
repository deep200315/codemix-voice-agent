from codemix.domain.dialogue import SessionState
from codemix.services.dialogue.state_store import InMemorySessionStore, SessionStore


def test_in_memory_store_round_trip() -> None:
    store = InMemorySessionStore()
    assert isinstance(store, SessionStore)
    assert store.get("a") is None
    state = SessionState(session_id="a", scenario="collections")
    store.put(state)
    assert store.get("a") is state
    store.put(state.model_copy(update={"angry_streak": 1}))
    got = store.get("a")
    assert got is not None and got.angry_streak == 1
    store.delete("a")
    store.delete("missing")
    assert store.get("a") is None and len(store) == 0
