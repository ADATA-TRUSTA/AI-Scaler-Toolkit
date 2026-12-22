"""Quit while the starter model is downloading has to end the process.

The wait runs on the bootstrap thread, which pywebview does not mark as a daemon. Once
Quit had stopped the service every poll failed, no terminal status ever arrived, and
the launcher stayed in the process list with no window and no tray icon.
"""

import threading

import pytest

from launcher import starter_model


@pytest.fixture
def downloading(monkeypatch):
    """A download in progress, whose service stops answering once `down` is set."""
    down = threading.Event()
    polled = threading.Event()

    def request(_port, path, body=None):
        if body is not None:
            return {"task_id": "t1"}
        polled.set()
        if down.is_set():
            raise ConnectionRefusedError("the service has been stopped")
        return {"status": "downloading"}

    monkeypatch.setattr(starter_model, "_request", request)
    monkeypatch.setattr(starter_model, "registered", lambda _port, _starter: False)
    monkeypatch.setattr(starter_model, "choose", lambda: starter_model.GGUF)
    monkeypatch.setattr(starter_model, "_downloaded", lambda _starter: 0)
    monkeypatch.setattr(starter_model.state, "get", lambda _key, default=None: None)
    stored = []
    monkeypatch.setattr(starter_model.state, "set", lambda key, value: stored.append(key))
    monkeypatch.setattr(starter_model, "_POLL_SECONDS", 0.01)
    return down, polled, stored


def test_quitting_ends_the_wait_after_the_service_is_gone(downloading):
    down, polled, stored = downloading
    quitting = threading.Event()
    result = []
    worker = threading.Thread(
        target=lambda: result.append(
            starter_model.fetch(1, lambda *_: None, cancelled=quitting)),
        daemon=True)
    worker.start()
    assert polled.wait(5)

    down.set()
    quitting.set()
    worker.join(5)

    assert not worker.is_alive()
    assert result == [None]
    # Not recorded as fetched, so the next start asks again.
    assert stored == []


def test_the_launcher_hands_the_wait_its_quit_event():
    from pathlib import Path

    from launcher import __main__ as launcher_main

    text = Path(launcher_main.__file__).read_text(encoding="utf-8")
    call = text[text.index("starter_model.fetch("):]
    assert "cancelled=self._quitting" in call[:call.index("except Exception")]
