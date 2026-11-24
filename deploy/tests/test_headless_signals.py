"""--headless stops its service on SIGTERM and SIGHUP, not only on Ctrl+C."""

import signal

import pytest

from launcher import __main__ as launcher_main


@pytest.fixture
def restore_handlers():
    names = [n for n in ("SIGTERM", "SIGHUP") if hasattr(signal, n)]
    saved = {n: signal.getsignal(getattr(signal, n)) for n in names}
    yield
    for name, handler in saved.items():
        signal.signal(getattr(signal, name), handler)


def test_sigterm_raises_keyboard_interrupt_so_the_service_gets_stopped(restore_handlers):
    launcher_main._stop_on_termination_signals()
    handler = signal.getsignal(signal.SIGTERM)
    assert callable(handler)
    with pytest.raises(KeyboardInterrupt):
        handler(signal.SIGTERM, None)


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="no SIGHUP on Windows")
def test_sighup_is_handled_the_same_way(restore_handlers):
    launcher_main._stop_on_termination_signals()
    with pytest.raises(KeyboardInterrupt):
        signal.getsignal(signal.SIGHUP)(signal.SIGHUP, None)


def test_off_the_main_thread_it_does_nothing_and_does_not_raise(restore_handlers):
    import threading

    errors = []

    def run():
        try:
            launcher_main._stop_on_termination_signals()
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    assert errors == []
