"""A service that dies is started again a bounded number of times, then reported."""

import threading
import time

import pytest

from launcher import config, service_manager
from launcher.service_manager import ServiceManager


class FakeProcess:
    returncode = 1

    def poll(self):
        return 1


@pytest.fixture
def manager(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "log_dir", lambda: tmp_path)
    (tmp_path / service_manager.SERVICE_LOG).write_text("boom: out of memory\n", encoding="utf-8")
    m = ServiceManager()
    m._process = FakeProcess()
    m.starts = 0
    m.alive = False

    def start(*_a, **_k):
        m.starts += 1
        if not m.starts_succeed:
            raise RuntimeError("The service stopped while starting")
        m.alive = True

    m.starts_succeed = True
    monkeypatch.setattr(m, "start", start)
    # "ours" when alive, "free" otherwise; the exited FakeProcess makes has_stopped true.
    monkeypatch.setattr(m, "status", lambda: "ours" if m.alive else "free")
    return m


def run_watch(manager, **kwargs):
    lost, restarted, done = [], [], threading.Event()
    manager.watch(lambda d: (lost.append(d), done.set()), interval=0.01,
                  on_restarted=lambda d, a, n: restarted.append((a, n)), **kwargs)
    return lost, restarted, done


def test_restarts_and_keeps_the_crash_output(manager, tmp_path):
    lost, restarted, done = run_watch(manager)
    deadline = time.monotonic() + 5
    while not restarted and time.monotonic() < deadline:
        time.sleep(0.02)
    manager.unwatch()
    assert restarted[0] == (1, service_manager.MAX_AUTO_RESTARTS)
    assert lost == []
    assert (tmp_path / service_manager.CRASH_LOG).read_text(encoding="utf-8").startswith("boom")


def test_gives_up_when_the_restart_does_not_come_up(manager):
    manager.starts_succeed = False  # every start fails to bring it back
    lost, restarted, done = run_watch(manager)
    assert done.wait(5)
    assert len(lost) == 1
    assert manager.starts == 1  # a restart that fails to come up is not retried
    assert restarted == []


def test_no_restart_when_unwatched(manager):
    manager.unwatch()
    manager._watch_stop.set()
    lost, _, done = run_watch(manager)
    manager.unwatch()
    assert manager.starts == 0


def test_gives_up_after_repeated_deaths(manager):
    """It comes back each time but dies again shortly after: stop at the limit."""

    def start():
        manager.starts += 1
        manager.alive = True
        threading.Timer(0.1, lambda: setattr(manager, "alive", False)).start()

    manager.start = start
    lost, restarted, done = run_watch(manager)
    assert done.wait(10)
    assert manager.starts == service_manager.MAX_AUTO_RESTARTS
    assert len(restarted) == service_manager.MAX_AUTO_RESTARTS
    assert len(lost) == 1
