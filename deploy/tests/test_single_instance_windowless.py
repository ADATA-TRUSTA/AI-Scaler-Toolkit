"""A launch that finds a --headless copy running learns there is no window to raise."""

import socket

import pytest

from launcher import single_instance


@pytest.fixture
def free_port(monkeypatch):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    monkeypatch.setattr(single_instance, "PORT", port)
    yield port
    single_instance.release()
    single_instance.existing_instance = None


def test_second_launch_is_told_the_first_has_no_window(free_port):
    assert single_instance.acquire(lambda: None, windowless=True) is True
    assert single_instance.acquire(lambda: None) is False
    assert single_instance.existing_instance == "windowless"


def test_second_launch_still_raises_a_window_copy(free_port):
    raised = []
    assert single_instance.acquire(lambda: raised.append(True)) is True
    assert single_instance.acquire(lambda: None) is False
    assert single_instance.existing_instance == "raised"


def test_existing_instance_is_reset_by_the_next_acquire(free_port):
    single_instance.existing_instance = "windowless"
    assert single_instance.acquire(lambda: None) is True
    assert single_instance.existing_instance is None
