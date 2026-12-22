"""`--quit`: ask the running copy to quit, and wait until it has.

The uninstaller runs it before deleting anything. Without it, a silent uninstall made
while the service was up exited 0 and left the launcher and the backend running from a
half-deleted folder, port 8571 still answering and twenty files in use.
"""

import socket
import threading
from pathlib import Path

import pytest

from launcher import __main__ as launcher_main
from launcher import single_instance

ISS = Path(__file__).resolve().parents[1] / "windows" / "installer.iss"


@pytest.fixture
def free_port(monkeypatch):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    monkeypatch.setattr(single_instance, "PORT", port)
    yield port
    single_instance.release()
    single_instance.existing_instance = None


def test_nothing_running_is_not_an_error(free_port):
    assert single_instance.request_quit(wait=1) == "none"


def test_a_running_copy_is_asked_and_let_go_of_the_port(free_port):
    asked = threading.Event()

    def quit_like_the_tray() -> None:
        asked.set()
        single_instance.release()  # the last thing a quitting copy does

    assert single_instance.acquire(lambda: None, on_quit=quit_like_the_tray) is True
    assert single_instance.request_quit(wait=5) == "quit"
    assert asked.is_set()


def test_a_headless_copy_answers_too(free_port):
    def quit_like_the_tray() -> None:
        single_instance.release()

    assert single_instance.acquire(lambda: None, on_quit=quit_like_the_tray,
                                   windowless=True) is True
    assert single_instance.request_quit(wait=5) == "quit"


def test_a_copy_that_does_not_go_is_reported(free_port):
    assert single_instance.acquire(lambda: None, on_quit=lambda: None) is True
    assert single_instance.request_quit(wait=1) == "timeout"


def test_a_copy_without_a_quit_handler_is_reported_as_ignoring_it(free_port):
    # What a launcher older than 0.1.3 looks like: it holds the port, and "quit" is not
    # something it acts on.
    assert single_instance.acquire(lambda: None) is True
    assert single_instance.request_quit(wait=1) == "ignored"


@pytest.mark.parametrize(("result", "code"), [("none", 0), ("quit", 0),
                                              ("timeout", 1), ("ignored", 1)])
def test_exit_code_says_whether_the_app_is_gone(monkeypatch, capsys, result, code):
    monkeypatch.setattr(single_instance, "request_quit", lambda: result)
    assert launcher_main.main(["--quit"]) == code
    assert f"quit: {result}" in capsys.readouterr().out


def test_headless_hands_the_single_instance_port_a_quit_handler(monkeypatch):
    seen = {}

    def acquire(_activate, on_quit=None, windowless=False):
        seen["on_quit"], seen["windowless"] = on_quit, windowless
        return False  # stop there: another copy "is running"

    monkeypatch.setattr(launcher_main.hardening, "enforces_redirection_trust", lambda: False)
    monkeypatch.setattr(launcher_main.config, "ensure_writable_payload", lambda: Path("."))
    monkeypatch.setattr(single_instance, "acquire", acquire)

    assert launcher_main.headless() == 2
    assert callable(seen["on_quit"]) and seen["windowless"] is True


def test_uninstaller_stops_the_application_before_it_deletes_anything():
    text = ISS.read_text(encoding="utf-8")
    body = text[text.index("procedure StopTheRunningApplication"):]
    body = body[:body.index("\nend;")]
    assert "'--quit'" in body
    # The fallback ends what is left running under the program directory by path ...
    assert "Stop-Process" in body and "StartsWith" in body
    # ... but never the uninstaller, which runs from that directory too.
    assert "unins*" in body

    step = text[text.index("procedure CurUninstallStepChanged"):]
    assert step.index("StopTheRunningApplication();") < step.index(
        "CleanUpBeyondTheProgramDirectory();")


def test_every_delete_question_defaults_to_no():
    text = ISS.read_text(encoding="utf-8")
    prompts = text.split("SuppressibleMsgBox(")[1:]
    deletes = [p[:p.index(");")] for p in prompts if p.lstrip().startswith("'Also remove")]
    assert len(deletes) == 3
    for prompt in deletes:
        assert "MB_YESNO or MB_DEFBUTTON2, IDNO" in prompt
