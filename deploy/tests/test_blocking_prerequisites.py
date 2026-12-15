"""A prerequisite that could not be installed ends in the failure screen, with a way out."""

import importlib
from pathlib import Path

import pytest

from launcher import preflight, remedy

launcher_main = importlib.import_module("launcher.__main__")


class Sink:
    """A Launcher with the window replaced by a list of the scripts pushed to it."""

    @staticmethod
    def make():
        app = object.__new__(launcher_main.Launcher)
        app.scripts = []
        app._unsupported = False
        app._js = app.scripts.append
        return app


def blocked(label="WebView2 runtime", fixer="webview2"):
    return preflight.Report([preflight.Check(
        "webview2", label, ok=False, required=True, detail="Renders the application window.",
        remedy="https://example.invalid/", fixer=fixer)])


def test_failed_repair_shows_the_failure_screen_and_says_it_was_tried():
    app = Sink.make()
    app._report_blocking(blocked(), ["WebView2 runtime"])
    (script,) = app.scripts
    assert script.startswith("window.showFailure(")
    assert "Setup tried to install WebView2 runtime" in script
    assert app._unsupported is True  # closing the window exits instead of hiding it


def test_nothing_to_repair_also_ends_in_the_failure_screen():
    app = Sink.make()
    app._report_blocking(blocked(fixer=""), [])
    (script,) = app.scripts
    assert script.startswith("window.showFailure(")
    assert "Setup tried" not in script
    assert app._unsupported is True


def test_install_missing_reports_what_it_attempted(monkeypatch):
    app = Sink.make()
    app._set_step = lambda *a, **k: None
    monkeypatch.setattr(remedy, "apply", lambda fixer: False)
    monkeypatch.setattr(preflight, "run", lambda: blocked())
    report, attempted = app._install_missing(blocked())
    assert attempted == ["WebView2 runtime"]
    assert not report.ok


def test_install_missing_attempts_nothing_when_something_else_blocks(monkeypatch):
    app = Sink.make()
    monkeypatch.setattr(remedy, "apply", lambda fixer: pytest.fail("must not install"))
    mixed = preflight.Report(blocked().checks + [preflight.Check(
        "accelerator", "GPU", ok=False, required=True, detail="No GPU.")])
    _report, attempted = app._install_missing(mixed)
    assert attempted == []


def test_the_failure_screen_replaces_the_starting_heading():
    # The page opens under "Starting AI Scaler Toolkit"; a failure that left it there read as a
    # start that was still going, above a message saying it had stopped.
    html = (Path(__file__).resolve().parents[1] / "launcher" / "ui" / "progress.html").read_text(
        encoding="utf-8"
    )
    body = html.split("window.showFailure = function", 1)[1].split("};", 1)[0]
    assert 'getElementById("heading").textContent' in body
    assert "Starting" not in body.split('getElementById("heading").textContent', 1)[1].split(";", 1)[0]
