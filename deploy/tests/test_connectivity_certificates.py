"""A host whose certificate chain Python cannot verify is not necessarily unreachable.

On a Windows installed a moment ago, Python's view of the root store lacks roots that
Windows itself fetches on first use. All three setup hosts then fail verification and the
launcher said "No internet connection" on a machine with a working one; opening it a
second time passed. The check now asks Windows' own TLS stack before it gives up.
"""

import ssl
import subprocess
import urllib.error

import pytest

from launcher import connectivity


def _refused_by_certificate(*_args, **_kwargs):
    raise urllib.error.URLError(ssl.SSLCertVerificationError(1, "unable to get issuer certificate"))


def _refused_by_network(*_args, **_kwargs):
    raise urllib.error.URLError(OSError("no route to host"))


@pytest.fixture
def python_cannot_verify(monkeypatch):
    monkeypatch.setattr(connectivity.urllib.request, "urlopen", _refused_by_certificate)
    monkeypatch.setattr(connectivity._ipv4_opener, "open", _refused_by_certificate)
    monkeypatch.setattr(connectivity, "_TIMEOUTS_SECONDS", (1, 1))


def _system_stack(monkeypatch, *, exit_code, platform="win32", curl="C:/Windows/System32/curl.exe"):
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, exit_code)

    monkeypatch.setattr(connectivity.sys, "platform", platform)
    monkeypatch.setattr(connectivity.shutil, "which", lambda _name: curl)
    monkeypatch.setattr(connectivity.subprocess, "run", run)
    return calls


def test_certificate_refusal_is_reachable_when_the_system_answers(python_cannot_verify, monkeypatch):
    calls = _system_stack(monkeypatch, exit_code=0)
    assert connectivity._reachable("https://pypi.org/simple/") is True
    assert calls and calls[0][-1] == "https://pypi.org/simple/"


def test_certificate_refusal_stays_unreachable_when_the_system_fails_too(python_cannot_verify, monkeypatch):
    _system_stack(monkeypatch, exit_code=35)
    assert connectivity._reachable("https://pypi.org/simple/") is False


def test_a_network_failure_never_asks_the_system(monkeypatch):
    monkeypatch.setattr(connectivity.urllib.request, "urlopen", _refused_by_network)
    monkeypatch.setattr(connectivity._ipv4_opener, "open", _refused_by_network)
    monkeypatch.setattr(connectivity, "_TIMEOUTS_SECONDS", (1, 1))
    calls = _system_stack(monkeypatch, exit_code=0)
    assert connectivity._reachable("https://pypi.org/simple/") is False
    assert calls == []


def test_off_windows_the_certificate_failure_is_final(python_cannot_verify, monkeypatch):
    calls = _system_stack(monkeypatch, exit_code=0, platform="linux")
    assert connectivity._reachable("https://pypi.org/simple/") is False
    assert calls == []


def test_without_curl_the_certificate_failure_is_final(python_cannot_verify, monkeypatch):
    calls = _system_stack(monkeypatch, exit_code=0, curl=None)
    assert connectivity._reachable("https://pypi.org/simple/") is False
    assert calls == []


def test_a_curl_that_cannot_start_counts_as_unreachable(python_cannot_verify, monkeypatch):
    _system_stack(monkeypatch, exit_code=0)

    def broken(*_args, **_kwargs):
        raise OSError("cannot start")

    monkeypatch.setattr(connectivity.subprocess, "run", broken)
    assert connectivity._reachable("https://pypi.org/simple/") is False


def test_all_three_hosts_verified_by_the_system_is_not_offline(python_cannot_verify, monkeypatch):
    _system_stack(monkeypatch, exit_code=0)
    assert connectivity.check().ok
