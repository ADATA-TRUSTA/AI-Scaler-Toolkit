"""
The XPU check must not fail a working driver for being slow, or say the driver is at fault.

The first run on an Intel GPU compiles its kernels. Measured on an Intel iGPU with a cold cache
that took 282 s against a 300 s limit, so a busy machine failed with "kernel compilation is
hanging ... update the driver" on a driver that was fine. The limit and the wording live in
three places that cannot import each other (setup_env.ps1, setup_env.sh and the launcher's
ComfyUI check), so these tests read the two scripts back and run the smoke test against a fake
torch.
"""

import importlib.util
import re
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

pytestmark = pytest.mark.inference

REPO_ROOT = Path(__file__).resolve().parents[2]
PS1 = (REPO_ROOT / "scripts" / "windows" / "setup_env.ps1").read_text(encoding="utf-8")
SH = (REPO_ROOT / "scripts" / "linux" / "setup_env.sh").read_text(encoding="utf-8")
SMOKE = REPO_ROOT / "scripts" / "xpu_smoke.py"


def _ps1_default() -> int:
    found = re.search(r"\[int\]\$XpuCheckTimeoutSec\s*=\s*(\d+)", PS1)
    assert found, "setup_env.ps1 no longer declares a default for -XpuCheckTimeoutSec"
    return int(found.group(1))


def _sh_defaults() -> set[int]:
    chosen = re.findall(r"TRUSTA_XPU_CHECK_TIMEOUT:-(\d+)", SH)
    # The value handed back when the one given is not a positive integer.
    fallback = re.findall(r'resolve_xpu_check_timeout\(\)[\s\S]*?echo "(\d+)"\n\}', SH)
    assert chosen and fallback, "setup_env.sh no longer resolves a default XPU check timeout"
    return {int(v) for v in chosen + fallback}


def test_the_default_is_long_enough_for_a_cold_compile():
    # 282 s measured, so anything near 300 fails a working machine when it is a little busy.
    assert _ps1_default() >= 600


def test_both_scripts_agree_on_the_default():
    assert _sh_defaults() == {_ps1_default()}


def test_the_timeout_message_does_not_blame_the_driver_outright():
    for script in (PS1, SH):
        assert "kernel compilation is hanging" not in script
        assert "an outdated Intel GPU driver causes" not in script


def test_the_timeout_message_says_how_to_wait_longer():
    ps1_message = re.search(r"did not finish within[\s\S]{0,1200}?bypass", PS1)
    sh_message = re.search(r"did not finish within[\s\S]{0,900}?to bypass", SH)
    assert ps1_message and "TRUSTA_XPU_CHECK_TIMEOUT" in ps1_message.group(0)
    assert ps1_message and "-XpuCheckTimeoutSec" in ps1_message.group(0)
    assert sh_message and "TRUSTA_XPU_CHECK_TIMEOUT" in sh_message.group(0)


def test_the_windows_message_names_the_driver_floor():
    # The same floor the launcher's gpu.INTEL_MIN_DRIVER and pyproject.toml record.
    assert "32.0.101.8801" in PS1


# --------------------------------------------------------------------------- the smoke test


@pytest.fixture
def xpu_smoke(monkeypatch):
    spec = importlib.util.spec_from_file_location("xpu_smoke_under_test", SMOKE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "_installed_driver_version", lambda: "32.0.101.8974")
    monkeypatch.setattr(module, "_bundled_runtime_version", lambda: "2026.1.0")
    return module


def _fake_torch() -> MagicMock:
    torch = MagicMock()
    torch.__version__ = "2.14.0+xpu"
    torch.xpu.is_available.return_value = True
    torch.xpu.device_count.return_value = 1
    torch.xpu.get_device_name.return_value = "Intel(R) Graphics"
    torch.nn.functional.mse_loss.return_value.item.return_value = 1.25
    return torch


def test_the_versions_are_printed_before_the_slow_part(xpu_smoke, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch())
    assert xpu_smoke.main() == 0
    lines = capsys.readouterr().out.splitlines()

    def at(fragment: str) -> int:
        return next(i for i, line in enumerate(lines) if fragment in line)

    # A run killed by its timeout never reaches the end, so what a reader needs to judge the
    # driver has to already be in the log by the time the slow step starts.
    assert at("installed Intel graphics driver: 32.0.101.8974") < at("training step: the first run")
    assert at("bundled Intel runtime") < at("training step: the first run")
    assert at("GEMM ok") < at("training step: the first run") < at("training step ok")
    assert lines[-1].endswith("XPU is usable")


def test_the_slow_step_says_it_is_expected_to_be_slow(xpu_smoke, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch())
    xpu_smoke.main()
    out = capsys.readouterr().out
    assert "compiles its kernels" in out and "several minutes" in out
