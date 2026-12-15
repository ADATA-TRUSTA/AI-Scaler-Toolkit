"""Figures that appear in more than one place must agree, or come from one place.

Each of these was once written out by hand in several files and drifted: the installer's
free-space question against the launcher's, the ComfyUI card's download sizes against the
choice screen's, the setup time on the progress page against the settings page. Where one
definition cannot be shared across languages (a PowerShell script), a test holds the copies
together instead.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

from launcher import accel, components, config

DEPLOY = Path(__file__).resolve().parents[1]
REPO = DEPLOY.parent


def test_installer_default_matches_the_launchers_windows_requirement():
    # The release build passes /DRequiredGB; this default is for a hand compile and must not
    # contradict it.
    text = (DEPLOY / "windows" / "installer.iss").read_text(encoding="utf-8")
    default = re.search(r"#define RequiredGB (\d+)", text)
    assert default and int(default.group(1)) == config.MIN_FREE_DISK_GB_WINDOWS


def test_installer_build_passes_the_launchers_requirement():
    text = (DEPLOY / "package" / "build_installer.py").read_text(encoding="utf-8")
    assert "/DRequiredGB={config.MIN_FREE_DISK_GB_WINDOWS}" in text


def test_strata_path_budget_matches_the_install_script():
    # install_strata.ps1 cannot import the launcher's config, so the number is held here.
    script = (REPO / "backend" / "scripts" / "windows" / "install_strata.ps1").read_text(
        encoding="utf-8")
    found = re.search(r"\$strataDir\.Length -gt (\d+)", script)
    assert found and int(found.group(1)) == config.STRATA_PATH_BUDGET


def test_comfyui_card_quotes_the_choice_screens_sizes():
    note = components.BY_ID["comfyui"].note
    assert f"{accel.DOWNLOAD_GB['cuda']} GB for NVIDIA" in note
    assert f"{accel.DOWNLOAD_GB['xpu']} GB for Intel" in note


def test_no_screen_keeps_its_own_setup_time():
    ui = DEPLOY / "launcher" / "ui"
    for page in ("progress.html", "settings.html"):
        assert "ten minutes" not in (ui / page).read_text(encoding="utf-8"), page


@pytest.mark.parametrize("raw, expected", [
    ("", 60.0), ("abc", 60.0), ("0", 60.0), ("-5", 60.0), ("120", 120.0), (" 90.5 ", 90.5),
])
def test_env_seconds_takes_only_a_positive_number(monkeypatch, raw, expected):
    monkeypatch.setenv("TRUSTA_TEST_WAIT", raw)
    assert config.env_seconds("TRUSTA_TEST_WAIT", 60.0) == expected


def test_env_seconds_without_the_variable_is_the_default(monkeypatch):
    monkeypatch.delenv("TRUSTA_TEST_WAIT", raising=False)
    assert config.env_seconds("TRUSTA_TEST_WAIT", 7.0) == 7.0


def test_timeout_overrides_are_read_when_the_module_loads():
    code = ("import os; os.environ['TRUSTA_STARTER_WAIT_SECONDS']='42';"
            "os.environ['TRUSTA_PREREQ_TIMEOUT_SECONDS']='43';"
            "os.environ['TRUSTA_COMPONENT_TIMEOUT_SECONDS']='44';"
            "from launcher import starter_model, remedy, components;"
            "print(starter_model._WAIT_LIMIT_SECONDS, remedy._TIMEOUT, components._INSTALL_TIMEOUT)")
    out = subprocess.run([sys.executable, "-c", code], cwd=DEPLOY, capture_output=True,
                         text=True, timeout=60)
    assert out.stdout.split() == ["42.0", "43.0", "44.0"], out.stderr


def test_windows_env_setup_installs_from_the_lock_without_rechecking_it():
    # A plain `uv sync` re-checks the lock and downloads the Linux-only vLLM wheels (pinned as
    # direct URLs) to read their metadata: about 3 GB a CUDA install on Windows never uses.
    script = (REPO / "backend" / "scripts" / "windows" / "setup_env.ps1").read_text(
        encoding="utf-8")
    assert re.search(r"^uv sync --frozen --extra \$Accel", script, re.M)
