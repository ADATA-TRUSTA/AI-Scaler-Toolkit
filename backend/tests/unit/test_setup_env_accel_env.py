"""Both setup scripts must honour TRUSTA_ACCEL, and say the same thing about a bad value.

setup_env.sh has read it since it was written; setup_env.ps1 took only an -Accel parameter, so
on Windows the variable was ignored without a word and a machine with an NVIDIA and an Intel
card always got CUDA. The scripts cannot import each other, so this reads them back.
"""

from pathlib import Path

import pytest

pytestmark = pytest.mark.inference

REPO_ROOT = Path(__file__).resolve().parents[2]
PS1 = (REPO_ROOT / "scripts" / "windows" / "setup_env.ps1").read_text(encoding="utf-8")
SH = (REPO_ROOT / "scripts" / "linux" / "setup_env.sh").read_text(encoding="utf-8")


def test_the_windows_script_reads_the_variable():
    assert "$env:TRUSTA_ACCEL" in PS1


def test_the_parameter_wins_over_the_variable():
    # The variable is consulted only while no -Accel was given.
    assert "if (-not $Accel -and $env:TRUSTA_ACCEL)" in PS1


def test_both_scripts_refuse_a_value_that_is_not_a_build():
    assert "unsupported accelerator" in PS1
    assert "unsupported accelerator" in SH
    assert '@("cuda", "xpu")' in PS1
