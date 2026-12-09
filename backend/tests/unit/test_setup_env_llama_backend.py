"""Both setup scripts pick llama.cpp's backend from the torch accelerator, not from nvidia-smi.

Every engine takes only the cards of the environment the backend is deployed with
(service/inference/gpu_selection.py). An XPU install on a machine that also has an RTX used to
get the CUDA llama-server, because the auto choice asked nvidia-smi alone; that build lists no
Intel card, so llama_server had nothing to run on. The Linux rule is run for real; the Windows
one is read back, as test_setup_env_accel_env.py does, since PowerShell is not on every host.
"""

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.inference

REPO_ROOT = Path(__file__).resolve().parents[2]
PS1 = (REPO_ROOT / "scripts" / "windows" / "setup_env.ps1").read_text(encoding="utf-8")
SH = (REPO_ROOT / "scripts" / "linux" / "setup_env.sh").read_text(encoding="utf-8")


def _sh_function(name: str) -> str:
    match = re.search(rf"^{name}\(\) \{{\n.*?^\}}\n", SH, re.S | re.M)
    assert match, f"{name} not found in setup_env.sh"
    return match.group(0)


def _resolve(accel: str, override: str | None = None) -> str:
    env = {"PATH": "/usr/bin:/bin", "ACCEL": accel}
    if override is not None:
        env["TRUSTA_LLAMA_BACKEND"] = override
    script = 'die() { echo "DIE: $*"; exit 3; }\n' + _sh_function("resolve_llama_backend")
    script += "resolve_llama_backend\n"
    bash = shutil.which("bash")
    assert bash
    result = subprocess.run(
        [bash, "-c", script], env=env, capture_output=True, text=True, check=False, timeout=30
    )
    return result.stdout.strip()


linux_bash = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None, reason="needs a POSIX bash"
)


@linux_bash
@pytest.mark.parametrize(("accel", "backend"), [("cuda", "cuda"), ("xpu", "vulkan")])
def test_linux_auto_follows_the_accelerator(accel, backend):
    assert _resolve(accel) == backend
    assert _resolve(accel, "auto") == backend


@linux_bash
def test_linux_an_explicit_backend_still_wins():
    assert _resolve("xpu", "cuda") == "cuda"
    assert _resolve("cuda", "cpu") == "cpu"
    assert _resolve("cuda", "rocm").startswith("DIE: unsupported TRUSTA_LLAMA_BACKEND")


def test_linux_auto_no_longer_asks_nvidia_smi():
    code = [
        line
        for line in _sh_function("resolve_llama_backend").splitlines()
        if not line.strip().startswith("#")
    ]
    assert not any("nvidia-smi" in line for line in code)


def test_windows_auto_follows_the_accelerator():
    block = PS1.split('if ($LlamaBackendResolved -eq "auto") {', 1)[1].split("\n}\n", 1)[0]
    assert 'if ($Accel -eq "xpu")' in block
    assert '$script:LlamaBackendResolved = "vulkan"' in block
    code = [line for line in block.splitlines() if not line.strip().startswith("#")]
    assert not any("nvidia-smi" in line for line in code)


def test_the_auto_choice_is_made_after_the_accelerator_is_known():
    # The rule reads ACCEL / $Accel, so it must run once they are settled.
    assert SH.index('ACCEL="${TRUSTA_ACCEL:-$(detect_accel)}"') < SH.index(
        'LLAMA_BACKEND="$(resolve_llama_backend)"'
    )
    assert PS1.index("if (-not $Accel) {") < PS1.index('if ($LlamaBackendResolved -eq "auto")')


def test_both_scripts_replace_their_own_build_of_the_other_backend():
    # A machine set up for CUDA before keeps its CUDA llama on a re-run for XPU otherwise, and
    # verification then stops the run.
    assert "llama_compute_backend" in SH and "TRUSTA_ACCEL=$ACCEL wants $LLAMA_BACKEND" in SH
    assert "Get-LlamaComputeBackend" in PS1 and "-Accel $Accel wants $LlamaBackendResolved" in PS1
