"""AppRun decides which apt packages to install before the launcher runs, so it cannot ask which card.

It installs the Intel compute runtime for an Intel GPU that the XPU build can drive, beside an NVIDIA
card or not, and never when told TRUSTA_ACCEL=cuda. These run the real functions out of AppRun in
bash with a PATH made only of stubs, so what the machine under test happens to have installed
(this VM has nvidia-smi) cannot change the answer. Linux only: they need bash and a POSIX PATH.
"""

import re
import shlex
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="runs AppRun's functions in bash")

APPRUN = Path(__file__).resolve().parents[1] / "linux" / "AppRun"


def _functions() -> str:
    """has_gpu_vendor, intel_gpu_is_xpu_class and intel_gpu_packages, as written in AppRun."""
    text = APPRUN.read_text(encoding="utf-8")
    found = []
    for name in ("has_gpu_vendor", "intel_gpu_is_xpu_class", "intel_gpu_packages"):
        match = re.search(rf"^{name}\(\) \{{\n.*?^\}}\n", text, re.MULTILINE | re.DOTALL)
        assert match, f"{name} is no longer a function of its own in AppRun"
        found.append(match.group(0))
    return "\n".join(found)


def _machine(tmp_path, *, nvidia=False, intel_vendor=True, lspci=None):
    """A PATH of stubs and a fake /sys/class/drm. lspci=None means it is not installed."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True)
    for tool in ("grep", "bash"):
        (bin_dir / tool).symlink_to(shutil.which(tool))

    def stub(name, body):
        path = bin_dir / name
        path.write_text(f"#!{shutil.which('bash')}\n{body}\n", encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IEXEC)

    if nvidia:
        stub("nvidia-smi", "exit 0")
    if lspci is not None:
        # printf is a builtin: the PATH here holds nothing but these stubs, so `cat` is not there
        stub("lspci", "printf '%s\\n' " + " ".join(shlex.quote(line) for line in lspci.split("\n")))
    drm = tmp_path / "drm"
    for index, vendor in enumerate(("0x8086",) if intel_vendor else ("0x1002",)):
        card = drm / f"card{index}" / "device"
        card.mkdir(parents=True)
        (card / "vendor").write_text(vendor + "\n", encoding="utf-8")
    return bin_dir, drm


def _wanted(tmp_path, accel=None, **machine):
    bin_dir, drm = _machine(tmp_path, **machine)
    script = (
        _functions()
        + '\napt_wanted() { echo "WANTED:$#"; }\nintel_gpu_packages\n'
    )
    env = {"PATH": str(bin_dir), "TRUSTA_DRM_DIR": str(drm)}
    if accel:
        env["TRUSTA_ACCEL"] = accel
    out = subprocess.run([shutil.which("bash"), "-c", script], env=env, capture_output=True,
                         text=True, check=True).stdout
    return out.strip()


ARC = "03:00.0 VGA compatible controller: Intel Corporation Battlemage G21 [Intel Arc B580]"
IRIS = "00:02.0 VGA compatible controller: Intel Corporation Alder Lake-P GT2 [Iris Xe Graphics]"
UHD = "00:02.0 VGA compatible controller: Intel Corporation CometLake-S GT2 [UHD Graphics 630]"
PLAIN = "00:02.0 VGA compatible controller: Intel Corporation Arrow Lake-P [Intel Graphics]"
NVIDIA_LINE = "01:00.0 VGA compatible controller: NVIDIA Corporation GB206 [GeForce RTX 5060 Ti]"


def test_an_intel_gpu_alone_gets_the_runtime(tmp_path):
    assert _wanted(tmp_path, lspci=ARC).startswith("WANTED:")


def test_an_intel_gpu_beside_nvidia_gets_the_runtime_when_xpu_can_use_it(tmp_path):
    # The change: this used to stop at nvidia-smi, and an Intel choice made afterwards failed.
    for name, line in (("arc", ARC), ("iris", IRIS), ("a newer part named neither", PLAIN)):
        got = _wanted(tmp_path / name, nvidia=True, lspci=NVIDIA_LINE + "\n" + line)
        assert got.startswith("WANTED:"), name


def test_a_pre_xe_intel_part_beside_nvidia_is_not_worth_a_password_prompt(tmp_path):
    assert _wanted(tmp_path, nvidia=True, lspci=NVIDIA_LINE + "\n" + UHD) == ""


def test_alone_even_a_pre_xe_part_gets_it_as_it_always_did(tmp_path):
    assert _wanted(tmp_path, lspci=UHD).startswith("WANTED:")


def test_without_lspci_beside_nvidia_it_cannot_tell_and_installs(tmp_path):
    assert _wanted(tmp_path, nvidia=True, lspci=None).startswith("WANTED:")


def test_telling_it_cuda_still_means_no(tmp_path):
    assert _wanted(tmp_path, accel="cuda", nvidia=True, lspci=ARC) == ""
    assert _wanted(tmp_path / "alone", accel="cuda", lspci=ARC) == ""


def test_telling_it_xpu_means_yes_whatever_it_finds(tmp_path):
    assert _wanted(tmp_path, accel="xpu", nvidia=True, intel_vendor=False, lspci=UHD).startswith(
        "WANTED:")


def test_no_intel_gpu_no_runtime(tmp_path):
    assert _wanted(tmp_path, nvidia=True, intel_vendor=False, lspci=NVIDIA_LINE) == ""
    assert _wanted(tmp_path / "amd", intel_vendor=False, lspci=None) == ""


def test_the_packages_asked_for_are_the_ones_the_xpu_build_needs(tmp_path):
    bin_dir, drm = _machine(tmp_path, lspci=ARC)
    script = _functions() + '\napt_wanted() { printf "%s\\n" "$@"; }\nintel_gpu_packages\n'
    out = subprocess.run([shutil.which("bash"), "-c", script],
                         env={"PATH": str(bin_dir), "TRUSTA_DRM_DIR": str(drm)},
                         capture_output=True, text=True, check=True).stdout.split()
    assert {"libze1", "libze-intel-gpu1", "intel-opencl-icd", "libze-dev"} <= set(out)
