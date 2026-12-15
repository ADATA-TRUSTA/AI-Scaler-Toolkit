"""setup_env.sh repairs the unversioned CUDA library links a wheel upgrade leaves dangling.

complete_wheel_toolkit links ``libX.so`` to ``libX.so.<version>`` inside the venv's CUDA wheel.
When a wheel moves from 13.0 to 13.2 the old versioned file is deleted and the old link now
points at nothing. ``[[ -e ]]`` is false for such a link, so a plain ``ln -s`` ran, failed with
"File exists" (swallowed by ``|| true``) and the link stayed dangling: libnvrtc-builtins.so then
resolved to a file that no longer existed. The function is run for real, on a fake toolkit.
"""

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.inference

REPO_ROOT = Path(__file__).resolve().parents[2]
SH = (REPO_ROOT / "scripts" / "linux" / "setup_env.sh").read_text(encoding="utf-8")

posix_bash = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None, reason="needs a POSIX bash and symlinks"
)


def _function(name: str) -> str:
    match = re.search(rf"^{name}\(\) \{{\n.*?^\}}\n", SH, re.S | re.M)
    assert match, f"{name} not found in setup_env.sh"
    return match.group(0)


def _complete(root: Path) -> None:
    script = _function("find_cuda_driver") + _function("complete_wheel_toolkit")
    script += f'complete_wheel_toolkit "{root}"\n'
    subprocess.run(
        [shutil.which("bash"), "-c", script],
        env={"PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )


@posix_bash
def test_a_link_to_a_removed_version_is_replaced(tmp_path):
    lib = tmp_path / "lib"
    lib.mkdir()
    (lib / "libnvrtc-builtins.so.13.0.88").write_text("")
    (lib / "libnvrtc-builtins.so").symlink_to("libnvrtc-builtins.so.13.0.88")
    (lib / "libnvrtc-builtins.so.13.0.88").unlink()  # the upgrade removes the old file
    (lib / "libnvrtc-builtins.so.13.2.86").write_text("")

    _complete(tmp_path)

    link = lib / "libnvrtc-builtins.so"
    assert link.exists(), "the link still points at the removed 13.0 file"
    assert link.resolve().name == "libnvrtc-builtins.so.13.2.86"


@posix_bash
def test_a_missing_link_is_still_created_and_a_good_one_left_alone(tmp_path):
    lib = tmp_path / "lib"
    lib.mkdir()
    (lib / "libfoo.so.1.2").write_text("")
    (lib / "libbar.so.3").write_text("")
    (lib / "libbar.so").symlink_to("libbar.so.3")

    _complete(tmp_path)

    assert (lib / "libfoo.so").resolve().name == "libfoo.so.1.2"
    assert (lib / "libbar.so").readlink() == Path("libbar.so.3")
    assert (tmp_path / "lib64").is_symlink()
