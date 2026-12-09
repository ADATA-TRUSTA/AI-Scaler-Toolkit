"""
scope=process finds the service's processes through its own cgroup when it has one.

The process tree loses a process whose parent exits first: the kernel hands it to the
nearest subreaper (systemd), and it drops out of children() while it still holds DRAM
and GPU memory. run_service.sh now starts the service in a `trusta-ast-backend-*.scope`,
and a cgroup keeps such a process whoever its parent is.

Only a cgroup of that name is trusted. Started any other way the service shares a scope
with whatever else launched there -- on the dev box, the desktop app's scope -- and
reading that would count every unrelated program in it.
"""

import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import psutil
import pytest

from service.utils.system_monitor import SystemMonitor

pytestmark = pytest.mark.inference

OWN_SCOPE = "/user.slice/user-1000.slice/user@1000.service/app.slice/trusta-ast-backend-42.scope"
SHARED_SCOPE = "/user.slice/user-1000.slice/user@1000.service/app.slice/app-com.example-9.scope"


@pytest.fixture
def monitor(monkeypatch: pytest.MonkeyPatch) -> SystemMonitor:
    """The singleton, with the cgroup switch restored afterwards."""
    instance = SystemMonitor()
    monkeypatch.setattr(instance, "_service_cgroup", None)
    return instance


def _hierarchy(root: Path, relative: str, procs: list[int]) -> Path:
    path = root / relative.lstrip("/")
    path.mkdir(parents=True)
    (path / "cgroup.procs").write_text("".join(f"{pid}\n" for pid in procs))
    return path


def test_the_unified_hierarchy_line_is_used() -> None:
    """Hybrid hosts list v1 controllers too; only the 0:: line is the v2 path."""
    content = f"12:memory:/user.slice\n0::{OWN_SCOPE}\n"
    assert SystemMonitor._parse_cgroup_v2_path(content) == OWN_SCOPE
    assert SystemMonitor._parse_cgroup_v2_path("12:memory:/user.slice\n") is None


def test_the_service_scope_is_trusted(monitor, tmp_path, monkeypatch) -> None:
    """The scope run_service.sh creates."""
    expected = _hierarchy(tmp_path, OWN_SCOPE, [1, 2])
    monkeypatch.setattr(SystemMonitor, "_CGROUP_ROOT", tmp_path)
    monkeypatch.setattr(SystemMonitor, "_own_cgroup_path", classmethod(lambda cls: OWN_SCOPE))
    monkeypatch.setattr(sys, "platform", "linux")

    assert monitor.enable_service_cgroup() == expected
    assert monitor.service_cgroup == expected


@pytest.mark.parametrize(
    "relative",
    [
        SHARED_SCOPE,  # started from a terminal or a desktop launcher
        "/system.slice/trusta-ast-backend.service/extra",  # the prefix, but not the leaf
        "/user.slice/trusta-ast-backend-42.slice",  # a slice holds other units
        "/",  # cgroup namespace root, as in a container
    ],
)
def test_any_other_cgroup_is_not(monitor, tmp_path, monkeypatch, relative) -> None:
    """Falling back to the tree is safe; counting a shared scope is not."""
    if relative != "/":
        _hierarchy(tmp_path, relative, [1, 2])
    monkeypatch.setattr(SystemMonitor, "_CGROUP_ROOT", tmp_path)
    monkeypatch.setattr(SystemMonitor, "_own_cgroup_path", classmethod(lambda cls: relative))
    monkeypatch.setattr(sys, "platform", "linux")

    assert monitor.enable_service_cgroup() is None
    assert monitor._service_cgroup_pids() == set()


def test_off_linux_there_is_no_cgroup(monitor, monkeypatch) -> None:
    """Windows keeps following the process tree."""
    monkeypatch.setattr(sys, "platform", "win32")
    assert monitor.enable_service_cgroup() is None


def test_pids_include_child_cgroups(monitor, tmp_path) -> None:
    """A sub-cgroup below the scope (delegation, or a runtime's own) still belongs to it."""
    scope = _hierarchy(tmp_path, OWN_SCOPE, [100, 101])
    _hierarchy(scope, "/worker", [200])
    monitor._service_cgroup = scope

    assert monitor._service_cgroup_pids() == {100, 101, 200}


def test_not_enabled_means_the_tree_only(monitor) -> None:
    """A training job inherits the cgroup but never opts in, so its own tree is reported."""
    assert monitor.service_cgroup is None
    assert monitor._service_cgroup_pids() == set()
    assert monitor.get_service_cgroup_memory() is None


def test_cgroup_memory_split(monitor, tmp_path) -> None:
    """memory.current plus the anon / file / shmem lines of memory.stat."""
    scope = _hierarchy(tmp_path, OWN_SCOPE, [1])
    (scope / "memory.current").write_text("3221225472\n")
    (scope / "memory.stat").write_text(
        "anon 1073741824\nfile 2147483648\nkernel 1048576\nshmem 536870912\n"
    )
    monitor._service_cgroup = scope

    assert monitor.get_service_cgroup_memory() == {
        "current": 3 * 1024**3,
        "anon": 1024**3,
        "file": 2 * 1024**3,
        "shmem": 512 * 1024**2,
    }


# --------------------------------------------------------------------------
# The case this exists for, on a real systemd scope
# --------------------------------------------------------------------------

# Runs inside a trusta-ast-backend scope. Starts a child that starts a grandchild and
# exits, so the grandchild is reparented away from this process, then reports whether
# the process tree and the cgroup each still see it.
_REPARENT_SCRIPT = textwrap.dedent(
    """
    import os, subprocess, sys, time
    import psutil
    from service.utils.system_monitor import SystemMonitor

    middle = subprocess.Popen(
        [sys.executable, "-c",
         "import subprocess, sys; "
         "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
         "print(p.pid, flush=True)"],
        stdout=subprocess.PIPE, text=True,
    )
    orphan = int(middle.stdout.readline())
    middle.wait()
    time.sleep(0.2)

    monitor = SystemMonitor()
    in_tree = orphan in {c.pid for c in psutil.Process().children(recursive=True)}
    cgroup = monitor.enable_service_cgroup()
    print("tree", in_tree, "cgroup", cgroup is not None,
          "counted", orphan in monitor._get_process_tree_pids(), flush=True)
    psutil.Process(orphan).kill()
    """
)


def _user_scope_available() -> bool:
    if not sys.platform.startswith("linux") or shutil.which("systemd-run") is None:
        return False
    probe = subprocess.run(
        ["systemd-run", "--user", "--scope", "--quiet", "--collect", "--", "true"],
        capture_output=True,
        timeout=30,
    )
    return probe.returncode == 0


@pytest.mark.skipif(not _user_scope_available(), reason="needs a systemd user manager")
def test_a_reparented_grandchild_is_still_counted() -> None:
    """The tree loses it; the scope keeps it."""
    unit = f"trusta-ast-backend-test-{os.getpid()}"
    result = subprocess.run(
        ["systemd-run", "--user", "--scope", "--quiet", "--collect", f"--unit={unit}", "--"]
        + [sys.executable, "-c", _REPARENT_SCRIPT],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=Path(__file__).resolve().parents[3],
    )
    assert result.returncode == 0, result.stderr
    # Premise: the tree really does lose it. Then: the cgroup does not.
    assert result.stdout.split() == ["tree", "False", "cgroup", "True", "counted", "True"]


def test_the_shared_scope_this_dev_box_runs_in_is_refused(monitor) -> None:
    """Whatever cgroup pytest itself runs in, it is not named as the service's."""
    if not sys.platform.startswith("linux"):
        pytest.skip("Linux cgroups")
    own = SystemMonitor._own_cgroup_path() or ""
    if SystemMonitor._SERVICE_SCOPE_PREFIX in own:
        pytest.skip("pytest is itself running inside a service scope")
    assert monitor.enable_service_cgroup() is None
    assert psutil.Process().pid in monitor._get_process_tree_pids()
