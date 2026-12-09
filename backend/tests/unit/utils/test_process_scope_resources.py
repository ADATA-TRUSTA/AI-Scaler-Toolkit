"""
/system/resources?scope=process reports what this service's own process tree holds.

DRAM for the tree used to be the sum of each process's RSS. Pages shared between
processes -- the CUDA libraries every vLLM worker maps, a GGUF that llama-server and
Strata both map, pinned shmem buffers -- were then counted once per process, so the
more processes the service ran, the more it overstated itself. The sum is now PSS,
which splits each shared page between the processes that map it.
"""

import asyncio
import subprocess
import sys
import textwrap

import psutil
import pytest

import service.app as app_module
from service.utils import system_monitor as sm

pytestmark = pytest.mark.inference

# /proc/<pid>/smaps_rollup, trimmed, from a Linux 7.0 host.
SMAPS_ROLLUP = """\
64bab872f000-7ffc14a34000 ---p 00000000 00:00 0                          [rollup]
Rss:                1892 kB
Pss:                 151 kB
Pss_Dirty:           104 kB
Pss_Anon:            104 kB
Pss_File:             47 kB
Pss_Shmem:             0 kB
Shared_Clean:       1752 kB
"""

SHARED_MB = 256
FORKED_CHILDREN = 3

# Maps SHARED_MB of shared anonymous memory, touches every page, then forks children
# that keep the same mapping. Every process's RSS includes all of it; PSS splits it.
# Each child reads every page once: fork does not copy page-table entries for a shared
# mapping, so a page counts in a child's RSS only after the child faults it in.
_SHARED_TREE_SCRIPT = textwrap.dedent(
    f"""
    import mmap, os, sys, time
    size = {SHARED_MB} * 1024 * 1024
    buf = mmap.mmap(-1, size, flags=mmap.MAP_SHARED | mmap.MAP_ANONYMOUS)
    for offset in range(0, size, mmap.PAGESIZE):
        buf[offset] = 1
    ready_r, ready_w = os.pipe()
    for _ in range({FORKED_CHILDREN}):
        if os.fork() == 0:
            sum(buf[offset] for offset in range(0, size, mmap.PAGESIZE))
            os.write(ready_w, b"x")
            time.sleep(60)
            os._exit(0)
    for _ in range({FORKED_CHILDREN}):
        os.read(ready_r, 1)
    print("ready", flush=True)
    time.sleep(60)
    """
)


def test_pss_is_read_from_smaps_rollup():
    """The Pss line, not Rss or one of the Pss_* breakdown lines, converted from kB."""
    assert sm.SystemMonitor._parse_smaps_rollup_pss_bytes(SMAPS_ROLLUP) == 151 * 1024


def test_a_rollup_without_pss_yields_none():
    """No Pss line means the caller must fall back to RSS, not report zero."""
    assert sm.SystemMonitor._parse_smaps_rollup_pss_bytes("Rss:  1892 kB\n") is None


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs /proc smaps_rollup")
def test_shared_pages_in_the_tree_are_counted_once():
    """Four processes sharing 256 MB must add about 256 MB, not about 1 GB."""
    monitor = sm.SystemMonitor()
    before = monitor._get_process_tree_memory_bytes()

    proc = subprocess.Popen(
        [sys.executable, "-c", _SHARED_TREE_SCRIPT], stdout=subprocess.PIPE, text=True
    )
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == "ready"
        after = monitor._get_process_tree_memory_bytes()

        tree = [psutil.Process(proc.pid), *psutil.Process(proc.pid).children()]
        rss_sum = sum(p.memory_info().rss for p in tree)
    finally:
        for child in psutil.Process(proc.pid).children():
            child.kill()
        proc.kill()
        proc.wait()

    shared = SHARED_MB * 1024 * 1024
    # The old RSS sum: the premise of this test, that the mapping really is shared
    # across all four processes and each one's RSS carries all of it.
    assert rss_sum > (FORKED_CHILDREN + 1) * shared * 0.9
    # PSS: the shared region once, plus a few interpreters' private pages.
    grown = after - before
    assert shared * 0.9 < grown < shared * 1.5, f"tree grew by {grown / 2**20:.0f} MB"


def test_scope_process_asks_both_probes_for_the_process_tree(monkeypatch):
    """scope=process must reach DRAM and GPU; the default must stay machine-wide."""
    seen: dict[str, list[bool]] = {"cpu": [], "gpu": []}

    def cpu(mode, force_by_process=False):
        seen["cpu"].append(force_by_process)
        return {}

    def gpu(mode, force_by_process=False):
        seen["gpu"].append(force_by_process)
        return {"available": False, "gpus": []}

    monkeypatch.setattr(app_module.system_monitor, "get_cpu_resource", cpu)
    monkeypatch.setattr(app_module.system_monitor, "get_gpu_resource", gpu)
    monkeypatch.setattr(
        app_module.system_monitor,
        "get_disk_resource",
        lambda path, calc_size, mode: {"mounts": []},
    )

    default = asyncio.run(app_module.get_system_resources(mode="usage"))
    scoped = asyncio.run(app_module.get_system_resources(mode="usage", scope="process"))

    assert seen == {"cpu": [False, True], "gpu": [False, True]}
    assert (default.scope, scoped.scope) == ("system", "process")


def test_an_unknown_scope_is_refused():
    """A typo must not silently fall back to the machine-wide numbers."""
    with pytest.raises(app_module.HTTPException) as refusal:
        asyncio.run(app_module.get_system_resources(mode="usage", scope="proc"))
    assert refusal.value.status_code == 400
