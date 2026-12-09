"""
GPU memory for scope=process on adapters NVML does not cover: Intel XPU and Windows DXGI.

These used to ignore the scope entirely and report the whole device (total minus free),
so another program's usage of the card was counted against this service. Linux now reads
the tree's DRM fdinfo (Documentation/gpu/drm-usage-stats), Windows the per-process "GPU
Process Memory" PDH counters -- the same source as Task Manager's per-process column.

This dev box has no Intel GPU, so the fdinfo samples below are built from the kernel's
documented format rather than captured; the format is what the parser is checked against.
"""

import os
import sys
import types

import pytest

from service.utils.system_monitor import SystemMonitor

pytestmark = pytest.mark.inference

MIB = 1024**2
GIB = 1024**3

# xe on a discrete Arc, the shape of the example in the kernel's xe-drm-usage-stats doc.
XE_DISCRETE = """\
pos:\t0
flags:\t02100002
drm-driver:\txe
drm-client-id:\t3
drm-pdev:\t0000:03:00.0
drm-total-system:\t0
drm-shared-system:\t0
drm-active-system:\t0
drm-resident-system:\t4096 KiB
drm-total-gtt:\t192 KiB
drm-resident-gtt:\t192 KiB
drm-total-vram0:\t23992 KiB
drm-shared-vram0:\t16 MiB
drm-resident-vram0:\t2048 MiB
drm-total-stolen:\t0
drm-resident-stolen:\t0
"""

# xe on an iGPU: no vram region, every buffer is system RAM the GPU holds.
XE_INTEGRATED = """\
drm-driver:\txe
drm-client-id:\t7
drm-pdev:\t0000:00:02.0
drm-total-system:\t600 MiB
drm-resident-system:\t512 MiB
drm-resident-gtt:\t256 MiB
drm-resident-stolen:\t8 MiB
"""

# i915 on DG2: local0 is the card's memory; stolen-local0 is display, not the client's.
I915_DISCRETE = """\
drm-driver:\ti915
drm-client-id:\t11
drm-pdev:\t0000:03:00.0
drm-resident-system0:\t100 MiB
drm-resident-local0:\t1024 MiB
drm-resident-stolen-local0:\t64 MiB
"""

# A kernel that lists the DRM client but publishes no memory stats for it.
XE_NO_MEMORY_STATS = """\
drm-driver:\txe
drm-client-id:\t9
drm-pdev:\t0000:00:02.0
drm-engine-rcs:\t123456 ns
"""


@pytest.fixture
def monitor() -> SystemMonitor:
    """The process-wide monitor singleton."""
    return SystemMonitor()


# --------------------------------------------------------------------------
# Linux: DRM fdinfo
# --------------------------------------------------------------------------


def test_discrete_counts_only_the_cards_own_memory() -> None:
    """vram0 resident only, matching what NVML reports for an NVIDIA card."""
    client = SystemMonitor._parse_drm_fdinfo(XE_DISCRETE)
    assert client is not None
    assert client["pdev"] == "0000:03:00.0"
    assert SystemMonitor._drm_client_used_bytes(client) == 2048 * MIB


def test_integrated_counts_every_region() -> None:
    """On an iGPU the GPU's memory is system RAM, so system, gtt and stolen all count."""
    client = SystemMonitor._parse_drm_fdinfo(XE_INTEGRATED)
    assert client is not None
    assert SystemMonitor._drm_client_used_bytes(client) == (512 + 256 + 8) * MIB


def test_i915_local_memory_excludes_stolen_local() -> None:
    """stolen-local0 starts with "stolen", so it must not match as a vram region."""
    client = SystemMonitor._parse_drm_fdinfo(I915_DISCRETE)
    assert client is not None
    assert SystemMonitor._drm_client_used_bytes(client) == 1024 * MIB


def test_total_is_the_fallback_when_no_resident_is_published() -> None:
    """Older drivers publish only drm-total-*; that beats reporting nothing."""
    client = SystemMonitor._parse_drm_fdinfo(
        "drm-driver: xe\ndrm-pdev: 0000:00:02.0\ndrm-total-system: 300 MiB\n"
    )
    assert client is not None
    assert SystemMonitor._drm_client_used_bytes(client) == 300 * MIB


def test_a_client_without_memory_stats_is_unknown_not_zero() -> None:
    """None tells the caller the kernel could not say; zero would claim an idle card."""
    client = SystemMonitor._parse_drm_fdinfo(XE_NO_MEMORY_STATS)
    assert client is not None
    assert SystemMonitor._drm_client_used_bytes(client) is None
    assert SystemMonitor._sum_drm_fdinfos([XE_NO_MEMORY_STATS]) == {"0000:00:02.0": None}


def test_a_non_drm_fd_is_ignored() -> None:
    """A regular file's fdinfo has no drm-driver key."""
    assert SystemMonitor._parse_drm_fdinfo("pos:\t0\nflags:\t0100002\nmnt_id:\t29\n") is None


def test_a_shared_client_is_counted_once() -> None:
    """A fd inherited across fork or dup'd keeps its drm-client-id; count the client once."""
    other_client = XE_DISCRETE.replace("drm-client-id:\t3", "drm-client-id:\t4")
    usage = SystemMonitor._sum_drm_fdinfos([XE_DISCRETE, XE_DISCRETE, other_client])
    assert usage == {"0000:03:00.0": 2 * 2048 * MIB}


def test_known_usage_wins_over_an_unknown_client_on_the_same_card() -> None:
    """One client without stats must not erase another client's measured bytes."""
    with_stats = XE_INTEGRATED
    without = XE_NO_MEMORY_STATS
    assert SystemMonitor._sum_drm_fdinfos([with_stats, without]) == {
        "0000:00:02.0": (512 + 256 + 8) * MIB
    }
    assert SystemMonitor._sum_drm_fdinfos([without, with_stats]) == {
        "0000:00:02.0": (512 + 256 + 8) * MIB
    }


# --------------------------------------------------------------------------
# Linux: which card a torch.xpu device is
# --------------------------------------------------------------------------


def _intel_card(
    drm: "os.PathLike[str]", pci: "os.PathLike[str]", n: int, pdev: str, vram_bytes: int = 0
) -> None:
    """A DRM card whose device link resolves to a PCI directory, as in real sysfs."""
    from pathlib import Path

    device = Path(pci) / pdev
    device.mkdir(parents=True)
    (device / "vendor").write_text("0x8086\n")
    if vram_bytes:
        (device / "tile0").mkdir()
        (device / "tile0" / "physical_vram_size_bytes").write_text(f"{vram_bytes}\n")
    card = Path(drm) / f"card{n}"
    card.mkdir(parents=True)
    (card / "device").symlink_to(device)


def test_the_only_intel_card_is_the_xpu_device(monitor, tmp_path, monkeypatch) -> None:
    """With one Intel card there is nothing to choose between."""
    _intel_card(tmp_path / "drm", tmp_path / "pci", 0, "0000:00:02.0")
    monkeypatch.setattr(SystemMonitor, "_DRM_ROOT", tmp_path / "drm")
    assert monitor._match_linux_xpu_pdev(is_integrated=False) == "0000:00:02.0"


def test_an_igpu_next_to_an_arc_is_told_apart_by_kind(monitor, tmp_path, monkeypatch) -> None:
    """Both are 0x8086; whether the card has its own memory decides."""
    _intel_card(tmp_path / "drm", tmp_path / "pci", 0, "0000:00:02.0")
    _intel_card(tmp_path / "drm", tmp_path / "pci", 1, "0000:03:00.0", vram_bytes=16 * GIB)
    monkeypatch.setattr(SystemMonitor, "_DRM_ROOT", tmp_path / "drm")
    assert monitor._match_linux_xpu_pdev(is_integrated=True) == "0000:00:02.0"
    assert monitor._match_linux_xpu_pdev(is_integrated=False) == "0000:03:00.0"


def test_two_arcs_are_ambiguous_and_abstain(monitor, tmp_path, monkeypatch) -> None:
    """Guessing would put one card's usage on the other; report unknown instead."""
    _intel_card(tmp_path / "drm", tmp_path / "pci", 0, "0000:03:00.0", vram_bytes=16 * GIB)
    _intel_card(tmp_path / "drm", tmp_path / "pci", 1, "0000:04:00.0", vram_bytes=16 * GIB)
    monkeypatch.setattr(SystemMonitor, "_DRM_ROOT", tmp_path / "drm")
    monkeypatch.setattr(os, "name", "posix")
    assert monitor._match_linux_xpu_pdev(is_integrated=False) is None
    assert monitor._process_gpu_used_bytes(False, {"0000:03:00.0": GIB}, None) is None


def test_a_card_the_tree_never_opened_reads_zero(monitor, tmp_path, monkeypatch) -> None:
    """No fd on the card means the tree holds nothing there -- a real zero."""
    _intel_card(tmp_path / "drm", tmp_path / "pci", 0, "0000:00:02.0")
    monkeypatch.setattr(SystemMonitor, "_DRM_ROOT", tmp_path / "drm")
    monkeypatch.setattr(os, "name", "posix")
    assert monitor._process_gpu_used_bytes(True, {}, None) == 0


# --------------------------------------------------------------------------
# Windows: GPU Process Memory PDH counters
# --------------------------------------------------------------------------

LUID_IGPU = "luid_0x00000000_0x0000d1f5"
LUID_DGPU = "luid_0x00000000_0x0000e2a0"


def test_windows_rows_are_summed_per_adapter_for_the_tree_only() -> None:
    """Rows of processes outside the tree are dropped; the rest are grouped by LUID."""
    dedicated = [
        (f"pid_100_{LUID_DGPU}_phys_0", 3.0 * GIB),
        (f"pid_200_{LUID_DGPU}_phys_0", 5.0 * GIB),  # not ours
        (f"pid_101_{LUID_IGPU}_phys_0", 0.0),
    ]
    shared = [
        (f"pid_100_{LUID_DGPU}_phys_0", 0.25 * GIB),
        (f"pid_101_{LUID_IGPU}_phys_0", 1.5 * GIB),
        (f"pid_200_{LUID_IGPU}_phys_0", 9.0 * GIB),  # not ours
    ]
    usage = SystemMonitor._parse_windows_process_gpu_memory(dedicated, shared, {100, 101})
    assert usage == {
        LUID_DGPU: {"dedicated": 3 * GIB, "shared": GIB // 4},
        LUID_IGPU: {"dedicated": 0, "shared": 3 * GIB // 2},
    }


def test_windows_discrete_counts_dedicated_and_igpu_counts_both(monitor, monkeypatch) -> None:
    """Same rule as Linux: a discrete card's own memory only; an iGPU's shared RAM too."""
    monkeypatch.setattr(os, "name", "nt")
    usage = {
        LUID_DGPU: {"dedicated": 3 * GIB, "shared": GIB},
        LUID_IGPU: {"dedicated": 0, "shared": 2 * GIB},
    }
    assert monitor._process_gpu_used_bytes(False, None, usage, LUID_DGPU) == 3 * GIB
    assert monitor._process_gpu_used_bytes(True, None, usage, LUID_IGPU) == 2 * GIB
    # Counters readable, nothing of ours on this adapter: a real zero.
    assert monitor._process_gpu_used_bytes(False, None, usage, "luid_0x0_0x1") == 0
    # Counters unreadable: unknown.
    assert monitor._process_gpu_used_bytes(False, None, None, LUID_DGPU) is None


# --------------------------------------------------------------------------
# End to end through get_gpu_resource
# --------------------------------------------------------------------------


def _fake_torch_with_one_xpu(free_bytes: int, total_bytes: int) -> types.ModuleType:
    """A torch module whose xpu backend reports one device-wide figure."""
    xpu = types.SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        get_device_name=lambda i: "Intel(R) Arc(TM) B580 Graphics",
        mem_get_info=lambda i: (free_bytes, total_bytes),
        memory_allocated=lambda i: 0,
        memory_reserved=lambda i: 0,
    )
    torch = types.ModuleType("torch")
    torch.xpu = xpu  # type: ignore[attr-defined]
    return torch


@pytest.mark.skipif(sys.platform == "win32", reason="drives the Linux fdinfo branch")
def test_scope_process_replaces_the_device_wide_xpu_figure(monitor, tmp_path, monkeypatch) -> None:
    """
    The card has 10 GiB in use, 2 GiB of it ours. System scope reports 10, process
    scope must report 2 -- before this change both reported 10.
    """
    total = 12 * GIB
    _intel_card(tmp_path / "drm", tmp_path / "pci", 0, "0000:03:00.0", vram_bytes=total)
    monkeypatch.setattr(SystemMonitor, "_DRM_ROOT", tmp_path / "drm")
    monkeypatch.setitem(sys.modules, "torch", _fake_torch_with_one_xpu(2 * GIB, total))
    monkeypatch.setitem(sys.modules, "pynvml", None)  # no NVIDIA here

    def no_nvidia_smi(*args: object, **kwargs: object) -> str:
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr("service.utils.system_monitor.subprocess.check_output", no_nvidia_smi)
    monkeypatch.setattr(
        SystemMonitor,
        "_get_linux_process_drm_memory_by_pdev",
        lambda self, pids: {"0000:03:00.0": 2 * GIB},
    )

    system = monitor.get_gpu_resource("usage").gpus
    process = monitor.get_gpu_resource("usage", force_by_process=True).gpus

    assert [g.used_gb for g in system] == [10.0]
    assert [(g.used_gb, g.free_gb, g.percent) for g in process] == [(2.0, 10.0, 16.7)]


@pytest.mark.skipif(sys.platform == "win32", reason="drives the Linux fdinfo branch")
def test_scope_process_reports_unknown_rather_than_the_whole_card(
    monitor, tmp_path, monkeypatch
) -> None:
    """When the kernel has no stats, the device-wide figure must not leak through."""
    total = 12 * GIB
    _intel_card(tmp_path / "drm", tmp_path / "pci", 0, "0000:03:00.0", vram_bytes=total)
    monkeypatch.setattr(SystemMonitor, "_DRM_ROOT", tmp_path / "drm")
    monkeypatch.setitem(sys.modules, "torch", _fake_torch_with_one_xpu(2 * GIB, total))
    monkeypatch.setitem(sys.modules, "pynvml", None)

    def no_nvidia_smi(*args: object, **kwargs: object) -> str:
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr("service.utils.system_monitor.subprocess.check_output", no_nvidia_smi)
    monkeypatch.setattr(
        SystemMonitor,
        "_get_linux_process_drm_memory_by_pdev",
        lambda self, pids: {"0000:03:00.0": None},
    )

    (gpu,) = monitor.get_gpu_resource("usage", force_by_process=True).gpus
    assert (gpu.used_gb, gpu.free_gb, gpu.percent) == (None, None, None)
    assert gpu.total_gb == 12.0


# --------------------------------------------------------------------------
# NVIDIA under WDDM (every GeForce on Windows): NVML has no per-process memory
# --------------------------------------------------------------------------

NVIDIA_NAME = "NVIDIA GeForce RTX 5060 Ti"
LUID_NVIDIA = "luid_0x00000000_0x0000c3d0"


def _fake_pynvml(used_by_us: int | None, total: int = 16 * GIB) -> types.ModuleType:
    """One NVIDIA card; this process is listed with ``used_by_us`` (None: WDDM's "N/A")."""
    mod = types.ModuleType("pynvml")
    proc = types.SimpleNamespace(pid=os.getpid(), usedGpuMemory=used_by_us)
    mod.nvmlInit = lambda: None  # type: ignore[attr-defined]
    mod.nvmlShutdown = lambda: None  # type: ignore[attr-defined]
    mod.nvmlDeviceGetCount = lambda: 1  # type: ignore[attr-defined]
    mod.nvmlDeviceGetHandleByIndex = lambda i: i  # type: ignore[attr-defined]
    mod.nvmlDeviceGetUUID = lambda h: "GPU-test"  # type: ignore[attr-defined]
    mod.nvmlDeviceGetName = lambda h: NVIDIA_NAME  # type: ignore[attr-defined]
    mod.nvmlDeviceGetMemoryInfo = lambda h: types.SimpleNamespace(  # type: ignore[attr-defined]
        total=total, used=9 * GIB, free=total - 9 * GIB
    )
    mod.nvmlDeviceGetTemperature = lambda h, sensor: 50  # type: ignore[attr-defined]
    mod.nvmlDeviceGetUtilizationRates = lambda h: types.SimpleNamespace(gpu=10)  # type: ignore[attr-defined]
    mod.nvmlDeviceGetComputeRunningProcesses = lambda h: [proc]  # type: ignore[attr-defined]
    mod.nvmlDeviceGetGraphicsRunningProcesses = lambda h: []  # type: ignore[attr-defined]
    return mod


@pytest.fixture
def nvidia_only(monitor, monkeypatch, tmp_path):
    """No torch device of any kind, so only the NVML branch reports."""
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    # Nor an Intel or AMD card in DRM sysfs, which Linux lists when torch.xpu cannot.
    monkeypatch.setattr(SystemMonitor, "_DRM_ROOT", tmp_path / "no-drm")
    monkeypatch.setattr(
        SystemMonitor, "_get_torch_cuda_process_memory_map", lambda self, u=None: {}
    )
    return monitor


def test_adapter_luid_is_found_by_vendor_and_name() -> None:
    """One match answers; none, or two identical cards, abstain."""
    one = [{"name": NVIDIA_NAME, "vendor_id": 0x10DE, "luid": LUID_NVIDIA}]
    assert SystemMonitor._windows_adapter_luid(one, NVIDIA_NAME, 0x10DE) == LUID_NVIDIA
    assert SystemMonitor._windows_adapter_luid(one, NVIDIA_NAME, 0x8086) is None
    two = one + [{"name": NVIDIA_NAME, "vendor_id": 0x10DE, "luid": "luid_0x0_0x1"}]
    assert SystemMonitor._windows_adapter_luid(two, NVIDIA_NAME, 0x10DE) is None


def test_wddm_without_pdh_reports_unknown_not_zero(nvidia_only, monkeypatch) -> None:
    """The bug: pynvml's None used to make the sum fail and the card read 0 GB."""
    monkeypatch.setitem(sys.modules, "pynvml", _fake_pynvml(None))
    monkeypatch.setattr(os, "name", "posix")

    (gpu,) = nvidia_only.get_gpu_resource("usage", force_by_process=True).gpus

    assert gpu.name == NVIDIA_NAME  # NVML still answered; it did not fall through
    assert (gpu.used_gb, gpu.free_gb, gpu.percent) == (None, None, None)


def test_a_known_nvml_figure_is_still_used(nvidia_only, monkeypatch) -> None:
    """Linux, or a TCC card on Windows: NVML's per-process number stands."""
    monkeypatch.setitem(sys.modules, "pynvml", _fake_pynvml(3 * GIB))
    monkeypatch.setattr(os, "name", "posix")

    (gpu,) = nvidia_only.get_gpu_resource("usage", force_by_process=True).gpus

    assert gpu.used_gb == 3.0


def test_windows_takes_the_pdh_figure_for_a_wddm_card(nvidia_only, monkeypatch) -> None:
    """Task Manager's per-process counters have what NVML cannot give under WDDM."""
    monkeypatch.setitem(sys.modules, "pynvml", _fake_pynvml(None))
    monkeypatch.setattr(os, "name", "nt")
    monkeypatch.setattr(
        SystemMonitor,
        "_get_windows_dxgi_adapters",
        lambda self: [{"name": NVIDIA_NAME, "vendor_id": 0x10DE, "luid": LUID_NVIDIA}],
    )
    monkeypatch.setattr(
        SystemMonitor,
        "_get_windows_process_gpu_memory_by_luid",
        lambda self, pids: {LUID_NVIDIA: {"dedicated": 5 * GIB, "shared": GIB}},
    )

    (gpu,) = nvidia_only.get_gpu_resource("usage", force_by_process=True).gpus

    # Dedicated only: a discrete card's own memory, as on Linux.
    assert (gpu.used_gb, gpu.free_gb) == (5.0, 11.0)


def test_windows_tcc_card_falls_back_to_nvml(nvidia_only, monkeypatch) -> None:
    """A TCC card is no DXGI adapter, so there is no LUID; NVML's figure answers."""
    monkeypatch.setitem(sys.modules, "pynvml", _fake_pynvml(4 * GIB))
    monkeypatch.setattr(os, "name", "nt")
    monkeypatch.setattr(SystemMonitor, "_get_windows_dxgi_adapters", lambda self: [])
    monkeypatch.setattr(
        SystemMonitor, "_get_windows_process_gpu_memory_by_luid", lambda self, pids: {}
    )

    (gpu,) = nvidia_only.get_gpu_resource("usage", force_by_process=True).gpus

    assert gpu.used_gb == 4.0
