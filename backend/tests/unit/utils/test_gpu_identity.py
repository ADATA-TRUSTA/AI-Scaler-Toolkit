"""
Each /system/resources GPU says which runtime numbers it and how (backend, backend_index).

gpu_indexes is translated through these, so they have to be right on a machine with two
vendors: NVML's index for NVIDIA, torch.xpu's for Intel, and nothing for a card only the OS
knows, which Linux now lists from DRM sysfs when torch.xpu cannot see it.
"""

import sys
import types
from pathlib import Path

import pytest

from service.utils.system_monitor import SystemMonitor

pytestmark = pytest.mark.inference

GIB = 1024**3


def _card(drm: Path, pci: Path, n: int, vendor: str, pdev: str, vram_bytes: int = 0) -> None:
    device = pci / pdev
    device.mkdir(parents=True)
    (device / "vendor").write_text(vendor + "\n")
    if vram_bytes:
        (device / "lmem_total_bytes").write_text(f"{vram_bytes}\n")
    card = drm / f"card{n}"
    card.mkdir(parents=True)
    (card / "device").symlink_to(device)
    # A connector shares the card's device and must not be listed twice.
    (drm / f"card{n}-DP-1").mkdir()
    (drm / f"card{n}-DP-1" / "device").symlink_to(device)


def _pynvml_one_rtx() -> types.ModuleType:
    mod = types.ModuleType("pynvml")
    mod.nvmlInit = lambda: None  # type: ignore[attr-defined]
    mod.nvmlShutdown = lambda: None  # type: ignore[attr-defined]
    mod.nvmlDeviceGetCount = lambda: 1  # type: ignore[attr-defined]
    mod.nvmlDeviceGetHandleByIndex = lambda i: i  # type: ignore[attr-defined]
    mod.nvmlDeviceGetName = lambda h: "NVIDIA GeForce RTX 5060 Ti"  # type: ignore[attr-defined]
    mod.nvmlDeviceGetMemoryInfo = lambda h: types.SimpleNamespace(  # type: ignore[attr-defined]
        total=16 * GIB, used=GIB, free=15 * GIB
    )
    return mod


@pytest.mark.skipif(sys.platform == "win32", reason="the Linux DRM sysfs branch")
def test_a_cuda_install_lists_the_intel_card_from_sysfs(tmp_path, monkeypatch):
    _card(tmp_path / "drm", tmp_path / "pci", 0, "0x10de", "0000:01:00.0", 16 * GIB)
    _card(tmp_path / "drm", tmp_path / "pci", 1, "0x8086", "0000:03:00.0", 32 * GIB)
    monkeypatch.setattr(SystemMonitor, "_DRM_ROOT", tmp_path / "drm")
    monkeypatch.setitem(sys.modules, "pynvml", _pynvml_one_rtx())
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))  # no torch.xpu
    monkeypatch.setattr(
        SystemMonitor, "_lspci_name", staticmethod(lambda pdev: "Intel Corporation Arc Pro B70")
    )

    rtx, arc = SystemMonitor().get_gpu_resource("spec").gpus

    assert (rtx.index, rtx.vendor, rtx.backend, rtx.backend_index) == (0, "nvidia", "cuda", 0)
    assert (arc.index, arc.vendor, arc.backend, arc.backend_index) == (1, "intel", None, None)
    assert arc.name == "Intel Corporation Arc Pro B70"
    assert (arc.total_gb, arc.is_integrated) == (32.0, False)


@pytest.mark.skipif(sys.platform == "win32", reason="the Linux DRM sysfs branch")
def test_without_lspci_the_card_is_named_by_vendor_and_address(tmp_path, monkeypatch):
    _card(tmp_path / "drm", tmp_path / "pci", 0, "0x8086", "0000:00:02.0")
    monkeypatch.setattr(SystemMonitor, "_DRM_ROOT", tmp_path / "drm")
    monkeypatch.setitem(sys.modules, "pynvml", None)
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    monkeypatch.setattr(SystemMonitor, "_lspci_name", staticmethod(lambda pdev: None))

    def no_nvidia_smi(*args: object, **kwargs: object) -> str:
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr("service.utils.system_monitor.subprocess.check_output", no_nvidia_smi)

    (igpu,) = SystemMonitor().get_gpu_resource("spec").gpus
    assert igpu.name == "Intel GPU (0000:00:02.0)"
    assert igpu.is_integrated  # no local memory published


@pytest.mark.skipif(sys.platform == "win32", reason="the Linux DRM sysfs branch")
def test_an_xpu_install_numbers_intel_by_torch_xpu_and_skips_sysfs(tmp_path, monkeypatch):
    _card(tmp_path / "drm", tmp_path / "pci", 0, "0x8086", "0000:03:00.0", 32 * GIB)
    monkeypatch.setattr(SystemMonitor, "_DRM_ROOT", tmp_path / "drm")
    monkeypatch.setitem(sys.modules, "pynvml", _pynvml_one_rtx())
    xpu = types.SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        get_device_name=lambda i: "Intel(R) Arc(TM) Pro B70 Graphics",
        mem_get_info=lambda i: (30 * GIB, 32 * GIB),
    )
    torch = types.ModuleType("torch")
    torch.xpu = xpu  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", torch)

    rtx, arc = SystemMonitor().get_gpu_resource("spec").gpus

    assert (rtx.backend, rtx.backend_index) == ("cuda", 0)
    assert (arc.index, arc.backend, arc.backend_index) == (1, "xpu", 0)
