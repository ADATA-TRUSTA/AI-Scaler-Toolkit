"""Which graphics cards this machine has, and which of them something here can run on.

One answer, asked in one place. Until this existed there were four: preflight matched the
word "intel" in an adapter name, setup_env asked whether nvidia-smi was on PATH, ComfyUI
read PCI ids and checked driver floors, and the backend's Strata engine read the registry.
They agree on a machine with one card and disagree on exactly the machines where the
answer matters, so the launcher's decisions -- what to offer, what to install -- all come
from here.

Deciding what to do about the answer is accel.py's job; this only reports it.
"""

from __future__ import annotations

import ctypes.util
import json
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from . import config

# CUDA 13 wheels need an R580 driver or newer.
NVIDIA_MIN_DRIVER = 580
# vLLM's CUDA 13.2 build needs R595. It runs on Linux only, so this only matters there: an R580
# to R594 driver installs and runs everything else, and the backend refuses a vLLM load with
# driver_too_old (vllm_error_classifier.py).
NVIDIA_VLLM_MIN_DRIVER = 595
# The +xpu wheels bundle the oneAPI runtime, which needs this Intel driver or newer on
# Windows. backend/pyproject.toml records the same floor for its xpu extra, and says it is
# unchanged between PyTorch 2.13 and 2.14, which is what ComfyUI's XPU build now installs.
INTEL_MIN_DRIVER = (32, 0, 101, 8801)

_VENDORS = {"10DE": "nvidia", "8086": "intel", "1002": "amd"}


# -------------------------------------------------------------------------- devices

@dataclass(frozen=True)
class Device:
    id: str             # "cuda:0", "xpu:0", "cpu", "amd:0"
    backend: str        # a BACKENDS key, or "" when nothing here can run on it
    vendor: str
    name: str
    index: int          # within its backend, as ComfyUI will be told
    memory_mb: int | None
    driver: str
    usable: bool
    note: str           # why it cannot be used, or what to know before using it
    driver_too_old: bool = False    # the driver is there and below this build's floor


def _run(command: list[str], timeout: float = 15) -> str | None:
    try:
        # UTF-8 because that is what both callers produce: the adapter query sets
        # PowerShell's output to UTF-8, and nvidia-smi writes it. Read in the Windows
        # codepage, a "™" in an adapter name arrived as mojibake in the card.
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout,
                                encoding="utf-8", errors="replace",
                                creationflags=config.subprocess_flags())
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout if result.returncode == 0 else None


def _nvidia_devices() -> list[Device]:
    """nvidia-smi, because its numbering is the one ComfyUI will be given.

    CUDA numbers devices fastest-first by default and nvidia-smi numbers them by PCI
    bus. Launches set CUDA_DEVICE_ORDER=PCI_BUS_ID so the two agree, which makes the
    index here the right --cuda-device.
    """
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
    out = _run([smi, "--query-gpu=index,name,memory.total,driver_version",
                "--format=csv,noheader,nounits"])
    devices = []
    for line in (out or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4 or not parts[0].isdigit():
            continue
        index, name, memory, driver = int(parts[0]), parts[1], parts[2], parts[3]
        try:
            major = int(driver.split(".")[0])
        except ValueError:
            major = 0
        usable = major >= NVIDIA_MIN_DRIVER
        note = "" if usable else f"Driver {driver} is too old; this needs {NVIDIA_MIN_DRIVER} or newer."
        if usable and not config.IS_WINDOWS and major < NVIDIA_VLLM_MIN_DRIVER:
            note = (f"Driver {driver} runs everything except vLLM, which needs {NVIDIA_VLLM_MIN_DRIVER} "
                    "or newer: a vLLM model will be refused until the driver is updated.")
        devices.append(Device(
            id=f"cuda:{index}", backend="cuda", vendor="nvidia", name=name, index=index,
            memory_mb=int(memory) if memory.isdigit() else None, driver=driver,
            usable=usable, note=note, driver_too_old=not usable and major > 0,
        ))
    return devices


def _windows_adapters() -> list[dict]:
    script = ("[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false); "
              "Get-CimInstance Win32_VideoController | "
              "Select-Object Name,PNPDeviceID,DriverVersion | ConvertTo-Json -Compress")
    out = _run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script])
    if not out or not out.strip():
        return []
    try:
        parsed = json.loads(out)
    except json.JSONDecodeError:
        return []
    return parsed if isinstance(parsed, list) else [parsed]


def _linux_adapters() -> list[dict]:
    out = _run(["lspci", "-nn"]) or ""
    adapters = []
    for line in out.splitlines():
        # By PCI class, display controllers being 03xx: the description is not enough.
        # Matching "vga|3d|display" in it took a Xeon's "Non-VGA unclassified device
        # [0000]: Intel ... [8086:7f2f]" for an Intel GPU, offered it as an XPU device,
        # and the XPU install that followed could only fail.
        if not re.search(r"\[03[0-9a-f]{2}\]", line, re.IGNORECASE):
            continue
        match = re.search(r"\[([0-9a-f]{4}):[0-9a-f]{4}\]", line, re.IGNORECASE)
        if not match:
            continue
        name = line.split(": ", 1)[-1]
        name = re.sub(r"\s*\[[0-9a-f]{4}:[0-9a-f]{4}\].*$", "", name, flags=re.IGNORECASE)
        adapters.append({"Name": name, "PNPDeviceID": f"VEN_{match.group(1)}",
                         "DriverVersion": ""})
    return adapters


def _driver_tuple(text: str) -> tuple[int, ...]:
    try:
        return tuple(int(p) for p in text.split("."))
    except ValueError:
        return ()


def _intel_note(driver: str) -> tuple[bool, str]:
    if not config.IS_WINDOWS or not driver:
        return True, ""
    found = _driver_tuple(driver)
    if found and found < INTEL_MIN_DRIVER:
        floor = ".".join(str(p) for p in INTEL_MIN_DRIVER)
        return False, f"Driver {driver} is too old; this needs {floor} or newer."
    return True, ""


# What the kernel says when lspci cannot: it may not be installed, and WSL2's
# paravirtualised GPU is not on any PCI bus at all.
_PCI_VENDOR_INTEL = "0x8086"
_PCI_VENDOR_AMD = "0x1002"
# A module-level name so a test can point it at a synthetic tree: any machine this runs
# on has one GPU vendor, and the case worth testing is the one it does not have.
_DRM_CLASS_DIR = Path("/sys/class/drm")


def _drm_vendor_ids() -> set[str]:
    """The PCI vendor id behind each DRM render node, lowercased.

    A node under /dev/dri says that some GPU driver bound a card; it does not say whose.
    amdgpu opens a render node exactly as i915 and xe do, so taking the node itself as
    proof of an Intel GPU passed every AMD machine into an install that cannot work, and
    spent several gigabytes on Intel PyTorch before its XPU check failed. The vendor is
    published beside the node, so read it.
    """
    try:
        nodes = sorted(_DRM_CLASS_DIR.glob("renderD*/device/vendor"))
    except OSError:
        return set()
    ids: set[str] = set()
    for node in nodes:
        try:
            ids.add(node.read_text().strip().lower())
        except OSError:
            continue
    return ids


def _level_zero_present() -> bool:
    """Whether the Intel compute runtime (Level Zero) is installed, on Linux.

    PyTorch's XPU build talks to the card through it, so an Intel GPU without it cannot be
    used however well the kernel sees it: the compute check fails several gigabytes in. The
    application installs it on its first start (AppRun), asking for a password, and a person can
    decline; a card whose runtime is not there is listed, and not offered.
    """
    return ctypes.util.find_library("ze_loader") is not None


_LEVEL_ZERO_MISSING = (
    "The Intel compute runtime is not installed. The application offers to install it when it "
    "starts; or run: sudo apt install libze1 libze-intel-gpu1 intel-opencl-icd. A recent Intel "
    "GPU (Lunar Lake, Panther Lake, Arc B-series) needs Intel's graphics package source first, "
    "because the packages Ubuntu 24.04 ships are too old to see it: "
    "sudo add-apt-repository -y ppa:kobuk-team/intel-graphics"
)


def _linux_intel_signal() -> bool:
    """An Intel GPU on Linux by the kernel's account, for when lspci did not show one."""
    if any(Path("/dev/dri").glob("renderD*")):
        vendors = _drm_vendor_ids()
        if _PCI_VENDOR_INTEL in vendors:
            return True
        if not vendors:
            # A render node whose vendor cannot be read -- a container handed /dev/dri
            # without /sys, say. Unknowable here, so keep what this branch meant before
            # the vendor check rather than refusing a machine that used to install.
            # setup_env makes the same call, and its XPU check is where a wrong guess
            # surfaces.
            return True
        # A render node that is not Intel's. AMD, in practice: fall through.
    # WSL2: the paravirtualised device with Level Zero beside it.
    return Path("/dev/dxg").exists() and Path("/usr/lib/x86_64-linux-gnu/libze_loader.so.1").exists()


def detect_devices() -> list[Device]:
    """Every card something here could run on, then the CPU.

    NVIDIA comes from nvidia-smi, everything else from the system's adapter list. An
    NVIDIA card the adapter list has and nvidia-smi does not is still listed -- its
    driver is what is missing, and saying so beats leaving the card out.
    """
    devices = _nvidia_devices()
    adapters = _windows_adapters() if config.IS_WINDOWS else _linux_adapters()
    counts = {"intel": 0, "amd": 0, "nvidia": 0}
    for adapter in adapters:
        match = re.search(r"VEN_([0-9A-F]{4})", str(adapter.get("PNPDeviceID") or ""),
                          re.IGNORECASE)
        vendor = _VENDORS.get(match.group(1).upper()) if match else None
        if vendor is None:
            continue  # Microsoft Basic Display, remote-desktop adapters, the rest
        name = str(adapter.get("Name") or vendor).strip()
        driver = str(adapter.get("DriverVersion") or "").strip()
        index = counts[vendor]
        counts[vendor] += 1
        if vendor == "nvidia":
            if devices and any(d.vendor == "nvidia" for d in devices):
                continue
            devices.append(Device(id=f"nvidia:{index}", backend="", vendor="nvidia",
                                  name=name, index=index, memory_mb=None, driver=driver,
                                  usable=False,
                                  note="nvidia-smi was not found, so the NVIDIA driver is "
                                       "missing or broken. Install the driver from NVIDIA."))
        elif vendor == "intel":
            usable, note = _intel_note(driver)
            too_old = not usable
            if usable and not config.IS_WINDOWS and not _level_zero_present():
                usable, note = False, _LEVEL_ZERO_MISSING
            devices.append(Device(id=f"xpu:{index}", backend="xpu", vendor="intel",
                                  name=name, index=index, memory_mb=None, driver=driver,
                                  usable=usable, note=note, driver_too_old=too_old))
        else:
            devices.append(Device(id=f"amd:{index}", backend="", vendor="amd", name=name,
                                  index=index, memory_mb=None, driver=driver, usable=False,
                                  note="AMD cards are not supported by this build yet."))
    if not config.IS_WINDOWS:
        if not any(d.vendor == "intel" for d in devices) and _linux_intel_signal():
            present = _level_zero_present()
            devices.append(Device(id="xpu:0", backend="xpu", vendor="intel", name="Intel GPU",
                                  index=0, memory_mb=None, driver="", usable=present,
                                  note="" if present else _LEVEL_ZERO_MISSING))
        if not any(d.vendor == "amd" for d in devices) and _PCI_VENDOR_AMD in _drm_vendor_ids():
            devices.append(Device(id="amd:0", backend="", vendor="amd", name="AMD GPU",
                                  index=0, memory_mb=None, driver="", usable=False,
                                  note="AMD cards are not supported by this build yet."))
    devices.append(Device(id="cpu", backend="cpu", vendor="cpu", name="CPU", index=0,
                          memory_mb=None, driver="", usable=True,
                          note="Very slow — minutes per image, and video is out of reach. "
                               "For testing only."))
    return devices


# Where to get a newer driver, said in words a person can act on. No deep links: vendors move them.
_DRIVER_SOURCE = {
    "nvidia": "Download the current driver from NVIDIA (nvidia.com/drivers)",
    "intel": "Install the current driver with Intel Driver & Support Assistant, or from your PC "
             "maker's support page",
}


def driver_floor(device: Device) -> str:
    if device.vendor == "intel":
        return ".".join(str(p) for p in INTEL_MIN_DRIVER)
    return str(NVIDIA_MIN_DRIVER)


def driver_message(device: Device) -> str:
    """What to tell someone whose card is found but whose driver is too old to use.

    Names the card, the version that is installed and the one that is needed, then says what to
    do. "No GPU was found" was the answer before, which sent people to check a card that was
    fine.
    """
    source = _DRIVER_SOURCE.get(device.vendor, "Update the graphics driver")
    return (f"{device.name} was found, but its driver ({device.driver or 'unknown version'}) is "
            f"too old: this build needs {driver_floor(device)} or newer. {source}, restart the "
            f"PC, then start AI Scaler Toolkit again.")


def driver_too_old_devices(found: list[Device] | None = None,
                           backend: str | None = None) -> list[Device]:
    """The cards that are there and cannot be used because their driver is below the floor.

    backend limits it to one build's cards ("cuda" or "xpu"), which is what an update cares
    about: the card the installed environment was built for.
    """
    found = devices() if found is None else found
    return [d for d in found if d.driver_too_old and (backend is None or d.backend == backend)]


_cache: tuple[float, list[Device]] | None = None
_cache_lock = threading.Lock()
_CACHE_SECONDS = 60.0


def devices(refresh: bool = False) -> list[Device]:
    """Cached for a minute. The tab redraws often and PowerShell takes a second."""
    global _cache
    with _cache_lock:
        if not refresh and _cache and time.monotonic() - _cache[0] < _CACHE_SECONDS:
            return _cache[1]
    found = detect_devices()
    with _cache_lock:
        _cache = (time.monotonic(), found)
    return found
