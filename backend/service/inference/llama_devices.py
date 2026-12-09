"""
The devices llama-server itself can offload to, as it reports them.

``llama_server_device`` is passed straight to ``--device``, which takes the ids that
``llama-server --list-devices`` prints (``CUDA0``, ``Vulkan1``). Those ids are not the
indexes the system monitor reports: a Vulkan build numbers every adapter it sees,
NVIDIA's included, and its order is the loader's, not nvidia-smi's. So the only honest
list of values to offer for that setting is the binary's own.

Also what makes "use the Intel card" mean something on a machine with both: a Vulkan
build, left alone, picks NVIDIA first. That is why the listing carries a suggestion rather
than the engine applying one: a pinned device is also what the memory budget is sized
against, so it has to be in the load request where the caller can see it and change it.
"""

import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass

from pydantic import BaseModel

from ..settings import TRUSTA_ACCEL, configure_logging, effective_llama_binary

logger = configure_logging(__name__)

# `  Vulkan1: Intel(R) Arc(TM) B580 Graphics (12288 MiB, 11800 MiB free)`. The free figure is
# optional because older builds print only the total. The name is matched lazily up to the
# trailing parenthesis, since names carry their own ("Intel(R) Graphics").
_LINE = re.compile(
    r"^\s*(?P<id>[A-Za-z_]+\d*):\s+(?P<name>.+?)\s+"
    r"\((?P<total>\d+)\s*MiB(?:,\s*(?P<free>\d+)\s*MiB free)?\)\s*$"
)
_BACKEND = re.compile(r"^[A-Za-z_]+")

# How long a listing is believed. Starting llama-server just to ask takes a second or two on
# Vulkan, and a settings page may ask on every redraw.
_TTL_SECONDS = 10.0
_TIMEOUT_SECONDS = 30.0


class LlamaDevice(BaseModel):
    """One entry of ``llama-server --list-devices``."""

    id: str  # the value for --device, e.g. "Vulkan1"
    backend: str  # "CUDA", "Vulkan", "SYCL", ...
    name: str
    vendor: str | None = None  # "nvidia", "intel", "amd" when the name says so
    total_mib: int | None = None
    free_mib: int | None = None


class LlamaDevicesResponse(BaseModel):
    """The devices of the llama-server binary a load would run."""

    available: bool
    binary: str
    devices: list[LlamaDevice]
    # The --device that matches the accelerator this machine was set up for (TRUSTA_ACCEL),
    # or None when that would change nothing. A suggestion for the load request, not applied.
    suggested_device: str | None = None
    error: str | None = None


def _vendor(name: str) -> str | None:
    low = name.lower()
    if "nvidia" in low or "geforce" in low or "rtx" in low:
        return "nvidia"
    if "intel" in low:
        return "intel"
    if "amd" in low or "radeon" in low:
        return "amd"
    return None


def parse_list_devices(text: str) -> list[LlamaDevice]:
    """Read the device lines out of ``--list-devices`` output; anything else is ignored."""
    devices: list[LlamaDevice] = []
    for raw in text.splitlines():
        match = _LINE.match(raw)
        if not match:
            continue
        device_id = match["id"]
        backend = _BACKEND.match(device_id)
        free = match["free"]
        devices.append(
            LlamaDevice(
                id=device_id,
                backend=backend.group(0) if backend else device_id,
                name=match["name"].strip(),
                vendor=_vendor(match["name"]),
                total_mib=int(match["total"]),
                free_mib=int(free) if free is not None else None,
            )
        )
    return devices


def _query(binary: str) -> LlamaDevicesResponse:
    # An argument list, never a shell string: the binary path is configuration.
    kwargs: dict = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW  # pyright: ignore[reportAttributeAccessIssue]  # Windows-only flag
    try:
        proc = subprocess.run(
            [binary, "--list-devices"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_TIMEOUT_SECONDS,
            **kwargs,
        )
    except FileNotFoundError:
        return LlamaDevicesResponse(
            available=False, binary=binary, devices=[], error=f"llama-server not found: {binary}"
        )
    except subprocess.TimeoutExpired:
        return LlamaDevicesResponse(
            available=False,
            binary=binary,
            devices=[],
            error=f"--list-devices did not answer within {_TIMEOUT_SECONDS:g}s",
        )
    except OSError as exc:
        return LlamaDevicesResponse(
            available=False, binary=binary, devices=[], error=f"could not run {binary}: {exc}"
        )
    # The list is on stdout; the backend's own start-up chatter is on stderr. Read both in
    # case a build prints it the other way round.
    devices = parse_list_devices(proc.stdout) or parse_list_devices(proc.stderr)
    if proc.returncode != 0 and not devices:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-1:] or [""]
        return LlamaDevicesResponse(
            available=False,
            binary=binary,
            devices=[],
            error=f"--list-devices exited with {proc.returncode}"
            + (f": {tail[0]}" if tail[0] else ""),
        )
    return LlamaDevicesResponse(
        available=True,
        binary=binary,
        devices=devices,
        suggested_device=default_device_for(TRUSTA_ACCEL, devices),
    )


_cache: dict[str, tuple[float, LlamaDevicesResponse]] = {}
_cache_lock = threading.Lock()


def list_llama_devices(configured_binary: str | None = None) -> LlamaDevicesResponse:
    """What the binary a load would run offers to ``--device``. Blocking: run it off the loop."""
    binary = effective_llama_binary(configured_binary).strip()
    now = time.monotonic()
    with _cache_lock:
        hit = _cache.get(binary)
        if hit and now - hit[0] < _TTL_SECONDS:
            return hit[1]
    result = _query(binary)
    # A failure is not remembered: the likely cause is a binary that is about to be installed.
    if result.available:
        with _cache_lock:
            _cache[binary] = (time.monotonic(), result)
    return result


def default_device_for(accel: str, devices: list[LlamaDevice]) -> str | None:
    """
    The ``--device`` to use when the installer chose ``accel`` and the load pinned none.

    Only for ``xpu``, and only where it changes anything: with an Intel card and some other
    card both listed, an unpinned Vulkan build picks the other one first, so "the machine was
    set up for Intel" would quietly run GGUF models on NVIDIA. With nothing else to be picked
    instead there is nothing to say. Among several Intel devices the one with most memory,
    which is the discrete card when there is one.
    """
    if accel != "xpu":
        return None
    intel = [d for d in devices if d.vendor == "intel"]
    if not intel or all(d.vendor == "intel" for d in devices):
        return None
    return max(intel, key=lambda d: d.total_mib or 0).id


def check_device(device: str, devices: list[LlamaDevice]) -> str | None:
    """
    Why ``device`` is not a ``--device`` of this build, or None when it is.

    ``--device`` takes a comma-separated list (``CUDA0,CUDA1``) and ``none``. A saved setting
    pins an id of the build it was made on, and the ids change with the build: a Vulkan one
    has no ``CUDA0``. Said here, with what there is, instead of left to llama-server to fail
    on. Nothing is claimed from an empty list: a build whose output could not be read is not
    evidence that no device exists.
    """
    if not devices:
        return None
    known = {d.id.lower() for d in devices}
    missing = [
        token
        for token in (part.strip() for part in device.split(","))
        if token and token.lower() != "none" and token.lower() not in known
    ]
    if not missing:
        return None
    available = ", ".join(f"{d.id} ({d.name})" for d in devices)
    return (
        f"llama_server_device {', '.join(missing)} is not a device of this llama-server build. "
        f"Available: {available}."
    )


@dataclass(frozen=True)
class DevicePolicy:
    """What ``--device`` a llama_server load will use, and whether what was asked for exists."""

    device: str | None
    # "request": the load named it (or its own extra args do); "default": chosen here because
    # the machine was set up for Intel; "none": left to llama.cpp, as before.
    source: str
    error: str | None = None


def resolve_llama_device(
    configured: str | None, extra_args: list[str] | None = None, binary: str | None = None
) -> DevicePolicy:
    """
    Decide the ``--device`` of a llama_server load. Blocking: it may start the binary.

    A device the load names is checked against the binary's list, and refused with the list when
    it is not there. With none named, the default is the Intel card when the machine was set up
    for Intel (TRUSTA_ACCEL=xpu) and an unpinned Vulkan build would pick another -- see
    default_device_for. It is decided here, in the request, and not left to the engine, because
    the memory budget is sized against the pinned device: a default only the engine knew would
    be sized against a different card than the one it loaded on.

    Left alone when ``--device`` is in the load's own extra arguments (that is the person's
    word), when nothing needs the list, and when the list cannot be had: a probe that fails does
    not stop a load.
    """
    if any(
        str(arg) in ("--device", "-dev") or str(arg).startswith("--device=")
        for arg in (extra_args or [])
    ):
        return DevicePolicy(configured, "request")
    if not configured and TRUSTA_ACCEL != "xpu":
        return DevicePolicy(None, "none")
    listing = list_llama_devices(binary)
    if not listing.available:
        return DevicePolicy(configured, "request" if configured else "none")
    if configured:
        return DevicePolicy(configured, "request", check_device(configured, listing.devices))
    chosen = default_device_for(TRUSTA_ACCEL, listing.devices)
    return DevicePolicy(chosen, "default" if chosen else "none")
