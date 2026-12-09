"""
System resources monitoring utility
Consolidates CPU, GPU, Memory, and Disk monitoring logic.
Supports stateful speed calculation for Disk I/O.
"""

import ctypes
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, cast

from ..config_models import (
    CPUInfo,
    DiskDevice,
    DiskMount,
    DiskResource,
    GPUInfo,
    GPUResource,
    MemoryInfo,
)

logger = logging.getLogger(__name__)

# Every external probe (nvidia-smi, lscpu, powershell) is capped: nvidia-smi blocks forever
# when the driver is wedged, which is exactly the state someone is checking resources in.
# A missing number is better than a stuck sampler, and each caller already degrades gracefully.
_PROBE_TIMEOUT_SEC = 10

PDH_FMT_DOUBLE = 0x00000200
PDH_MORE_DATA = 0x800007D2


class _PDH_FMT_COUNTERVALUE(ctypes.Structure):
    _fields_ = [
        ("CStatus", ctypes.c_uint),
        ("doubleValue", ctypes.c_double),
    ]


class _PDH_FMT_COUNTERVALUE_ITEM_W(ctypes.Structure):
    _fields_ = [
        ("szName", ctypes.c_wchar_p),
        ("FmtValue", _PDH_FMT_COUNTERVALUE),
    ]


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_ulong),
        ("Data2", ctypes.c_ushort),
        ("Data3", ctypes.c_ushort),
        ("Data4", ctypes.c_ubyte * 8),
    ]


class _DXGI_ADAPTER_DESC(ctypes.Structure):
    _fields_ = [
        ("Description", ctypes.c_wchar * 128),
        ("VendorId", ctypes.c_uint),
        ("DeviceId", ctypes.c_uint),
        ("SubSysId", ctypes.c_uint),
        ("Revision", ctypes.c_uint),
        ("DedicatedVideoMemory", ctypes.c_size_t),
        ("DedicatedSystemMemory", ctypes.c_size_t),
        ("SharedSystemMemory", ctypes.c_size_t),
        ("AdapterLuid", ctypes.c_longlong),
    ]


class _LUID(ctypes.Structure):
    _fields_ = [
        ("LowPart", ctypes.c_uint32),
        ("HighPart", ctypes.c_int32),
    ]


class _D3DKMT_QUERYVIDEOMEMORYINFO(ctypes.Structure):
    _fields_ = [
        ("AdapterLuid", _LUID),
        ("NodeOrdinal", ctypes.c_uint32),
        ("PhysicalAdapterIndex", ctypes.c_uint32),
        ("MemorySegmentGroup", ctypes.c_uint32),
        ("Budget", ctypes.c_uint64),
        ("CurrentUsage", ctypes.c_uint64),
        ("CurrentReservation", ctypes.c_uint64),
        ("AvailableForReservation", ctypes.c_uint64),
    ]


def _bytes_to_gb(x: int) -> float:
    return round(x / (1024**3), 2)


def _module_size(size_bytes: int) -> str:
    """'16 GB' the way dmidecode writes it, so every platform's modules read alike."""
    gb = size_bytes / (1024**3)
    return f"{int(gb)} GB" if gb == int(gb) else f"{gb:.1f} GB"


# Values firmware writes when it has nothing to say, in SMBIOS fields and through udev.
_UNSTATED = {"", "unknown", "not specified", "none", "undefined", "other", "n/a"}

# SMBIOS memory types (Win32_PhysicalMemory.SMBIOSMemoryType / MemoryType).
_SMBIOS_MEMORY_TYPES = {
    "20": "DDR",
    "21": "DDR2",
    "24": "DDR3",
    "26": "DDR4",
    "34": "DDR5",
    "35": "LPDDR5",
}

_UDEV_DMI = "/sys/devices/virtual/dmi/id"
_UDEV_MEMORY_KEY = re.compile(r"^MEMORY_DEVICE_(\d+)_([A-Z_]+)=(.*)$")


def _parse_udev_memory_modules(properties: str) -> list[dict[str, Any]]:
    """Memory modules from udev's MEMORY_DEVICE_<n>_* properties, empty slots left out."""
    devices: dict[int, dict[str, str]] = {}
    for line in properties.splitlines():
        line = line.strip()
        if line.startswith("E: "):
            line = line[3:]
        match = _UDEV_MEMORY_KEY.match(line)
        if match:
            devices.setdefault(int(match.group(1)), {})[match.group(2)] = match.group(3).strip()

    modules: list[dict[str, Any]] = []
    for index in sorted(devices):
        fields = devices[index]
        if fields.get("PRESENT") == "0":
            continue
        try:
            size = int(fields.get("SIZE", "0"))
        except ValueError:
            continue
        if size <= 0:
            continue
        module: dict[str, Any] = {"size": _module_size(size)}
        mem_type = fields.get("TYPE", "")
        if mem_type.lower() not in _UNSTATED:
            module["type"] = mem_type
        # The rated speed, as dmidecode's "Speed:" line reports it.
        for key in ("SPEED_MTS", "CONFIGURED_SPEED_MTS"):
            if fields.get(key, "").isdigit() and int(fields[key]) > 0:
                module["speed_mhz"] = int(fields[key])
                break
        maker = fields.get("MANUFACTURER", "")
        if maker.lower() not in _UNSTATED:
            module["manufacturer"] = maker
        modules.append(module)
    return modules


def _read_udev_memory_modules() -> list[dict[str, Any]]:
    """
    The memory modules as systemd-udev read them from SMBIOS at boot, without root.

    dmidecode needs root, and the service runs as the desktop user: on every machine
    without a passwordless sudo rule for it, the DRAM modules were simply missing
    from the system information. udev's dmi_memory_id has already decoded the same
    SMBIOS table and keeps it, readable by anyone, on the DMI device.
    """
    try:
        result = subprocess.run(
            ["udevadm", "info", "--query=property", f"--path={_UDEV_DMI}"],
            text=True,
            capture_output=True,
            timeout=_PROBE_TIMEOUT_SEC,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if result.returncode != 0:
        return []
    return _parse_udev_memory_modules(result.stdout)


def _parse_windows_memory_modules(data: Any) -> list[dict[str, Any]]:  # noqa: ANN401 - JSON from PowerShell
    """Memory modules from Win32_PhysicalMemory, one entry per module."""
    rows = data if isinstance(data, list) else [data] if isinstance(data, dict) else []
    modules: list[dict[str, Any]] = []
    for row in rows:
        try:
            size = int(row.get("Capacity") or 0)
        except (TypeError, ValueError):
            continue
        if size <= 0:
            continue
        module: dict[str, Any] = {"size": _module_size(size)}
        smbios = str(row.get("SMBIOS") or "")
        mem_type = _SMBIOS_MEMORY_TYPES.get(smbios) or _SMBIOS_MEMORY_TYPES.get(
            str(row.get("Type") or "")
        )
        if mem_type:
            module["type"] = mem_type
        speed = row.get("Speed")
        if isinstance(speed, int) and speed > 0:
            module["speed_mhz"] = speed
        maker = str(row.get("Mfg") or "").strip()
        if maker.lower() not in _UNSTATED:
            module["manufacturer"] = maker
        modules.append(module)
    return modules


def _read_windows_memory_modules() -> list[dict[str, Any]]:
    """
    Every installed module, one entry each.

    Reading only the first described a 2 x 16 GB machine as one 32 GB module, with the
    first module's speed and maker for all of it.
    """
    cmd = (
        "@(Get-CimInstance Win32_PhysicalMemory | ForEach-Object { @{"
        "Capacity=$_.Capacity; Speed=$_.Speed; SMBIOS=$_.SMBIOSMemoryType; "
        "Type=$_.MemoryType; Mfg=$_.Manufacturer } }) | ConvertTo-Json -Compress"
    )
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", cmd],
            text=True,
            timeout=_PROBE_TIMEOUT_SEC,
            creationflags=subprocess.CREATE_NO_WINDOW,  # pyright: ignore[reportAttributeAccessIssue]  # Windows-only flag
        )
        return _parse_windows_memory_modules(json.loads(out))
    except Exception:
        return []


def _add_cuda_memory(own: dict[int, int], peers: dict[int, int] | None) -> dict[int, int]:
    """Per-GPU sum of this process's torch memory and the job's other processes'."""
    if not peers:
        return own
    merged = dict(own)
    for index, used in peers.items():
        merged[index] = merged.get(index, 0) + int(used)
    return merged


class SystemMonitor:
    """Singleton monitor for CPU, GPU, memory, and disk resources."""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls) -> "SystemMonitor":
        """Return the process-wide singleton instance."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        if self._initialized:
            return

        self.last_io_time = time.time()
        self.last_disk_io = {}  # per device

        # Initialize last_disk_io to avoid huge spikes on first call
        try:
            import psutil

            self.last_disk_io = psutil.disk_io_counters(perdisk=True)
        except Exception:
            pass

        self._skip_fs_types = {
            "proc",
            "sysfs",
            "devtmpfs",
            "tmpfs",
            "cgroup",
            "cgroup2",
            "overlay",
            "squashfs",
            "ramfs",
            "autofs",
            "debugfs",
            "tracefs",
            "configfs",
            "devpts",
            "securityfs",
            "pstore",
            "binfmt_misc",
            "fusectl",
            "fuse.lxcfs",
        }

        # Windows GPU (PDH wildcard) monitor state
        self._igpu_pdh: Any = None  # ctypes WinDLL (pdh.dll) handle, Windows-only
        self._igpu_query: ctypes.c_void_p | None = None
        self._igpu_engine_counter: ctypes.c_void_p | None = None
        self._igpu_shared_counter: ctypes.c_void_p | None = None
        self._igpu_dedicated_counter: ctypes.c_void_p | None = None
        self._process_dedicated_counter: ctypes.c_void_p | None = None
        self._process_shared_counter: ctypes.c_void_p | None = None

        self._windows_cpu_ram_spec_cache = None
        self._windows_disk_spec_cache = None

        # The service's own cgroup, once the API process opts in at startup; see
        # enable_service_cgroup. None means "walk the process tree" as before.
        self._service_cgroup: Path | None = None

        self._initialized = True

    @staticmethod
    def _parse_nspid_status_content(status_content: str) -> set[int]:
        """Parse all visible PID namespace values from /proc/<pid>/status."""
        pid_values: set[int] = set()
        for line in status_content.splitlines():
            if not line.startswith("NSpid:"):
                continue
            parts = line.split(":", 1)
            if len(parts) != 2:
                return pid_values
            for raw_value in parts[1].split():
                try:
                    value = int(raw_value)
                except (TypeError, ValueError):
                    continue
                if value > 0:
                    pid_values.add(value)
            break
        return pid_values

    def _get_pid_namespace_candidates(self, pid: int) -> set[int]:
        """Return all known PID namespace identities for a Linux process."""
        candidates = {pid} if pid > 0 else set()
        if os.name != "posix" or pid <= 0:
            return candidates

        status_path = f"/proc/{pid}/status"
        try:
            with open(status_path, encoding="utf-8") as status_file:
                status_content = status_file.read()
        except OSError:
            return candidates

        candidates.update(self._parse_nspid_status_content(status_content))
        return candidates

    def _expand_process_identity_set(self, pids: set[int]) -> set[int]:
        """Expand container PIDs to include host-visible PID namespace aliases."""
        expanded: set[int] = set(pids)
        for pid in pids:
            expanded.update(self._get_pid_namespace_candidates(pid))
        return expanded

    def _get_process_tree_pid_candidates(self) -> set[int]:
        """Return current process-tree PIDs with host-visible namespace aliases (for NVML)."""
        return self._expand_process_identity_set(self._get_process_tree_pids())

    def _get_process_tree_pids(self) -> set[int]:
        """
        Return current process-tree PIDs as this PID namespace numbers them.

        Anything that reads /proc/<pid> must use these, not the namespace aliases: an
        alias is another namespace's number and can name an unrelated process here.

        Under a distributed launcher this has to reach sideways as well as down.
        ``deepspeed --num_gpus N`` starts every rank as a child of the launcher,
        so from rank 0 -- the only rank that samples -- rank 1 is a *sibling*,
        not a descendant. Walking children alone attributed nothing to the second
        card and reported GPU 1 as using 0 MB throughout a run that was working
        it just as hard as GPU 0.

        Gated on WORLD_SIZE so a single-GPU job keeps the narrow tree: widening
        it unconditionally would let an unrelated sibling process count against
        this job's usage.
        """
        pids = set()
        try:
            import psutil

            pids.add(os.getpid())
            proc = psutil.Process()
            for child in proc.children(recursive=True):
                pids.add(child.pid)

            if os.environ.get("WORLD_SIZE", "1") != "1":
                parent = proc.parent()
                if parent is not None:
                    # The launcher's descendants: this rank, its siblings, and
                    # anything they spawned.
                    for relative in parent.children(recursive=True):
                        pids.add(relative.pid)
        except Exception:
            pids.add(os.getpid())
        return pids | self._service_cgroup_pids()

    # run_service.sh starts the service in a scope of this name. Only a cgroup named so
    # is trusted to hold nothing but the service: started from a terminal or a desktop
    # launcher, the service shares that app's scope with everything else it runs.
    _SERVICE_SCOPE_PREFIX = "trusta-ast-backend"
    # Overridable so tests can build a synthetic hierarchy.
    _CGROUP_ROOT = Path("/sys/fs/cgroup")

    @staticmethod
    def _parse_cgroup_v2_path(proc_cgroup: str) -> str | None:
        """The unified-hierarchy path from /proc/<pid>/cgroup, or None on cgroup v1."""
        for line in proc_cgroup.splitlines():
            if line.startswith("0::"):
                return line[3:].strip()
        return None

    @classmethod
    def _own_cgroup_path(cls) -> str | None:
        """This process's cgroup v2 path, relative to the hierarchy root."""
        try:
            with open("/proc/self/cgroup", encoding="utf-8") as f:
                return cls._parse_cgroup_v2_path(f.read())
        except OSError:
            return None

    def enable_service_cgroup(self) -> Path | None:
        """
        Count every process in the service's own scope as part of the service.

        The process tree loses a process whose parent exits first: the kernel reparents
        it to init, and it drops out of children() while it still holds GPU memory and
        DRAM. A cgroup keeps it, whoever its parent is.

        Called once by the API process. Not automatic, because every process the service
        starts inherits the same cgroup: a training job's resource log reports its own
        tree, and widening it there would charge the whole service to the job.
        """
        self._service_cgroup = None
        if not sys.platform.startswith("linux"):
            return None
        relative = self._own_cgroup_path()
        if not relative:
            return None
        name = relative.rstrip("/").rsplit("/", 1)[-1]
        if not (name.startswith(self._SERVICE_SCOPE_PREFIX) and name.endswith(".scope")):
            return None
        path = self._CGROUP_ROOT / relative.lstrip("/")
        if (path / "cgroup.procs").is_file():
            self._service_cgroup = path
        return self._service_cgroup

    @property
    def service_cgroup(self) -> Path | None:
        """The service's own cgroup, or None when the process tree is used instead."""
        return self._service_cgroup

    def _service_cgroup_pids(self) -> set[int]:
        """Every PID in the service's cgroup and any cgroup below it; empty if not enabled."""
        root = self._service_cgroup
        if root is None:
            return set()
        pids: set[int] = set()
        for procs_file in root.glob("**/cgroup.procs"):  # "**" includes root itself
            try:
                pids.update(int(line) for line in procs_file.read_text().split())
            except (OSError, ValueError):
                continue
        return pids

    def get_service_cgroup_memory(self) -> dict[str, int] | None:
        """
        memory.current and the anon/file/shmem split of the service's cgroup, in bytes.

        Unlike the PSS sum this includes page cache the service caused, such as a model
        read with plain reads rather than mmap. Reported beside PSS, not instead of it:
        page cache is reclaimable, and as the headline figure it would read as a leak.
        """
        root = self._service_cgroup
        if root is None:
            return None
        try:
            stats = {"current": int((root / "memory.current").read_text().strip())}
            for line in (root / "memory.stat").read_text().splitlines():
                key, _, value = line.partition(" ")
                if key in ("anon", "file", "shmem"):
                    stats[key] = int(value)
        except (OSError, ValueError):
            return None
        return stats

    @staticmethod
    def _parse_smaps_rollup_pss_bytes(rollup_content: str) -> int | None:
        """Return the ``Pss:`` line of /proc/<pid>/smaps_rollup in bytes, or None if absent."""
        for line in rollup_content.splitlines():
            if not line.startswith("Pss:"):
                continue
            parts = line.split()
            try:
                return int(parts[1]) * 1024  # the kernel reports kB
            except (IndexError, ValueError):
                return None
        return None

    def _get_process_tree_memory_bytes(self) -> int:
        """
        DRAM held by this process and its descendants, in bytes.

        With the service's cgroup enabled, also every process in it that the tree lost
        to reparenting.

        Summed as PSS, not RSS. The tree shares a lot of memory: vLLM's workers map the
        same CUDA libraries, llama-server and Strata map the same GGUF, and pinned
        buffers live in shmem. RSS counts every shared page once per process that maps
        it, so the sum overstated the tree, by more the more processes it had. PSS splits
        each shared page between its mappers, so the per-process figures add up.

        Falls back to RSS for a process whose smaps_rollup cannot be read: Windows,
        kernels before 4.14, or a PID that changed owner.
        """
        import psutil

        root = psutil.Process()
        try:
            procs = [root, *root.children(recursive=True)]
        except psutil.Error:
            procs = [root]
        known = {proc.pid for proc in procs}
        for pid in self._service_cgroup_pids() - known:
            try:
                procs.append(psutil.Process(pid))
            except psutil.Error:
                continue

        total = 0
        for proc in procs:
            pss = None
            if os.name == "posix":
                try:
                    with open(f"/proc/{proc.pid}/smaps_rollup", encoding="utf-8") as rollup:
                        pss = self._parse_smaps_rollup_pss_bytes(rollup.read())
                except OSError:
                    pss = None
            if pss is not None:
                total += pss
                continue
            try:
                total += proc.memory_info().rss
            except psutil.Error:  # exited between listing and reading
                pass
        return total

    # A DRM memory region that is the card's own memory: xe's vram0, i915's local0.
    # stolen-local0 is carved out of it for the display, not something a client holds.
    _DRM_VRAM_REGION = re.compile(r"^(vram|local)\d*$")
    _DRM_UNITS = {"": 1, "KiB": 1024, "MiB": 1024**2, "GiB": 1024**3}

    @classmethod
    def _parse_drm_fdinfo(cls, content: str) -> dict[str, Any] | None:
        """
        Parse one /proc/<pid>/fdinfo/<fd> of a DRM file (Documentation/gpu/drm-usage-stats).

        None for a non-DRM fd. Otherwise the client's identity and its per-region bytes
        under "resident", "memory" (amdgpu's deprecated alias of resident) and "total".
        """
        fields: dict[str, str] = {}
        for line in content.splitlines():
            key, sep, value = line.partition(":")
            if sep:
                fields[key.strip()] = value.strip()
        if "drm-driver" not in fields:
            return None

        regions: dict[str, dict[str, int]] = {"resident": {}, "memory": {}, "total": {}}
        for key, value in fields.items():
            for kind, by_region in regions.items():
                prefix = f"drm-{kind}-"
                if not key.startswith(prefix):
                    continue
                number, _, unit = value.partition(" ")
                try:
                    by_region[key[len(prefix) :]] = int(number) * cls._DRM_UNITS[unit.strip()]
                except (KeyError, ValueError):
                    pass
        return {
            "driver": fields["drm-driver"],
            "pdev": fields.get("drm-pdev", "").lower(),
            "client_id": fields.get("drm-client-id"),
            **regions,
        }

    @classmethod
    def _drm_client_used_bytes(cls, client: dict[str, Any]) -> int | None:
        """
        GPU memory one DRM client holds, or None when its driver publishes no memory stats.

        Resident, not total: total counts buffers that were requested but never backed.
        On a card with its own memory only that memory counts, matching what NVML reports
        for NVIDIA. On an iGPU every region is system RAM the GPU holds, so all of them
        count; a buffer sits in one region at a time, so the sum does not double count.
        """
        by_region = client["resident"] or client["memory"] or client["total"]
        if not by_region:
            return None
        vram = {r: b for r, b in by_region.items() if cls._DRM_VRAM_REGION.match(r)}
        all_regions = {*client["resident"], *client["memory"], *client["total"]}
        if any(cls._DRM_VRAM_REGION.match(r) for r in all_regions):
            return sum(vram.values())
        return sum(by_region.values())

    def _get_linux_process_drm_memory_by_pdev(self, pids: set[int]) -> dict[str, int | None]:
        """
        GPU memory the given processes hold through DRM, per PCI device, in bytes.

        A device maps to None when the tree has it open but the kernel publishes no
        memory stats for it (a driver or kernel too old to publish them), so the caller can report
        "unknown" instead of zero. Clients are counted once: a dup'd or inherited fd
        carries the same drm-client-id as the one it came from.
        """
        fdinfos: list[str] = []
        for pid in pids:
            fd_dir = Path(f"/proc/{pid}/fd")
            try:
                fds = list(fd_dir.iterdir())
            except OSError:
                continue
            for fd in fds:
                try:
                    # Filter by link first: a vLLM worker holds hundreds of sockets
                    # and pipes, and only /dev/dri fds carry DRM stats.
                    if not os.readlink(fd).startswith("/dev/dri/"):
                        continue
                    fdinfos.append(Path(f"/proc/{pid}/fdinfo/{fd.name}").read_text())
                except OSError:
                    continue  # closed between listing and reading
        return self._sum_drm_fdinfos(fdinfos)

    @classmethod
    def _sum_drm_fdinfos(cls, fdinfos: list[str]) -> dict[str, int | None]:
        """Per-PCI-device sum of DRM fdinfo contents, each client counted once."""
        usage: dict[str, int | None] = {}
        seen_clients: set[tuple[str, str, str]] = set()
        for content in fdinfos:
            client = cls._parse_drm_fdinfo(content)
            if client is None:
                continue
            if client["client_id"] is not None:
                key = (client["driver"], client["pdev"], client["client_id"])
                if key in seen_clients:
                    continue
                seen_clients.add(key)
            used = cls._drm_client_used_bytes(client)
            if used is None:
                usage.setdefault(client["pdev"], None)
            else:
                usage[client["pdev"]] = (usage.get(client["pdev"]) or 0) + used
        return usage

    _DRM_VENDORS = {"0x8086": "intel", "0x1002": "amd"}  # NVIDIA comes from NVML

    def _linux_drm_adapters(self) -> list[dict[str, Any]]:
        """
        Intel and AMD display adapters in DRM sysfs, in card order.

        For listing a card no torch build here can see. The name comes from lspci when it is
        installed (sysfs has only PCI ids); otherwise the vendor and PCI address stand in.
        """
        adapters: list[dict[str, Any]] = []
        seen: set[str] = set()
        for card in sorted(self._DRM_ROOT.glob("card[0-9]*")):
            if "-" in card.name:  # connectors (card1-DP-1) share the card's device
                continue
            device = card / "device"
            try:
                vendor = self._DRM_VENDORS.get((device / "vendor").read_text().strip().lower())
                pdev = device.resolve().name.lower()
            except OSError:
                continue
            if vendor is None or pdev in seen:
                continue
            seen.add(pdev)
            adapters.append(
                {
                    "pdev": pdev,
                    "vendor": vendor,
                    "name": self._lspci_name(pdev) or f"{vendor.capitalize()} GPU ({pdev})",
                    "total_bytes": self._linux_card_vram_bytes(device),
                }
            )
        return adapters

    @staticmethod
    def _lspci_name(pdev: str) -> str | None:
        """The vendor and device name lspci gives a PCI address, or None without lspci."""
        try:
            out = subprocess.check_output(
                ["lspci", "-mm", "-s", pdev], text=True, timeout=_PROBE_TIMEOUT_SEC
            )
        except (OSError, subprocess.SubprocessError):
            return None
        # 03:00.0 "VGA compatible controller" "Intel Corporation" "Battlemage G21 [Arc B580]" ...
        fields = re.findall(r'"([^"]*)"', out)
        if len(fields) < 3 or not fields[2]:
            return None
        return f"{fields[1]} {fields[2]}".strip()

    def _match_linux_xpu_pdev(self, is_integrated: bool) -> str | None:
        """
        PCI address of the Intel card behind one torch.xpu device, or None if ambiguous.

        torch.xpu does not report a PCI address, so it is matched by elimination: the
        only Intel card, or else the only one whose kind (integrated or not) agrees.
        Two cards of the same kind cannot be told apart, and guessing would attribute
        one card's usage to the other.
        """
        cards: list[tuple[str, int]] = []
        for card in sorted(self._DRM_ROOT.glob("card[0-9]*")):
            device = card / "device"
            try:
                if (device / "vendor").read_text().strip().lower() != "0x8086":
                    continue
                cards.append((device.resolve().name.lower(), self._linux_card_vram_bytes(device)))
            except OSError:
                continue
        if len(cards) == 1:
            return cards[0][0]
        same_kind = [pdev for pdev, vram in cards if (vram == 0) == is_integrated]
        return same_kind[0] if len(same_kind) == 1 else None

    @staticmethod
    def _parse_windows_process_gpu_memory(
        dedicated_rows: list[tuple[str, float]],
        shared_rows: list[tuple[str, float]],
        pids: set[int],
    ) -> dict[str, dict[str, int]]:
        """
        Sum the "GPU Process Memory" PDH rows of the given processes, per adapter LUID.

        Instance names look like ``pid_1234_luid_0x00000000_0x0000d1f5_phys_0``.
        """
        by_luid: dict[str, dict[str, int]] = {}
        pattern = re.compile(r"pid_(\d+)_(luid_0x[0-9a-fA-F]+_0x[0-9a-fA-F]+)")
        for kind, rows in (("dedicated", dedicated_rows), ("shared", shared_rows)):
            for name, value in rows:
                m = pattern.search(name)
                if m is None or int(m.group(1)) not in pids:
                    continue
                record = by_luid.setdefault(m.group(2).lower(), {"dedicated": 0, "shared": 0})
                record[kind] += int(max(0.0, value))
        return by_luid

    def _get_windows_process_gpu_memory_by_luid(
        self, pids: set[int]
    ) -> dict[str, dict[str, int]] | None:
        """
        Per-adapter dedicated/shared GPU memory of the given processes (Task Manager's source).

        None when PDH cannot provide the counters, as distinct from {} for "nothing held".
        """
        if os.name != "nt" or not self._init_windows_igpu_usage_monitor():
            return None
        if self._process_dedicated_counter is None and self._process_shared_counter is None:
            return None
        try:
            self._igpu_pdh.PdhCollectQueryData(self._igpu_query)
        except Exception:
            return None
        return self._parse_windows_process_gpu_memory(
            self._read_pdh_counter_array(self._process_dedicated_counter),
            self._read_pdh_counter_array(self._process_shared_counter),
            pids,
        )

    @staticmethod
    def _windows_adapter_luid(
        adapters: list[dict[str, Any]], name: str, vendor_id: int
    ) -> str | None:
        """LUID of the one DXGI adapter with this vendor and name; None if absent or ambiguous."""
        needle = str(name).strip().lower()
        matches = [
            a
            for a in adapters
            if int(a.get("vendor_id", 0) or 0) == vendor_id
            and str(a.get("name", "")).strip().lower() == needle
        ]
        if len(matches) != 1:
            return None  # two identical cards cannot be told apart by name
        luid = str(matches[0].get("luid", "")).lower()
        return luid if luid.startswith("luid_") else None

    def _nvidia_tree_used_bytes(
        self,
        nvml_bytes: int,
        nvml_unknown: bool,
        name: str,
        windows_dxgi_adapters: list[dict[str, Any]],
        windows_process_gpu: dict[str, dict[str, int]] | None,
    ) -> int | None:
        """
        This service tree's memory on one NVIDIA card, or None when it cannot be known.

        Under WDDM -- every GeForce on Windows -- the driver gives NVML no per-process
        memory: pynvml reports None and nvidia-smi "[N/A]". Summing those used to fail and
        land on 0, which read as an idle card. Task Manager's PDH counters do have it, per
        adapter LUID, so on Windows they answer for a card that is a DXGI adapter. A TCC
        card is not one, and there NVML's own per-process figure is the answer.
        """
        if os.name == "nt":
            luid = self._windows_adapter_luid(windows_dxgi_adapters, name, 0x10DE)
            if luid is not None:
                used = self._process_gpu_used_bytes(False, None, windows_process_gpu, luid)
                if used is not None:
                    return used
        return None if nvml_unknown else nvml_bytes

    def _process_gpu_used_bytes(
        self,
        is_integrated: bool,
        linux_usage: dict[str, int | None] | None,
        windows_usage: dict[str, dict[str, int]] | None,
        windows_luid: str | None = None,
    ) -> int | None:
        """
        This service tree's memory on one Intel XPU or Windows adapter, or None if unknowable.

        Zero is a real answer (the tree has nothing on the card); None means the OS
        could not say, and the caller must not print it as zero.
        """
        if os.name == "nt":
            if windows_usage is None or windows_luid is None:
                return None
            record = windows_usage.get(windows_luid, {"dedicated": 0, "shared": 0})
            # Same rule as Linux: on a discrete card only its own memory counts.
            if is_integrated:
                return record["dedicated"] + record["shared"]
            return record["dedicated"]
        if linux_usage is None:
            return None
        pdev = self._match_linux_xpu_pdev(is_integrated)
        if pdev is None:
            return None
        return linux_usage.get(pdev, 0)

    @staticmethod
    def _get_visible_gpu_tokens() -> list[str]:
        """Return visible GPU tokens from CUDA/NVIDIA environment variables."""
        raw_value = os.getenv("CUDA_VISIBLE_DEVICES") or os.getenv("NVIDIA_VISIBLE_DEVICES") or ""
        raw_value = raw_value.strip()
        if not raw_value or raw_value.lower() in {"all", "void", "none"}:
            return []
        return [token.strip() for token in raw_value.split(",") if token.strip()]

    def _get_torch_physical_gpu_index_map(
        self, physical_gpu_uuids: dict[int, str] | None = None
    ) -> dict[int, int]:
        """Map torch logical device indices to physical GPU indices."""
        visible_tokens = self._get_visible_gpu_tokens()
        if not visible_tokens:
            return {}

        logical_to_physical: dict[int, int] = {}
        normalized_uuid_map = {
            str(uuid_value).strip().lower(): index
            for index, uuid_value in (physical_gpu_uuids or {}).items()
            if uuid_value is not None
        }

        for logical_index, token in enumerate(visible_tokens):
            if token.isdigit():
                logical_to_physical[logical_index] = int(token)
                continue

            normalized_token = token.lower()
            if normalized_token.startswith("gpu-"):
                physical_index = normalized_uuid_map.get(normalized_token)
                if physical_index is not None:
                    logical_to_physical[logical_index] = physical_index

        return logical_to_physical

    def _get_torch_cuda_process_memory_map(
        self, physical_gpu_uuids: dict[int, str] | None = None
    ) -> dict[int, int]:
        """
        Best-effort current-process CUDA memory by device, in bytes.

        Uses torch allocator stats as a fallback when NVML/nvidia-smi per-process
        accounting is unavailable inside containers.
        """
        try:
            import torch
        except Exception:
            return {}

        try:
            if not hasattr(torch, "cuda") or not torch.cuda.is_available():
                return {}
        except Exception:
            return {}

        memory_by_index: dict[int, int] = {}
        logical_to_physical = self._get_torch_physical_gpu_index_map(physical_gpu_uuids)
        try:
            device_count = int(torch.cuda.device_count() or 0)
        except Exception:
            return {}

        for index in range(device_count):
            try:
                reserved = int(torch.cuda.memory_reserved(index) or 0)
            except Exception:
                reserved = 0
            try:
                allocated = int(torch.cuda.memory_allocated(index) or 0)
            except Exception:
                allocated = 0

            used_bytes = max(reserved, allocated)
            if used_bytes > 0:
                physical_index = logical_to_physical.get(index, index)
                memory_by_index[physical_index] = max(
                    memory_by_index.get(physical_index, 0), used_bytes
                )

        return memory_by_index

    def get_own_cuda_memory_by_gpu(self) -> dict[int, int]:
        """
        This process's torch CUDA memory per physical GPU index, in bytes.

        What a non-sampling training rank reports for ``get_gpu_resource(peer_cuda_memory=)``.
        Empty when torch has no CUDA. The figure is the allocator's reserved memory, so it
        leaves out the CUDA context (about 0.5 GB per card), like the existing fallback.
        """
        uuids: dict[int, str] = {}
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            try:
                uuids = self._get_nvml_gpu_uuid_map(pynvml, pynvml.nvmlDeviceGetCount())
            finally:
                pynvml.nvmlShutdown()
        except Exception:
            pass
        return self._get_torch_cuda_process_memory_map(uuids)

    @staticmethod
    def _get_nvml_gpu_uuid_map(pynvml_module: Any, count: int) -> dict[int, str]:  # noqa: ANN401 - pynvml module handle, duck-typed
        """Return physical GPU index to UUID map from NVML."""
        uuid_map = {}
        for index in range(count):
            try:
                handle = pynvml_module.nvmlDeviceGetHandleByIndex(index)
                uuid_bytes = pynvml_module.nvmlDeviceGetUUID(handle)
                uuid_map[index] = (
                    uuid_bytes.decode("utf-8") if isinstance(uuid_bytes, bytes) else str(uuid_bytes)
                )
            except Exception:
                continue
        return uuid_map

    @staticmethod
    def _get_nvidia_smi_gpu_uuid_map() -> dict[int, str]:
        """Return physical GPU index to UUID map from nvidia-smi."""
        uuid_map = {}
        try:
            u_cmd = ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"]
            u_out = subprocess.check_output(
                u_cmd, stderr=subprocess.STDOUT, text=True, timeout=_PROBE_TIMEOUT_SEC
            )
        except Exception:
            return uuid_map

        for line in u_out.splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) < 2:
                continue
            try:
                uuid_map[int(parts[0])] = parts[1]
            except (TypeError, ValueError):
                continue
        return uuid_map

    def _init_windows_igpu_usage_monitor(self) -> bool:
        """Initialize Windows PDH GPU monitoring (wildcard counter enumeration, same source as Task Manager)."""
        if os.name != "nt":
            return False
        if self._igpu_pdh is not None and self._igpu_query is not None:
            return True

        try:
            pdh = ctypes.windll.pdh
            query = ctypes.c_void_p()
            if pdh.PdhOpenQueryW(None, 0, ctypes.byref(query)) != 0:
                return False

            def _add_counter(path: str) -> ctypes.c_void_p | None:
                counter = ctypes.c_void_p()
                ret = pdh.PdhAddEnglishCounterW(query, path, 0, ctypes.byref(counter))
                if ret == 0:
                    return counter
                return None

            # Use a wildcard counter directly; all instances are read later via PdhGetFormattedCounterArrayW
            engine_counter = _add_counter(r"\GPU Engine(*)\Utilization Percentage")
            shared_counter = _add_counter(r"\GPU Adapter Memory(*)\Shared Usage")
            dedicated_counter = _add_counter(r"\GPU Adapter Memory(*)\Dedicated Usage")
            # Per process, for scope=process; instances are pid_<PID>_luid_<LUID>_phys_<N>.
            process_dedicated_counter = _add_counter(r"\GPU Process Memory(*)\Dedicated Usage")
            process_shared_counter = _add_counter(r"\GPU Process Memory(*)\Shared Usage")

            if engine_counter is None and shared_counter is None and dedicated_counter is None:
                try:
                    pdh.PdhCloseQuery(query)
                except Exception:
                    pass
                return False

            # prime counters
            pdh.PdhCollectQueryData(query)
            time.sleep(0.2)
            pdh.PdhCollectQueryData(query)

            self._igpu_pdh = pdh
            self._igpu_query = query
            self._igpu_engine_counter = engine_counter
            self._igpu_shared_counter = shared_counter
            self._igpu_dedicated_counter = dedicated_counter
            self._process_dedicated_counter = process_dedicated_counter
            self._process_shared_counter = process_shared_counter
            return True
        except Exception:
            return False

    def _read_pdh_counter_array(self, counter: ctypes.c_void_p | None) -> list[tuple[str, float]]:
        """Read every instance value of a wildcard counter, returning [(instance_name, value), ...]."""
        if counter is None:
            return []
        try:
            buf_size = ctypes.c_ulong(0)
            item_count = ctypes.c_ulong(0)
            ret = self._igpu_pdh.PdhGetFormattedCounterArrayW(
                counter,
                PDH_FMT_DOUBLE,
                ctypes.byref(buf_size),
                ctypes.byref(item_count),
                None,
            )

            if (ret & 0xFFFFFFFF) not in (0, PDH_MORE_DATA):
                return []

            if buf_size.value <= 0 or item_count.value <= 0:
                return []

            raw_buf = ctypes.create_string_buffer(buf_size.value)
            ret2 = self._igpu_pdh.PdhGetFormattedCounterArrayW(
                counter,
                PDH_FMT_DOUBLE,
                ctypes.byref(buf_size),
                ctypes.byref(item_count),
                ctypes.cast(raw_buf, ctypes.POINTER(_PDH_FMT_COUNTERVALUE_ITEM_W)),
            )
            if (ret2 & 0xFFFFFFFF) != 0:
                return []

            arr_ptr = ctypes.cast(raw_buf, ctypes.POINTER(_PDH_FMT_COUNTERVALUE_ITEM_W))
            out = []
            for i in range(int(item_count.value)):
                item = arr_ptr[i]
                try:
                    name = str(item.szName or "")
                    val = float(item.FmtValue.doubleValue)
                    out.append((name, val))
                except Exception:
                    continue
            return out
        except Exception:
            return []

    def _get_windows_gpu_pdh_snapshot(self) -> dict[str, dict[str, float]]:
        """Return util/shared/dedicated per LUID (same source as Task Manager)."""
        if os.name != "nt":
            return {}
        if not self._init_windows_igpu_usage_monitor():
            return {}

        try:
            self._igpu_pdh.PdhCollectQueryData(self._igpu_query)
        except Exception:
            return {}

        by_luid = {}

        def _get_luid_record(instance_name: str) -> dict[str, float]:
            m = re.search(r"(luid_0x[0-9a-fA-F]+_0x[0-9a-fA-F]+)", instance_name)
            luid = m.group(1).lower() if m else "unknown"
            return by_luid.setdefault(
                luid, {"util_percent": 0.0, "shared_used_bytes": 0.0, "dedicated_used_bytes": 0.0}
            )

        # GPU Util: take the max engine utilization per LUID (the busiest-engine logic Task Manager uses)
        for name, v in self._read_pdh_counter_array(self._igpu_engine_counter):
            if v is not None:
                cur = _get_luid_record(name)
                cur["util_percent"] = max(cur["util_percent"], min(100.0, v))

        # Shared/Dedicated Usage: Bytes
        for name, v in self._read_pdh_counter_array(self._igpu_shared_counter):
            if v is not None:
                _get_luid_record(name)["shared_used_bytes"] += max(0.0, v)

        for name, v in self._read_pdh_counter_array(self._igpu_dedicated_counter):
            if v is not None:
                _get_luid_record(name)["dedicated_used_bytes"] += max(0.0, v)

        return by_luid

    def _get_windows_igpu_util_percent(self) -> float | None:
        """Read Windows Intel iGPU utilization (%)."""
        snap = self._get_windows_gpu_pdh_snapshot()
        if not snap:
            return None
        try:
            return round(max(v.get("util_percent", 0.0) for v in snap.values()), 2)
        except Exception:
            return None

    def _get_windows_igpu_memory_usage_bytes(self) -> tuple[int | None, int | None]:
        """Return (shared_bytes, dedicated_bytes)."""
        snap = self._get_windows_gpu_pdh_snapshot()
        if not snap:
            return None, None
        try:
            shared = sum(float(v.get("shared_used_bytes", 0.0)) for v in snap.values())
            dedicated = sum(float(v.get("dedicated_used_bytes", 0.0)) for v in snap.values())
            return int(max(0.0, shared)), int(max(0.0, dedicated))
        except Exception:
            return None, None

    def _normalize_windows_luid(self, luid_value: int | None) -> str:
        try:
            if luid_value is None:
                return "unknown"
            raw = int(luid_value) & 0xFFFFFFFFFFFFFFFF
            low = raw & 0xFFFFFFFF
            high = (raw >> 32) & 0xFFFFFFFF
            return f"luid_0x{high:08x}_0x{low:08x}".lower()
        except Exception:
            return "unknown"

    def _split_windows_luid(self, luid_value: int) -> "_LUID | None":
        try:
            raw = int(luid_value) & 0xFFFFFFFFFFFFFFFF
            low = raw & 0xFFFFFFFF
            high = (raw >> 32) & 0xFFFFFFFF
            if high >= 0x80000000:
                high -= 0x100000000
            return _LUID(low, high)
        except Exception:
            return None

    def _get_windows_video_memory_usage_bytes(self, luid_value: int) -> int | None:
        """Get the current adapter's live video memory usage via D3DKMT (local + non-local)."""
        if os.name != "nt":
            return None

        luid = self._split_windows_luid(luid_value)
        if luid is None:
            return None

        try:
            gdi32 = ctypes.windll.gdi32
            query_fn = getattr(gdi32, "D3DKMTQueryVideoMemoryInfo", None)
            if query_fn is None:
                return None

            query_fn.argtypes = [ctypes.POINTER(_D3DKMT_QUERYVIDEOMEMORYINFO)]
            query_fn.restype = ctypes.c_long

            total_used = 0
            for segment_group in (0, 1):
                query = _D3DKMT_QUERYVIDEOMEMORYINFO()
                query.AdapterLuid = luid
                query.NodeOrdinal = 0
                query.PhysicalAdapterIndex = 0
                query.MemorySegmentGroup = segment_group
                status = query_fn(ctypes.byref(query))
                if status == 0:
                    total_used += int(query.CurrentUsage or 0)

            return max(0, total_used)
        except Exception:
            return None

    def _get_windows_dxgi_adapters(self) -> list[dict[str, Any]]:
        """Enumerate Windows DXGI adapters and return the system-level GPU list."""
        if os.name != "nt":
            return []

        adapters = []
        try:
            dxgi = ctypes.windll.dxgi
            create_factory = dxgi.CreateDXGIFactory1
            create_factory.argtypes = [ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)]

            iid_factory1 = _GUID(
                0x770AAE78,
                0xF26F,
                0x4DBA,
                (0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87),
            )

            factory = ctypes.c_void_p()
            if (
                create_factory(ctypes.byref(iid_factory1), ctypes.byref(factory)) != 0
                or not factory.value
            ):
                return []

            enum_adapters_type = ctypes.WINFUNCTYPE(
                ctypes.c_long, ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)
            )
            get_desc_type = ctypes.WINFUNCTYPE(
                ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_DXGI_ADAPTER_DESC)
            )
            release_type = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)

            p_factory = ctypes.cast(factory, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))
            enum_adapters = ctypes.cast(p_factory[0][12], enum_adapters_type)
            release_factory = ctypes.cast(p_factory[0][2], release_type)

            try:
                idx = 0
                adapter = ctypes.c_void_p()
                while enum_adapters(factory, idx, ctypes.byref(adapter)) == 0:
                    p_adapter = None
                    try:
                        p_adapter = ctypes.cast(
                            adapter, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))
                        )
                        get_desc = ctypes.cast(p_adapter[0][8], get_desc_type)
                        release_adapter = ctypes.cast(p_adapter[0][2], release_type)

                        desc = _DXGI_ADAPTER_DESC()
                        if get_desc(adapter, ctypes.byref(desc)) == 0:
                            name = str(desc.Description or "").strip()
                            if name:
                                dedicated_bytes = int(getattr(desc, "DedicatedVideoMemory", 0) or 0)
                                dedicated_system_bytes = int(
                                    getattr(desc, "DedicatedSystemMemory", 0) or 0
                                )
                                shared_bytes = int(getattr(desc, "SharedSystemMemory", 0) or 0)
                                adapters.append(
                                    {
                                        "index": idx,
                                        "name": name,
                                        "vendor_id": int(getattr(desc, "VendorId", 0) or 0),
                                        "dedicated_video_bytes": dedicated_bytes,
                                        "dedicated_system_bytes": dedicated_system_bytes,
                                        "shared_system_bytes": shared_bytes,
                                        "total_taskmgr_bytes": max(
                                            0, dedicated_bytes + shared_bytes
                                        ),
                                        "raw_luid": int(getattr(desc, "AdapterLuid", 0) or 0),
                                        "luid": self._normalize_windows_luid(
                                            getattr(desc, "AdapterLuid", 0)
                                        ),
                                    }
                                )
                    finally:
                        if p_adapter is not None:
                            try:
                                release_adapter(adapter)
                            except Exception:
                                pass
                    idx += 1
            finally:
                try:
                    release_factory(factory)
                except Exception:
                    pass
        except Exception:
            return []

        return adapters

    # An adapter with essentially no dedicated video memory is drawing its
    # "VRAM" from system RAM. Discrete cards -- including a discrete Intel Arc --
    # report their real framebuffer here, so this must key on DedicatedVideoMemory
    # rather than on the vendor name.
    _INTEGRATED_DEDICATED_MAX_BYTES = 1 << 30  # 1 GiB

    # A device whose reported memory is this large a share of system RAM is not
    # holding a framebuffer, it is borrowing DRAM. Only used when neither of the
    # precise checks is available (WSL exposes /dev/dxg but no DRM VRAM nodes).
    # Kept well above any plausible real card: 48 GB in a 128 GB box is 37%.
    _INTEGRATED_RAM_SHARE = 0.45

    def _adapter_is_integrated(self, name: str, total_bytes: int | None = None) -> bool:
        """
        True when this adapter's memory is system RAM rather than its own VRAM.

        Three layers, most precise first, because getting this wrong in either
        direction is costly: calling a discrete Arc "integrated" would hide a real
        load target, and calling an iGPU discrete is the bug this exists to stop.
        """
        if os.name == "nt":
            return self._windows_adapter_is_integrated(name)
        linux_verdict = self._linux_device_is_integrated(name, total_bytes)
        if linux_verdict is not None:
            return linux_verdict
        return self._memory_share_suggests_integrated(total_bytes)

    # PCI vendor IDs, as DXGI reports them.
    _PCI_VENDORS = {0x10DE: "nvidia", 0x8086: "intel", 0x1002: "amd"}

    def _describe_dxgi_adapter(self, adapter: dict[str, Any]) -> tuple[str, bool]:
        """
        Vendor and integration verdict for one DXGI adapter record.

        Separate from the enumeration loop so it can be tested without a specific
        torch build: which loop emits the Intel adapter depends on whether
        torch.xpu is present, and only one of the two runs on any given install.
        """
        vendor = self._PCI_VENDORS.get(int(adapter.get("vendor_id", 0) or 0), "unknown")
        dedicated = int(adapter.get("dedicated_video_bytes", 0) or 0)
        shared = int(adapter.get("shared_system_bytes", 0) or 0)
        return vendor, dedicated <= self._INTEGRATED_DEDICATED_MAX_BYTES < shared

    def _windows_adapter_is_integrated(self, name: str) -> bool:
        """True when the named DXGI adapter has no meaningful dedicated VRAM."""
        if os.name != "nt" or not name:
            return False
        needle = str(name).strip().lower()
        for adapter in self._get_windows_dxgi_adapters():
            if str(adapter.get("name", "")).strip().lower() != needle:
                continue
            dedicated = int(adapter.get("dedicated_video_bytes", 0) or 0)
            shared = int(adapter.get("shared_system_bytes", 0) or 0)
            return dedicated <= self._INTEGRATED_DEDICATED_MAX_BYTES < shared
        return False

    # Where the kernel publishes a card's own memory size. A discrete card has one
    # of these; an integrated one has none, because it has no local memory to size.
    _LINUX_VRAM_NODES = (
        "mem_info_vram_total",  # amdgpu
        "lmem_total_bytes",  # i915, discrete (DG2 / Arc)
        "tile0/physical_vram_size_bytes",  # xe
    )
    # The names above are a fast path, not the authority. Drivers rename these nodes
    # between releases and each new one arrives with its own spelling, so a card whose
    # framebuffer is published under an unlisted name would otherwise read as "no local
    # memory" -- indistinguishable from an iGPU. Match on shape as well: a byte count
    # whose node name carries one of these stems, at the device root or one level down
    # a tile. "gtt" and "system" are deliberately absent -- those size the system-RAM
    # aperture, so counting one would call an iGPU discrete, the very error this exists
    # to prevent.
    _LINUX_VRAM_STEMS = ("vram", "lmem", "local_mem")
    # Overridable so the branch can be tested against a synthetic tree; WSL has no
    # DRM cards at all, so real sysfs cannot exercise it on this machine.
    _DRM_ROOT = Path("/sys/class/drm")

    # How far a reported size may sit from a card's published framebuffer and still
    # be that card. The driver reserves a slice of VRAM before torch ever sees it,
    # so the two never match exactly; 15% covers that without being wide enough to
    # swallow the next size class up.
    _VRAM_MATCH_TOLERANCE = 0.15

    def _linux_card_vram_bytes(self, device: Path) -> int:
        """Size of one card's own video memory, or 0 when it has none to report."""
        for node in self._LINUX_VRAM_NODES:
            try:
                size = int((device / node).read_text().strip() or 0)
            except (OSError, ValueError):
                continue
            if size > 0:
                return size

        # Unlisted spelling: take any byte count the node shape allows. Two tiers,
        # because a driver publishes several sizes and only one of them is the
        # framebuffer. A name carrying "total" beats a usage sibling like amdgpu's
        # mem_info_vram_used, and within a tier the largest figure wins.
        #
        # Largest, not first-by-name: several nodes can carry "total", and the small
        # ones are windows onto the framebuffer rather than rivals to it -- amdgpu's
        # mem_info_vis_vram_total sizes the CPU-visible aperture, 256 MiB on a card
        # without resizable BAR. Ordering by name handed that one the answer, since
        # "vis_vram" precedes "vram", and the mixed-vendor branch below then matched
        # a 16 GiB card against 256 MiB and called it integrated. Local memory is
        # never smaller than a window onto it, so the largest figure is the real one.
        # Across tiles the largest is one tile, which is the same figure the listed
        # tile0 node yields, so the two lookups keep agreeing.
        totals: list[int] = []
        others: list[int] = []
        for stem in self._LINUX_VRAM_STEMS:
            for pattern in (f"*{stem}*", f"tile*/*{stem}*"):
                try:
                    matches = list(device.glob(pattern))
                except OSError:
                    continue
                for path in matches:
                    try:
                        size = int(path.read_text().strip() or 0)
                    except (OSError, ValueError, UnicodeDecodeError):
                        continue  # directory, non-numeric node, or unreadable
                    if size > 0:
                        (totals if "total" in path.name else others).append(size)
        return max(totals or others or [0])

    def _linux_device_is_integrated(self, name: str, total_bytes: int | None = None) -> bool | None:
        """
        Ask DRM sysfs. None when it cannot answer -- no sysfs (e.g. WSL), or no card
        of the vendor published a size this can read.

        Cards are matched by vendor, because torch.xpu's device string does not
        correspond to a card number. That is enough while a vendor's cards agree:
        either all of them publish local memory or none of them do.

        When they disagree -- a discrete Arc next to an Intel iGPU, both 0x8086 --
        the vendor no longer identifies the adapter, and answering from the first
        card that happened to have VRAM marked the iGPU discrete too. The reported
        size decides instead: a discrete card reports the framebuffer sysfs also
        publishes, while an iGPU reports a slice of system RAM that matches no
        card. Unknowable without a size, so an absent one abstains rather than
        guesses.
        """
        drm = self._DRM_ROOT
        if not drm.is_dir():
            return None
        vendor_id = {"intel": "0x8086", "amd": "0x1002", "nvidia": "0x10de"}.get(
            next((v for v in ("intel", "amd", "nvidia") if v in str(name).lower()), "")
        )
        # One entry per matching card, 0 for a card with no local memory.
        vram_sizes: list[int] = []
        for card in sorted(drm.glob("card[0-9]*")):
            device = card / "device"
            try:
                card_vendor = (device / "vendor").read_text().strip().lower()
            except OSError:
                continue
            if vendor_id and card_vendor != vendor_id:
                continue
            vram_sizes.append(self._linux_card_vram_bytes(device))

        if not vram_sizes:
            return None  # nothing of this vendor here; let the caller fall through
        discrete = [size for size in vram_sizes if size > 0]
        if not discrete:
            # No card of this vendor published a size. An iGPU looks exactly like
            # this -- but so does a discrete card whose driver names the node
            # something not listed above, or publishes it where this cannot read it,
            # and sysfs alone cannot tell those apart. Answering True decided it was
            # integrated and skipped the RAM-share fallback outright, hiding a real
            # load target; abstain and let that fallback answer from the size.
            return None
        if len(discrete) == len(vram_sizes):
            return False  # every card of this vendor has its own VRAM

        if not total_bytes or total_bytes <= 0:
            return None  # mixed vendor, nothing to match on -- abstain
        return not any(
            abs(total_bytes - size) <= size * self._VRAM_MATCH_TOLERANCE for size in discrete
        )

    def _memory_share_suggests_integrated(self, total_bytes: int | None) -> bool:
        """Last resort: memory that large a share of RAM is borrowed, not dedicated."""
        if not total_bytes or total_bytes <= 0:
            return False
        try:
            import psutil

            ram_total = psutil.virtual_memory().total
        except Exception:
            return False
        return bool(ram_total) and (total_bytes / ram_total) >= self._INTEGRATED_RAM_SHARE

    def _get_windows_dxgi_igpu_total_memory(self) -> int | None:
        """Get the Intel iGPU Task Manager max available memory via DXGI (Shared + Dedicated)."""
        for adapter in self._get_windows_dxgi_adapters():
            if "intel" in str(adapter.get("name", "")).lower():
                total_bytes = int(adapter.get("total_taskmgr_bytes", 0) or 0)
                if total_bytes > 0:
                    return total_bytes
        return None

    def _get_windows_memory_cached_bytes(self) -> int:
        try:
            import ctypes
            from ctypes import wintypes

            class PDH_FMT_COUNTERVALUE_LARGE(ctypes.Structure):
                _fields_ = [("CStatus", wintypes.DWORD), ("largeValue", ctypes.c_longlong)]

            # Windows-only API; this branch has no os.name guard pyright can narrow on
            pdh = ctypes.windll.pdh  # pyright: ignore[reportAttributeAccessIssue]
            q = wintypes.HANDLE()
            pdh.PdhOpenQueryW(None, 0, ctypes.byref(q))
            c1, c2, c3 = wintypes.HANDLE(), wintypes.HANDLE(), wintypes.HANDLE()
            pdh.PdhAddEnglishCounterW(
                q, r"\Memory\Standby Cache Reserve Bytes", 0, ctypes.byref(c1)
            )
            pdh.PdhAddEnglishCounterW(
                q, r"\Memory\Standby Cache Normal Priority Bytes", 0, ctypes.byref(c2)
            )
            pdh.PdhAddEnglishCounterW(q, r"\Memory\Standby Cache Core Bytes", 0, ctypes.byref(c3))
            pdh.PdhCollectQueryData(q)

            val1 = PDH_FMT_COUNTERVALUE_LARGE()
            val2 = PDH_FMT_COUNTERVALUE_LARGE()
            val3 = PDH_FMT_COUNTERVALUE_LARGE()

            pdh.PdhGetFormattedCounterValue(c1, 0x00000400, None, ctypes.byref(val1))
            pdh.PdhGetFormattedCounterValue(c2, 0x00000400, None, ctypes.byref(val2))
            pdh.PdhGetFormattedCounterValue(c3, 0x00000400, None, ctypes.byref(val3))

            cached_bytes = val1.largeValue + val2.largeValue + val3.largeValue
            pdh.PdhCloseQuery(q)
            return max(0, cached_bytes)
        except Exception:
            return 0

    def _close_windows_igpu_usage_monitor(self) -> None:
        if os.name != "nt":
            return
        try:
            if self._igpu_pdh is not None and self._igpu_query is not None:
                self._igpu_pdh.PdhCloseQuery(self._igpu_query)
        except Exception:
            pass
        finally:
            self._igpu_query = None
            self._igpu_engine_counter = None
            self._igpu_shared_counter = None
            self._igpu_dedicated_counter = None
            self._process_dedicated_counter = None
            self._process_shared_counter = None
            self._igpu_pdh = None

    def __del__(self) -> None:
        try:
            self._close_windows_igpu_usage_monitor()
        except Exception:
            pass

    def _get_xpu_memory_info(
        self,
        xpu_backend: Any,  # noqa: ANN401 - torch.xpu module varies across versions
        device_idx: int,
    ) -> tuple[int | None, int | None]:
        """Safely get XPU memory info, compatible with different torch.xpu API versions."""
        free_bytes = None
        total_bytes = None

        # 1) Prefer mem_get_info (argument types differ across versions)
        try:
            mem_get_info = getattr(xpu_backend, "mem_get_info", None)
            if callable(mem_get_info):
                for arg in (device_idx, f"xpu:{device_idx}"):
                    try:
                        # torch.xpu is duck-typed (Any); pin the tuple shape
                        free_bytes, total_bytes = cast(tuple[Any, Any], mem_get_info(arg))
                        if total_bytes is not None:
                            return free_bytes, total_bytes
                    except TypeError:
                        continue
                    except Exception:
                        break

                # Some versions only support the current device and take no arguments
                try:
                    if hasattr(xpu_backend, "device"):
                        with xpu_backend.device(device_idx):
                            free_bytes, total_bytes = cast(tuple[Any, Any], mem_get_info())
                    else:
                        free_bytes, total_bytes = cast(tuple[Any, Any], mem_get_info())
                    if total_bytes is not None:
                        return free_bytes, total_bytes
                except Exception:
                    pass
        except Exception:
            pass

        # 2) fallback: read total_memory from get_device_properties
        try:
            props = xpu_backend.get_device_properties(device_idx)
            total_bytes = getattr(props, "total_memory", None)
        except Exception:
            total_bytes = None

        # 3) fallback: estimate used from memory_stats, then derive free
        if total_bytes is not None:
            try:
                memory_stats = getattr(xpu_backend, "memory_stats", None)
                if callable(memory_stats):
                    stats: Any = memory_stats(device_idx)  # torch.xpu dict, duck-typed
                    used_bytes = stats.get("allocated_bytes.all.current")
                    if used_bytes is None:
                        used_bytes = stats.get("active_bytes.all.current")
                    if isinstance(used_bytes, (int, float)):
                        free_bytes = max(0, int(total_bytes) - int(used_bytes))
            except Exception:
                pass

        return free_bytes, total_bytes

    def _read_windows_cpu_ram_specs(self) -> dict[str, Any]:
        if self._windows_cpu_ram_spec_cache is not None:
            return self._windows_cpu_ram_spec_cache
        res: dict[str, Any] = {
            "model": None,
            "speed_mhz": None,
            "type": None,
            "manufacturer": None,
        }
        try:
            cmd = (
                "$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1;"
                "$mem = Get-CimInstance Win32_PhysicalMemory | Select-Object -First 1;"
                "@{Model=$cpu.Name; Speed=$mem.Speed; SMBIOS=$mem.SMBIOSMemoryType; "
                "Type=$mem.MemoryType; Mfg=$mem.Manufacturer} | ConvertTo-Json -Compress"
            )
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", cmd],
                text=True,
                timeout=_PROBE_TIMEOUT_SEC,
                creationflags=subprocess.CREATE_NO_WINDOW,  # pyright: ignore[reportAttributeAccessIssue]  # Windows-only flag
            )
            import json

            data = json.loads(out)
            res["model"] = str(data.get("Model", "")).strip() or None

            s = data.get("Speed")
            if s and str(s).isdigit():
                res["speed_mhz"] = int(s)

            mtype = str(data.get("SMBIOS", ""))
            if not mtype or mtype == "0" or mtype == "null":
                mtype = str(data.get("Type", ""))

            mem_type_map = _SMBIOS_MEMORY_TYPES
            if mtype in mem_type_map:
                res["type"] = mem_type_map[mtype]
            else:
                res["type"] = "Unknown"

            res["manufacturer"] = str(data.get("Mfg", "")).strip() or None
        except Exception:
            pass
        self._windows_cpu_ram_spec_cache = res
        return res

    def get_cpu_resource(self, mode: str, force_by_process: bool = False) -> CPUInfo:
        """Get CPU resources (Spec and Usage combined)."""
        # Initialize containers
        cpu_data = {}
        memory_data = {}

        if mode == "spec":
            # 1. CPU Spec
            try:
                import psutil  # type: ignore

                cpu_data["cores"] = psutil.cpu_count(logical=False)
                cpu_data["threads"] = psutil.cpu_count(logical=True)
                try:
                    freq = psutil.cpu_freq()
                    if freq:
                        cpu_data["max_frequency_mhz"] = round(freq.max, 2) if freq.max else None
                except Exception:
                    pass
            except Exception:
                pass

            # Architecture & Model
            try:
                import platform

                cpu_data["architecture"] = platform.machine()
                if platform.system() == "Windows":
                    win_specs = self._read_windows_cpu_ram_specs()
                    if win_specs.get("model"):
                        cpu_data["model"] = win_specs["model"]
                else:
                    # Try reading from /proc/cpuinfo
                    try:
                        with open("/proc/cpuinfo") as f:
                            for line in f:
                                if line.startswith("model name"):
                                    cpu_data["model"] = line.split(":", 1)[1].strip()
                                    break
                    except Exception:
                        pass

                    # Fallback lscpu
                    if not cpu_data.get("model"):
                        try:
                            lscpu_out = subprocess.check_output(
                                ["lscpu"], text=True, timeout=_PROBE_TIMEOUT_SEC
                            )
                            for line in lscpu_out.splitlines():
                                if "Model name:" in line:
                                    cpu_data["model"] = line.split(":", 1)[1].strip()
                        except Exception:
                            pass
            except Exception:
                pass

            # DRAM Spec
            try:
                import psutil  # type: ignore

                vm = psutil.virtual_memory()
                memory_data["total_gb"] = _bytes_to_gb(vm.total)
            except Exception:
                pass

            # dmidecode for DRAM modules (Linux), or CIM for Windows
            try:
                import platform

                if platform.system() == "Windows":
                    win_specs = self._read_windows_cpu_ram_specs()
                    if win_specs.get("speed_mhz"):
                        memory_data["speed_mhz"] = win_specs["speed_mhz"]
                    if win_specs.get("type"):
                        memory_data["type"] = win_specs["type"]

                    memory_data["modules"] = _read_windows_memory_modules() or [
                        {
                            "size": f"{memory_data.get('total_gb', 0)} GB",
                            "speed_mhz": memory_data.get("speed_mhz"),
                            "type": memory_data.get("type", "Unknown"),
                            "manufacturer": win_specs.get("manufacturer"),
                        }
                    ]
                elif udev_modules := _read_udev_memory_modules():
                    memory_data["modules"] = udev_modules
                    first = udev_modules[0]
                    if first.get("type"):
                        memory_data["type"] = first["type"]
                    if first.get("speed_mhz"):
                        memory_data["speed_mhz"] = first["speed_mhz"]
                else:
                    # Run dmidecode via sudo with -n (non-interactive) so it NEVER
                    # blocks waiting for a password on the controlling terminal, which
                    # would freeze the service. run_service.sh pre-authorizes sudo at
                    # startup so the credential is cached by the time we reach here; if
                    # it is not, sudo -n simply fails and we fall back to the note below.
                    # For a fully password-free setup, add a sudoers rule:
                    #   <service_user> ALL=(root) NOPASSWD: /usr/sbin/dmidecode -t memory
                    if os.geteuid() == 0:  # pyright: ignore[reportAttributeAccessIssue]  # POSIX-only; this branch runs on Linux
                        cmd = ["dmidecode", "-t", "memory"]
                    else:
                        cmd = ["sudo", "-n", "dmidecode", "-t", "memory"]
                    input_str = None

                    result = subprocess.run(
                        cmd, input=input_str, text=True, capture_output=True, timeout=5
                    )
                    if result.returncode == 0:
                        current_module = {}
                        modules = []
                        # Parse dmidecode output
                        for line in result.stdout.splitlines():
                            line = line.strip()
                            if line.startswith("Memory Device"):
                                if current_module.get("size"):
                                    modules.append(current_module)
                                current_module = {}
                            elif (
                                line.startswith("Size:")
                                and "No Module" not in line
                                and "Not Installed" not in line
                            ):
                                current_module["size"] = line.split(":", 1)[1].strip()
                            elif line.startswith("Type:") and "Unknown" not in line:
                                t = line.split(":", 1)[1].strip()
                                current_module["type"] = t
                                if not memory_data.get("type"):
                                    memory_data["type"] = t
                            elif line.startswith("Speed:") and ("MHz" in line or "MT/s" in line):
                                try:
                                    s = int(line.split(":", 1)[1].strip().split()[0])
                                    current_module["speed_mhz"] = s
                                    if not memory_data.get("speed_mhz"):
                                        memory_data["speed_mhz"] = s
                                except Exception:
                                    pass
                            elif line.startswith("Manufacturer:") and "No Module" not in line:
                                current_module["manufacturer"] = line.split(":", 1)[1].strip()
                        if current_module.get("size"):
                            modules.append(current_module)
                        memory_data["modules"] = modules
                    else:
                        memory_data["note"] = "Detailed info requires root (dmidecode)"
            except Exception:
                memory_data["note"] = "DRAM detection error/permission denied"

        elif mode == "usage":
            import psutil

            # CPU Usage (blocking call for interval to get accurate snapshot)
            try:
                cpu_data["cpu_util_percent"] = psutil.cpu_percent(interval=0.1)
            except Exception:
                pass

            # Memory Usage
            try:
                vm = psutil.virtual_memory()
                # psutil 'buffers' + 'cached' usually represents file-backed cache (including mmapped models)
                # Note: available includes cache, so total - available excludes cache.
                # To show cache explicitly, we can use buffers + cached if available, or approx (available - free)

                cached_bytes = getattr(vm, "cached", 0) + getattr(vm, "buffers", 0)
                # Fallback if specific attrs missing
                if cached_bytes == 0 and hasattr(vm, "available") and hasattr(vm, "free"):
                    if os.name == "nt":
                        cached_bytes = self._get_windows_memory_cached_bytes()
                    else:
                        cached_bytes = max(0, vm.available - vm.free)

                available_bytes = max(0, int(getattr(vm, "available", 0) or 0))
                total_bytes = max(0, int(getattr(vm, "total", 0) or 0))
                system_used_bytes = max(0, total_bytes - available_bytes)

                # Use psutil.available for DRAM free to avoid double-subtracting under heavy
                # cache / paging, which made used drop once a model exceeded physical memory.
                real_free = available_bytes

                memory_data = {
                    "total_gb": _bytes_to_gb(total_bytes),
                    "used_gb": _bytes_to_gb(system_used_bytes),
                    "free_gb": _bytes_to_gb(real_free),
                    "system_used_gb": _bytes_to_gb(system_used_bytes),
                    "cached_gb": _bytes_to_gb(cached_bytes),
                    "percent": round((system_used_bytes / total_bytes) * 100, 2)
                    if total_bytes
                    else None,
                }

                # The service tree (main + children) is only a breakdown reference unless
                # force_by_process asks for it as the primary DRAM used metric.
                try:
                    tree_gb = round(self._get_process_tree_memory_bytes() / 1024**3, 2)
                    if memory_data.get("used_gb") is not None:
                        memory_data["other_used_gb"] = round(
                            max(0.0, memory_data["used_gb"] - tree_gb), 2
                        )
                    else:
                        memory_data["other_used_gb"] = None

                    if force_by_process:
                        cgroup_memory = self.get_service_cgroup_memory()
                        if cgroup_memory is not None:
                            memory_data["app_cgroup_gb"] = _bytes_to_gb(cgroup_memory["current"])
                            for key in ("anon", "file", "shmem"):
                                if key in cgroup_memory:
                                    memory_data[f"app_{key}_gb"] = _bytes_to_gb(cgroup_memory[key])
                        memory_data["used_gb"] = tree_gb
                        memory_data["system_used_gb"] = tree_gb
                        memory_data["free_gb"] = round(
                            max(0.0, memory_data["total_gb"] - tree_gb), 2
                        )
                        memory_data["percent"] = (
                            round((tree_gb / memory_data["total_gb"]) * 100, 2)
                            if memory_data["total_gb"]
                            else None
                        )
                except Exception:
                    pass

            except Exception as e:
                memory_data["note"] = f"Error: {e}"

        # Construct final objects
        mem_info = MemoryInfo(**memory_data)
        return CPUInfo(
            model=cpu_data.get("model"),
            cores=cpu_data.get("cores"),
            threads=cpu_data.get("threads"),
            architecture=cpu_data.get("architecture"),
            max_frequency_mhz=cpu_data.get("max_frequency_mhz"),
            # Usage
            cpu_util_percent=cpu_data.get("cpu_util_percent"),
            dram=mem_info,
        )

    def get_gpu_resource(
        self,
        mode: str,
        force_by_process: bool = False,
        peer_cuda_memory: dict[int, int] | None = None,
    ) -> GPUResource:
        """
        Get the GPU list (Spec and Usage unified).

        ``peer_cuda_memory`` (physical GPU index -> bytes) is the torch allocator figure of
        processes outside this process tree that belong to the same job: the other ranks of a
        multi-GPU training run. It only fills the same fallback as this process's own torch
        figure, i.e. a card where per-process NVML found none of our PIDs. In a container
        NVML reports host PIDs, so it never matches and rank 0, the only rank that samples,
        used to report every other rank's card as 0 GB (F-0153).
        """
        gpus = []
        seen_gpu_names = set()

        windows_igpu_util = None
        windows_igpu_shared_bytes = None
        windows_igpu_dedicated_bytes = None
        windows_pdh_snapshot = {}
        windows_dxgi_adapters = []
        if mode == "usage" and os.name == "nt":
            try:
                windows_igpu_util = self._get_windows_igpu_util_percent()
                windows_igpu_shared_bytes, windows_igpu_dedicated_bytes = (
                    self._get_windows_igpu_memory_usage_bytes()
                )
                windows_pdh_snapshot = self._get_windows_gpu_pdh_snapshot()
            except Exception:
                pass
        if os.name == "nt":
            try:
                windows_dxgi_adapters = self._get_windows_dxgi_adapters()
            except Exception:
                windows_dxgi_adapters = []

        # Find process-tree PIDs
        pid_candidates = set()
        torch_pid_memory = {}
        # The tree's memory on adapters NVML does not cover; None where the OS cannot say.
        linux_process_drm: dict[str, int | None] | None = None
        windows_process_gpu: dict[str, dict[str, int]] | None = None
        if force_by_process:
            tree_pids = self._get_process_tree_pids()
            pid_candidates = self._expand_process_identity_set(tree_pids)
            if mode == "usage":
                try:
                    if os.name == "nt":
                        windows_process_gpu = self._get_windows_process_gpu_memory_by_luid(
                            tree_pids
                        )
                    else:
                        linux_process_drm = self._get_linux_process_drm_memory_by_pdev(tree_pids)
                except Exception:
                    pass

        # Try NVML
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            count = pynvml.nvmlDeviceGetCount()
            if force_by_process:
                physical_gpu_uuids = self._get_nvml_gpu_uuid_map(pynvml, count)
                torch_pid_memory = _add_cuda_memory(
                    self._get_torch_cuda_process_memory_map(physical_gpu_uuids), peer_cuda_memory
                )
            for i in range(count):
                h = pynvml.nvmlDeviceGetHandleByIndex(i)
                name_bytes = pynvml.nvmlDeviceGetName(h)
                name = name_bytes.decode("utf-8") if isinstance(name_bytes, bytes) else name_bytes
                mem = pynvml.nvmlDeviceGetMemoryInfo(h)
                # pynvml ctypes struct fields are runtime ints but loosely typed
                mem_total = cast(int, mem.total)
                mem_used = cast(int, mem.used)
                mem_free = cast(int, mem.free)

                temp = None
                gpu_util = None
                if mode == "usage":
                    try:
                        temp = pynvml.nvmlDeviceGetTemperature(h, 0)
                    except Exception:
                        pass
                    # Get GPU Utilization
                    try:
                        gpu_util = cast(int, pynvml.nvmlDeviceGetUtilizationRates(h).gpu)
                    except Exception:
                        pass

                total_gb = _bytes_to_gb(mem_total)
                used_gb = None
                free_gb = None
                percent = None
                if mode == "usage":
                    if force_by_process:
                        pid_gpu_mem: dict[int, int] = {}
                        nvml_unknown = False  # one of ours is listed without a figure (WDDM)
                        for list_procs in (
                            pynvml.nvmlDeviceGetComputeRunningProcesses,
                            pynvml.nvmlDeviceGetGraphicsRunningProcesses,
                        ):
                            try:
                                for p in list_procs(h):
                                    if p.pid not in pid_candidates:
                                        continue
                                    if p.usedGpuMemory is None:
                                        nvml_unknown = True
                                        continue
                                    pid_gpu_mem[p.pid] = max(
                                        pid_gpu_mem.get(p.pid, 0), int(p.usedGpuMemory)
                                    )
                            except Exception:
                                pass
                        used_bytes = self._nvidia_tree_used_bytes(
                            sum(pid_gpu_mem.values()),
                            nvml_unknown,
                            name,
                            windows_dxgi_adapters,
                            windows_process_gpu,
                        )
                        if used_bytes is not None and used_bytes <= 0:
                            used_bytes = int(torch_pid_memory.get(i, 0) or 0)
                        if used_bytes is not None:
                            used_gb = _bytes_to_gb(used_bytes)
                            free_gb = round(max(0.0, total_gb - used_gb), 2)
                            percent = round((used_bytes / mem_total) * 100, 1) if mem_total else 0.0
                    else:
                        used_gb = _bytes_to_gb(mem_used)
                        free_gb = _bytes_to_gb(mem_free)
                        percent = round((mem_used / mem_total) * 100, 1) if mem_total else 0.0

                gpus.append(
                    GPUInfo(
                        index=i,
                        name=name,
                        total_gb=total_gb,
                        used_gb=used_gb,
                        free_gb=free_gb,
                        percent=percent,
                        gpu_util=gpu_util,
                        temperature=temp,
                        vendor="nvidia",
                        is_integrated=False,
                        backend="cuda",
                        backend_index=i,
                    )
                )
                seen_gpu_names.add(str(name).strip().lower())
            pynvml.nvmlShutdown()
        except Exception:
            # Try nvidia-smi fallback
            try:
                cmd = [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,memory.used,temperature.gpu,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ]
                out = subprocess.check_output(
                    cmd, stderr=subprocess.STDOUT, text=True, timeout=_PROBE_TIMEOUT_SEC
                )

                # Fetch nvidia-smi process list if force_by_process is True
                pid_gpu_mem_by_idx = {}
                unknown_idx: set[int] = set()  # ours listed as "[N/A]" (WDDM)
                if mode == "usage" and force_by_process:
                    physical_gpu_uuids = self._get_nvidia_smi_gpu_uuid_map()
                    torch_pid_memory = _add_cuda_memory(
                        self._get_torch_cuda_process_memory_map(physical_gpu_uuids),
                        peer_cuda_memory,
                    )
                    try:
                        p_cmd = [
                            "nvidia-smi",
                            "--query-compute-apps=pid,used_memory,gpu_uuid",
                            "--format=csv,noheader,nounits",
                        ]
                        p_out = subprocess.check_output(p_cmd, stderr=subprocess.STDOUT, text=True)
                        uuid_to_idx = {
                            uuid_value: index for index, uuid_value in physical_gpu_uuids.items()
                        }

                        for p_line in p_out.splitlines():
                            p_parts = [pp.strip() for pp in p_line.split(",")]
                            if len(p_parts) >= 3:
                                p_pid = int(p_parts[0])
                                p_uuid = p_parts[2]
                                if p_pid not in pid_candidates:
                                    continue
                                gpu_idx = uuid_to_idx.get(p_uuid, 0)
                                try:
                                    p_mem = float(p_parts[1])  # in MB
                                except ValueError:
                                    unknown_idx.add(gpu_idx)
                                    continue
                                pid_gpu_mem_by_idx[gpu_idx] = (
                                    pid_gpu_mem_by_idx.get(gpu_idx, 0.0) + p_mem
                                )
                    except Exception:
                        pass

                for idx, line in enumerate(out.splitlines()):
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 2:
                        name = parts[0]
                        total = float(parts[1]) / 1024
                        used, temp_val, gpu_util = None, None, None
                        free, percent = None, None
                        if mode == "usage" and len(parts) >= 3:
                            if force_by_process:
                                tree_bytes = self._nvidia_tree_used_bytes(
                                    int(pid_gpu_mem_by_idx.get(idx, 0.0) * 1024**2),
                                    idx in unknown_idx,
                                    name,
                                    windows_dxgi_adapters,
                                    windows_process_gpu,
                                )
                                if tree_bytes is not None and tree_bytes <= 0:
                                    tree_bytes = int(torch_pid_memory.get(idx, 0) or 0)
                                used = tree_bytes / 1024**3 if tree_bytes is not None else None
                            else:
                                used = float(parts[2]) / 1024

                            if used is not None:
                                free = max(0.0, total - used)
                                percent = round(used / total * 100, 1) if total else 0.0

                            if len(parts) >= 4:
                                try:
                                    temp_val = float(parts[3])
                                except Exception:
                                    pass
                            if len(parts) >= 5:
                                try:
                                    gpu_util = float(parts[4])
                                except Exception:
                                    pass
                        gpus.append(
                            GPUInfo(
                                index=idx,
                                name=name,
                                total_gb=round(total, 2),
                                used_gb=round(used, 2) if used is not None else None,
                                free_gb=round(free, 2) if free is not None else None,
                                percent=percent,
                                gpu_util=gpu_util,
                                temperature=temp_val,
                                vendor="nvidia",
                                is_integrated=False,
                                backend="cuda",
                                backend_index=idx,
                            )
                        )
                        seen_gpu_names.add(str(name).strip().lower())
            except Exception:
                pass

        # Try Intel XPU (iGPU) via PyTorch oneAPI (Windows/Linux compatible)
        try:
            import torch  # type: ignore

            xpu_backend = getattr(torch, "xpu", None)
            xpu_available = False
            if xpu_backend is not None:
                try:
                    xpu_available = bool(xpu_backend.is_available())
                except Exception:
                    xpu_available = False

            # The `is not None` re-check is redundant at runtime (xpu_available
            # implies it) but lets the type checker narrow xpu_backend.
            if xpu_available and xpu_backend is not None:
                try:
                    xpu_count = int(xpu_backend.device_count())
                except Exception:
                    xpu_count = 1

                if xpu_count <= 0:
                    xpu_count = 1

                for i in range(xpu_count):
                    try:
                        name = xpu_backend.get_device_name(i)
                    except Exception:
                        name = f"Intel XPU {i}"

                    free_bytes, total_bytes = self._get_xpu_memory_info(xpu_backend, i)

                    # For Windows Intel iGPU, override with the more accurate Task Manager max memory capacity
                    if os.name == "nt" and "intel" in str(name).lower():
                        dxgi_total_bytes = self._get_windows_dxgi_igpu_total_memory()
                        if dxgi_total_bytes is not None and dxgi_total_bytes > 0:
                            total_bytes = dxgi_total_bytes

                    used_bytes = None
                    percent = None
                    used_candidates = []

                    # 1) Prefer total-free
                    if total_bytes is not None:
                        if free_bytes is not None:
                            used_candidates.append(max(0, int(total_bytes) - int(free_bytes)))

                    # 2) Supplement with torch.xpu allocator metrics (on some platforms mem_get_info does not reflect real model usage)
                    for fn_name in ("memory_allocated", "memory_reserved"):
                        try:
                            fn = getattr(xpu_backend, fn_name, None)
                            if not callable(fn):
                                continue

                            metric_val = None
                            for arg in (i, f"xpu:{i}", None):
                                try:
                                    metric_val = fn(arg) if arg is not None else fn()
                                    break
                                except TypeError:
                                    continue
                                except Exception:
                                    break

                            if isinstance(metric_val, (int, float)):
                                used_candidates.append(max(0, int(metric_val)))
                        except Exception:
                            pass

                    if used_candidates:
                        used_bytes = max(used_candidates)

                    if total_bytes is not None and used_bytes is not None:
                        # Shared-memory platforms may report more than total, so clamp percent
                        safe_used = (
                            min(int(used_bytes), int(total_bytes))
                            if total_bytes
                            else int(used_bytes)
                        )
                        percent = round((safe_used / total_bytes) * 100, 1) if total_bytes else None
                        if free_bytes is None:
                            free_bytes = max(0, int(total_bytes) - int(safe_used))

                    intel_gpu_util = None
                    xpu_luid = None
                    if mode == "usage" and os.name == "nt" and "intel" in str(name).lower():
                        intel_gpu_util = windows_igpu_util

                        # Match the DXGI adapter by name, not by xpu index —
                        # DXGI enumeration order need not match torch.xpu order,
                        # so indexing by i can read an unrelated adapter's memory.
                        _dxgi_adapters = self._get_windows_dxgi_adapters()
                        _intel_adapter = next(
                            (
                                a
                                for a in _dxgi_adapters
                                if "intel" in str(a.get("name", "")).lower()
                            ),
                            None,
                        )
                        if _intel_adapter is not None:
                            xpu_luid = self._normalize_windows_luid(
                                cast(int, _intel_adapter.get("raw_luid"))
                            )
                        dxgi_used_bytes = (
                            self._get_windows_video_memory_usage_bytes(
                                cast(int, _intel_adapter.get("raw_luid"))
                            )
                            if _intel_adapter is not None
                            else None
                        )
                        if isinstance(dxgi_used_bytes, int) and dxgi_used_bytes >= 0:
                            used_bytes = dxgi_used_bytes
                            if total_bytes is not None and total_bytes > 0:
                                safe_used = min(int(used_bytes), int(total_bytes))
                                percent = round((safe_used / total_bytes) * 100, 1)
                                free_bytes = max(0, int(total_bytes) - safe_used)

                        # If torch.xpu reports 0 memory, fall back to PDH shared+dedicated usage (same source as Task Manager)
                        shared_b = (
                            windows_igpu_shared_bytes
                            if isinstance(windows_igpu_shared_bytes, int)
                            else 0
                        )
                        dedicated_b = (
                            windows_igpu_dedicated_bytes
                            if isinstance(windows_igpu_dedicated_bytes, int)
                            else 0
                        )
                        pdh_used = shared_b + dedicated_b
                        if (used_bytes is None or used_bytes <= 0) and pdh_used > 0:
                            used_bytes = max(used_bytes or 0, pdh_used)
                            if total_bytes is not None and total_bytes > 0:
                                safe_used = min(int(used_bytes), int(total_bytes))
                                percent = round((safe_used / total_bytes) * 100, 1)
                                free_bytes = max(0, int(total_bytes) - safe_used)

                    xpu_integrated = self._adapter_is_integrated(name, total_bytes)
                    if mode == "usage" and force_by_process:
                        # Everything above measured the whole device; replace it.
                        used_bytes = self._process_gpu_used_bytes(
                            xpu_integrated, linux_process_drm, windows_process_gpu, xpu_luid
                        )
                        free_bytes, percent = None, None
                        if used_bytes is not None and total_bytes:
                            safe_used = min(int(used_bytes), int(total_bytes))
                            free_bytes = max(0, int(total_bytes) - safe_used)
                            percent = round((safe_used / total_bytes) * 100, 1)

                    gpus.append(
                        GPUInfo(
                            # Not the xpu loop index: NVML has already emitted its
                            # own 0..n-1, and reusing them here produced two
                            # entries both claiming index 0.
                            index=len(gpus),
                            name=name,
                            total_gb=_bytes_to_gb(total_bytes) if total_bytes else 0.0,
                            used_gb=_bytes_to_gb(used_bytes)
                            if mode == "usage" and used_bytes is not None
                            else None,
                            free_gb=_bytes_to_gb(free_bytes)
                            if mode == "usage" and free_bytes is not None
                            else None,
                            percent=percent if mode == "usage" else None,
                            gpu_util=intel_gpu_util if mode == "usage" else None,
                            temperature=None,
                            vendor="intel" if "intel" in str(name).lower() else "unknown",
                            is_integrated=xpu_integrated,
                            backend="xpu",
                            backend_index=i,
                        )
                    )
                    seen_gpu_names.add(str(name).strip().lower())
        except Exception:
            pass

        # Linux, no torch.xpu (a CUDA install, or none): an Intel or AMD card is still a card
        # llama.cpp's Vulkan build can run on, and a machine set up for one vendor may hold the
        # other (an RTX beside an Arc). Without this it was simply missing from the list, so
        # nothing could name it. Read from DRM sysfs, as DXGI fills the same gap on Windows.
        if os.name != "nt" and not any(g.backend == "xpu" for g in gpus):
            try:
                for adapter in self._linux_drm_adapters():
                    total_bytes = adapter["total_bytes"]
                    gpus.append(
                        GPUInfo(
                            index=len(gpus),
                            name=adapter["name"],
                            total_gb=_bytes_to_gb(total_bytes) if total_bytes else 0.0,
                            vendor=adapter["vendor"],
                            # No local memory published: an iGPU, as _linux_card_vram_bytes says
                            is_integrated=total_bytes == 0,
                        )
                    )
            except Exception:
                pass

        if os.name == "nt":
            try:
                next_index = len(gpus)
                for adapter in windows_dxgi_adapters:
                    adapter_name = str(adapter.get("name", "")).strip()
                    adapter_key = adapter_name.lower()
                    if not adapter_name or adapter_key in seen_gpu_names:
                        continue
                    if "microsoft basic render driver" in adapter_key:
                        continue

                    vendor_id = int(adapter.get("vendor_id", 0) or 0)
                    # NVIDIA is already handled by NVML / nvidia-smi; fill in Intel/other Windows adapters here.
                    if vendor_id == 0x10DE:
                        continue

                    total_bytes = int(adapter.get("total_taskmgr_bytes", 0) or 0)
                    used_bytes = None
                    free_bytes = None
                    percent = None
                    gpu_util = None

                    if mode == "usage":
                        luid = str(adapter.get("luid", "unknown")).lower()
                        pdh_row = (
                            windows_pdh_snapshot.get(luid, {})
                            if isinstance(windows_pdh_snapshot, dict)
                            else {}
                        )
                        used_bytes = self._get_windows_video_memory_usage_bytes(
                            cast(int, adapter.get("raw_luid"))
                        )
                        if not isinstance(used_bytes, int) or used_bytes < 0:
                            shared_used = int(float(pdh_row.get("shared_used_bytes", 0.0) or 0.0))
                            dedicated_used = int(
                                float(pdh_row.get("dedicated_used_bytes", 0.0) or 0.0)
                            )
                            used_bytes = max(0, shared_used + dedicated_used)

                        if total_bytes > 0:
                            safe_used = min(used_bytes, total_bytes)
                            free_bytes = max(0, total_bytes - safe_used)
                            percent = round((safe_used / total_bytes) * 100, 1)

                        util_val = pdh_row.get("util_percent")
                        if isinstance(util_val, (int, float)):
                            gpu_util = round(float(util_val), 2)

                    _vendor, _integrated = self._describe_dxgi_adapter(adapter)
                    if mode == "usage" and force_by_process:
                        used_bytes = self._process_gpu_used_bytes(
                            _integrated, None, windows_process_gpu, luid
                        )
                        free_bytes, percent = None, None
                        if used_bytes is not None and total_bytes > 0:
                            safe_used = min(used_bytes, total_bytes)
                            free_bytes = max(0, total_bytes - safe_used)
                            percent = round((safe_used / total_bytes) * 100, 1)
                    gpus.append(
                        GPUInfo(
                            index=next_index,
                            name=adapter_name,
                            total_gb=_bytes_to_gb(total_bytes) if total_bytes else 0.0,
                            used_gb=_bytes_to_gb(used_bytes)
                            if mode == "usage" and used_bytes is not None
                            else None,
                            free_gb=_bytes_to_gb(free_bytes)
                            if mode == "usage" and free_bytes is not None
                            else None,
                            percent=percent if mode == "usage" else None,
                            gpu_util=gpu_util if mode == "usage" else None,
                            temperature=None,
                            vendor=_vendor,
                            is_integrated=_integrated,
                        )
                    )
                    seen_gpu_names.add(adapter_key)
                    next_index += 1
            except Exception:
                pass

        return GPUResource(available=len(gpus) > 0, gpus=gpus)

    def _read_windows_disk_specs(self) -> list[DiskDevice]:
        if self._windows_disk_spec_cache is not None:
            return self._windows_disk_spec_cache
        devices = []
        try:
            import json

            out = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "Get-PhysicalDisk | Select-Object DeviceId, Model, Size, MediaType | ConvertTo-Json -Compress",
                ],
                text=True,
                creationflags=subprocess.CREATE_NO_WINDOW,  # pyright: ignore[reportAttributeAccessIssue]  # Windows-only flag
            )
            data = json.loads(out)
            if isinstance(data, dict):
                data = [data]
            for dev in data:
                model_val = str(dev.get("Model", "")).strip()
                if model_val.startswith("T7P5"):
                    model_val = "TRUSTA-" + model_val

                size_bytes = dev.get("Size")
                size_str = f"{round(size_bytes / (1024**3), 1)}G" if size_bytes else "Unknown"

                mtype = dev.get("MediaType")
                type_str = "SSD"
                if isinstance(mtype, str) and mtype.upper() == "HDD":
                    type_str = "HDD"
                elif mtype == 3:  # Sometimes MediaType returns 3 for HDD
                    type_str = "HDD"

                devices.append(
                    DiskDevice(
                        name=f"PhysicalDisk{dev.get('DeviceId', '')}",
                        size=size_str,
                        model=model_val,
                        type=type_str,
                    )
                )
        except Exception:
            pass
        self._windows_disk_spec_cache = devices
        return devices

    def get_disk_resource(
        self, mode: str, path: str = "/", calc_size: bool = False
    ) -> DiskResource:
        """Get Disk resources (unified model)."""
        devices = None
        mounts = []

        import psutil

        # Calculate IO Rates if mode is usage
        current_time = time.time()
        time_delta = current_time - self.last_io_time

        # Prevent division by zero or negative time
        if time_delta <= 0:
            time_delta = 0.001

        current_io = {}
        disk_rates = {}  # Map device_name -> {read_mbps, write_mbps}

        if mode == "usage":
            try:
                current_io = psutil.disk_io_counters(perdisk=True)
                for dev_name, counters in current_io.items():
                    if dev_name in self.last_disk_io:
                        prev = self.last_disk_io[dev_name]
                        read_diff = counters.read_bytes - prev.read_bytes
                        write_diff = counters.write_bytes - prev.write_bytes

                        # Bytes per second -> MB per second
                        read_mbps = (read_diff / time_delta) / (1024 * 1024)
                        write_mbps = (write_diff / time_delta) / (1024 * 1024)

                        disk_rates[dev_name] = {
                            "read_mbps": round(max(0, read_mbps), 2),
                            "write_mbps": round(max(0, write_mbps), 2),
                        }

                # Update state
                self.last_disk_io = current_io
                self.last_io_time = current_time
            except Exception:
                pass

        def _get_speed_for_mount(device: str) -> tuple[float, float]:
            # Try to match device name (e.g. /dev/sda1 -> sda1) to disk_rates keys
            if not device:
                return 0.0, 0.0
            base = os.path.basename(device)

            # Helper to check if device is in disk_rates
            def _check(name: str) -> tuple[float, float] | None:
                if name in disk_rates:
                    return disk_rates[name]["read_mbps"], disk_rates[name]["write_mbps"]
                return None

            # 1. Try exact match
            res = _check(base)

            # If exact match has activity, return it
            if res and (res[0] > 0 or res[1] > 0):
                return res

            # 2. Try parent device fallback (if exact match is 0 or not found)
            # Remove partition suffix logic
            parent = None
            if base.startswith("nvme"):
                # Handle nvme0n1p1 -> nvme0n1
                m = re.match(r"(nvme\d+n\d+)p\d+", base)
                if m:
                    parent = m.group(1)
            elif base.startswith("mmcblk"):
                m = re.match(r"(mmcblk\d+)p\d+", base)
                if m:
                    parent = m.group(1)
            elif base.startswith("sd") or base.startswith("xvd") or base.startswith("vd"):
                # Handle sda1 -> sda, xvda1 -> xvda
                m = re.match(r"([a-z]+)\d+", base)
                if m:
                    parent = m.group(1)

            if parent:
                res_p = _check(parent)
                # If parent has data and (original was missing or zero), use parent
                if res_p and (res_p[0] > 0 or res_p[1] > 0):
                    return res_p

            return res if res else (0.0, 0.0)

        def _get_mount_info(mp: str, device: str = "") -> DiskMount:
            try:
                du = shutil.disk_usage(mp)
                r_speed, w_speed = _get_speed_for_mount(device)

                dm = DiskMount(
                    path=mp,
                    total_gb=_bytes_to_gb(du.total),
                    used_gb=_bytes_to_gb(du.used),
                    free_gb=_bytes_to_gb(du.free),
                    percent=round((du.used / du.total) * 100, 2) if du.total else 0,
                    read_speed_mbps=r_speed if mode == "usage" else None,
                    write_speed_mbps=w_speed if mode == "usage" else None,
                )
                if calc_size and mp == path and os.path.exists(mp) and os.path.isdir(mp):
                    try:
                        total = 0
                        for root, _, files in os.walk(mp):
                            for f in files:
                                fp = os.path.join(root, f)
                                if not os.path.islink(fp):
                                    total += os.path.getsize(fp)
                        dm.folder_size_gb = _bytes_to_gb(total)
                    except Exception:
                        pass
                return dm
            except Exception as e:
                return DiskMount(path=mp, total_gb=0, used_gb=0, free_gb=0, error=str(e))

        seen = set()
        main_device = ""
        best_match_len = -1
        target_path = os.path.abspath(path)

        try:
            # psutil
            for p in psutil.disk_partitions(all=False):
                mp = getattr(p, "mountpoint", None) or getattr(p, "mount_point", None)
                device = getattr(p, "device", "")

                # Check for main request path to get its device info for fallback
                # Find the mountpoint that is the longest prefix of the target_path
                if mp and target_path.startswith(mp):
                    # Special case: "/" is prefix of everything, but "/foo" is better than "/" for "/foo/bar"
                    # Compare lengths.
                    mp_len = len(mp)
                    # Correctness: ensure mp matches a folder boundary if it's not root
                    # e.g. /media/dat matches /media/data? No.
                    if (
                        mp == "/"
                        or target_path == mp
                        or target_path.startswith(mp.rstrip("/") + "/")
                    ):
                        if mp_len > best_match_len:
                            best_match_len = mp_len
                            main_device = device

                # Filter: exclusively show physical devices (startswith /dev/) and exclude loops
                if not device or not device.startswith("/dev/") or "loop" in device:
                    continue

                if not mp or mp in seen or getattr(p, "fstype", "") in self._skip_fs_types:
                    continue
                seen.add(mp)
                info = _get_mount_info(mp, device)
                info.fstype = getattr(p, "fstype", "")
                mounts.append(info)

            # fallback /proc/mounts
            with open("/proc/mounts") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) < 3:
                        continue
                    device, mp, fstype = parts[0], parts[1], parts[2]

                    if mp and target_path.startswith(mp):
                        mp_len = len(mp)
                        if (
                            mp == "/"
                            or target_path == mp
                            or target_path.startswith(mp.rstrip("/") + "/")
                        ):
                            if mp_len > best_match_len:
                                best_match_len = mp_len
                                main_device = device

                    # Same filter for /proc/mounts
                    if not device.startswith("/dev/") or "loop" in device:
                        continue

                    if mp in seen or fstype in self._skip_fs_types:
                        continue
                    seen.add(mp)
                    info = _get_mount_info(mp, device)
                    info.fstype = fstype
                    mounts.append(info)
        except Exception:
            pass

        mounts.sort(key=lambda x: len(x.path))
        main = _get_mount_info(path, main_device)

        if mode == "spec":
            devices = []
            if os.name == "nt":
                devices = self._read_windows_disk_specs()
            else:
                try:
                    out = subprocess.check_output(
                        ["lsblk", "-J", "-d", "-o", "NAME,SIZE,TYPE,MODEL,ROTA"], text=True
                    )
                    data = json.loads(out)
                    for dev in data.get("blockdevices", []):
                        if dev.get("type") == "disk":
                            model_val = dev.get("model")
                            # Specific handling for T7P5 disks to show as TRUSTA-T7P5
                            if model_val and str(model_val).startswith("T7P5"):
                                model_val = "TRUSTA-" + str(model_val)

                            devices.append(
                                DiskDevice(
                                    name=dev.get("name"),
                                    size=dev.get("size"),
                                    model=model_val,
                                    type="HDD" if str(dev.get("rota")) == "1" else "SSD",
                                )
                            )
                except Exception:
                    pass

        return DiskResource(devices=devices, mounts=mounts, main=main)


# Global Instance
system_monitor = SystemMonitor()
