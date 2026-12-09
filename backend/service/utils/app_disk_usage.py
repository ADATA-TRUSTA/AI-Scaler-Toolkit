"""
Disk space the service's own data occupies, for /system/resources?scope=process.

A process does not own disk space, so "the service's share" is defined by the data it
manages: the models in its registry, its offload tiers, its runtime files, and whatever
its process tree holds open outside those (including files deleted while still open,
which take space no directory listing shows).

Two rules keep the total honest:

* Each file is counted once, by (device, inode). A Hugging Face snapshot is a directory
  of links into blobs/, and a fine-tuned output can sit inside another counted root;
  counting by path would add those bytes twice.
* Sizes are blocks actually allocated, not st_size. DeepSpeed's swap files and the vLLM
  KV tier can be sparse or preallocated, where st_size overstates (or understates) what
  the disk really gave them.

The shared HF_HOME is deliberately not counted as a whole: other tools on the same
machine download into it, and only the repositories the registry names are ours.
"""

import os
import stat
from dataclasses import dataclass, field
from pathlib import Path

from ..config_models import AppDiskEntry, AppDiskUsage
from .path_safety import is_protected_system_path

GIB = 1024**3

# Open files listed individually, largest first; the rest still count toward the total.
MAX_OPEN_FILE_ENTRIES = 50


@dataclass(frozen=True)
class StorageRoot:
    """A file or directory whose contents are the service's data."""

    category: str
    path: str
    label: str | None = None


@dataclass
class _Tally:
    seen: set[tuple[int, int]] = field(default_factory=set)


def allocated_bytes(st: os.stat_result) -> int:
    """Bytes the filesystem actually allocated; st_size where blocks are not reported."""
    blocks = getattr(st, "st_blocks", None)
    if blocks is None:  # Windows
        return st.st_size
    return blocks * 512  # st_blocks is in 512-byte units on every POSIX system


def _count_file(st: os.stat_result, tally: _Tally) -> int:
    key = (st.st_dev, st.st_ino)
    if st.st_ino == 0:
        # No identity to dedupe on (a filesystem without file IDs): count it rather than
        # let every such file collapse into one.
        return allocated_bytes(st)
    if key in tally.seen:
        return 0
    tally.seen.add(key)
    return allocated_bytes(st)


def _measure(path: Path, tally: _Tally) -> int:
    """
    Allocated bytes under ``path`` not already counted.

    Symlinked files are followed, since an HF snapshot's files are links to the blobs
    that hold the bytes; symlinked directories are not, so a link loop cannot hang it.
    """
    try:
        st = path.stat()  # follows a link given as the root itself
    except OSError:
        return 0
    if not stat.S_ISDIR(st.st_mode):
        return _count_file(st, tally) if stat.S_ISREG(st.st_mode) else 0

    total = 0
    stack = [path]
    while stack:
        current = stack.pop()
        try:
            entries = list(os.scandir(current))
        except OSError:
            continue
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False):
                    stack.append(Path(entry.path))
                    continue
                st = entry.stat(follow_symlinks=True)
                if st.st_ino == 0:
                    # Windows: DirEntry.stat() leaves st_ino and st_dev at zero (the Python
                    # docs say so), so every file shared the key (0, 0) and only the first
                    # one of the whole walk was counted. os.stat() fills them in.
                    st = os.stat(entry.path)
            except OSError:
                continue  # broken link, or removed mid-walk
            if stat.S_ISREG(st.st_mode):
                total += _count_file(st, tally)
    return total


def _open_files(pids: set[int]) -> list[tuple[str, os.stat_result]]:
    """Regular files the given processes hold open, with their stat."""
    found: list[tuple[str, os.stat_result]] = []
    if os.path.isdir("/proc/self/fd"):
        # Not psutil.open_files(): it drops any path that no longer exists, which is
        # exactly a file deleted while open. Stat through the fd link reaches it still.
        for pid in pids:
            try:
                fds = os.listdir(f"/proc/{pid}/fd")
            except OSError:
                continue
            for fd in fds:
                link = f"/proc/{pid}/fd/{fd}"
                try:
                    target = os.readlink(link)
                    if not target.startswith("/"):
                        continue  # socket:[...], pipe:[...], anon_inode:...
                    st = os.stat(link)
                except OSError:
                    continue  # closed between listing and reading
                if stat.S_ISREG(st.st_mode):
                    found.append((target, st))
        return found

    import psutil

    for pid in pids:
        try:
            handles = psutil.Process(pid).open_files()
        except psutil.Error:
            continue
        for handle in handles:
            try:
                st = os.stat(handle.path)
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode):
                found.append((handle.path, st))
    return found


def collect_app_disk_usage(roots: list[StorageRoot], pids: set[int]) -> AppDiskUsage:
    """
    Measure the given roots, then the tree's open files that none of them covered.

    Roots are measured in order, and a file reachable from two of them is credited to
    the first, so list the more specific category first.
    """
    tally = _Tally()
    entries: list[AppDiskEntry] = []
    skipped: list[str] = []
    measured: set[str] = set()

    for root in roots:
        try:
            resolved = str(Path(root.path).expanduser().resolve())
        except (OSError, ValueError):
            skipped.append(root.path)
            continue
        if resolved in measured or not os.path.lexists(resolved):
            continue  # a duplicate entry, or a model in the registry but not downloaded
        if is_protected_system_path(resolved):
            # A poisoned registry entry must not make every poll walk /usr.
            skipped.append(root.path)
            continue
        measured.add(resolved)
        size = _measure(Path(resolved), tally)
        entries.append(
            AppDiskEntry(
                category=root.category,
                path=resolved,
                label=root.label,
                size_gb=size / GIB,
                size_bytes=size,
            )
        )

    open_entries: list[tuple[str, int]] = []
    for path, st in _open_files(pids):
        size = _count_file(st, tally)
        if size > 0:
            open_entries.append((path, size))
    open_entries.sort(key=lambda item: item[1], reverse=True)
    for path, size in open_entries[:MAX_OPEN_FILE_ENTRIES]:
        entries.append(
            AppDiskEntry(category="open_files", path=path, size_gb=size / GIB, size_bytes=size)
        )
    unlisted = sum(size for _, size in open_entries[MAX_OPEN_FILE_ENTRIES:])
    if unlisted:
        entries.append(
            AppDiskEntry(
                category="open_files",
                path=f"({len(open_entries) - MAX_OPEN_FILE_ENTRIES} more open files)",
                size_gb=unlisted / GIB,
                size_bytes=unlisted,
            )
        )

    by_category: dict[str, float] = {}
    for entry in entries:
        by_category[entry.category] = by_category.get(entry.category, 0.0) + entry.size_gb
    total = sum(by_category.values())

    # Rounded only now, so a hundred small entries do not each round to zero.
    for entry in entries:
        entry.size_gb = round(entry.size_gb, 3)
    return AppDiskUsage(
        total_gb=round(total, 2),
        by_category={k: round(v, 2) for k, v in by_category.items()},
        entries=entries,
        skipped=skipped,
    )
