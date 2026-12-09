"""
Disk space of the service's own data, for /system/resources?scope=process.

The figure is only useful if it neither double counts nor overstates: a Hugging Face
repository is blobs plus a snapshot of links to them, outputs can nest inside other
counted directories, and offload files can be sparse. The total was checked against
`du -s` on the dev box's real registry (Llama-3.3-70B repo 262.87 GiB, a 35B LoRA
output 124.10 GiB, both identical); these tests pin the rules that made it match.
"""

import asyncio
import os
import sys
from pathlib import Path

import pytest

import service.app as app_module
from service.config_models import AppDiskUsage, DiskResource
from service.utils.app_disk_usage import StorageRoot, collect_app_disk_usage

pytestmark = pytest.mark.inference

MIB = 1024**2
GIB = 1024**3


def _write(path: Path, size: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\1" * size)
    return path


def _can_symlink(tmp_path: Path) -> bool:
    """Windows creates symlinks only with Developer Mode or the privilege."""
    try:
        (tmp_path / ".probe-link").symlink_to(tmp_path)
    except OSError:
        return False
    (tmp_path / ".probe-link").unlink()
    return True


def _need_symlinks(tmp_path: Path) -> None:
    if not _can_symlink(tmp_path):
        pytest.skip("this account cannot create symlinks (Windows without Developer Mode)")


def _bytes(usage: AppDiskUsage, category: str) -> int:
    return sum(e.size_bytes for e in usage.entries if e.category == category)


def test_hf_repository_counts_each_blob_once(tmp_path: Path) -> None:
    """The snapshot's links lead to blobs the walk has already counted."""
    _need_symlinks(tmp_path)
    repo = tmp_path / "hub" / "models--Org--Repo"
    blob = _write(repo / "blobs" / "abc123", 4 * MIB)
    snapshot = repo / "snapshots" / "rev1"
    snapshot.mkdir(parents=True)
    (snapshot / "model.safetensors").symlink_to(blob)

    usage = collect_app_disk_usage([StorageRoot("models", str(repo))], set())

    assert _bytes(usage, "models") == pytest.approx(4 * MIB, rel=0.01)


def test_a_snapshot_given_alone_still_reaches_the_blobs(tmp_path: Path) -> None:
    """Links to files are followed, or a snapshot path would measure as zero."""
    _need_symlinks(tmp_path)
    repo = tmp_path / "models--Org--Repo"
    blob = _write(repo / "blobs" / "abc123", 4 * MIB)
    snapshot = repo / "snapshots" / "rev1"
    snapshot.mkdir(parents=True)
    (snapshot / "model.safetensors").symlink_to(blob)

    usage = collect_app_disk_usage([StorageRoot("models", str(snapshot))], set())

    assert _bytes(usage, "models") == pytest.approx(4 * MIB, rel=0.01)


def test_hard_links_are_one_file(tmp_path: Path) -> None:
    """Two names, one inode, one allocation."""
    original = _write(tmp_path / "out" / "a.bin", 2 * MIB)
    os.link(original, tmp_path / "out" / "b.bin")

    usage = collect_app_disk_usage([StorageRoot("models", str(tmp_path / "out"))], set())

    assert _bytes(usage, "models") == pytest.approx(2 * MIB, rel=0.01)


def test_nested_roots_credit_the_first_listed(tmp_path: Path) -> None:
    """A model inside another counted directory is counted once, as a model."""
    outer = tmp_path / "data"
    model = outer / "finetune_output" / "lora"
    _write(model / "adapter.safetensors", 3 * MIB)
    _write(outer / "other.log", 1 * MIB)

    usage = collect_app_disk_usage(
        [StorageRoot("models", str(model)), StorageRoot("runtime", str(outer))], set()
    )

    assert _bytes(usage, "models") == pytest.approx(3 * MIB, rel=0.01)
    assert _bytes(usage, "runtime") == pytest.approx(1 * MIB, rel=0.01)


class _ZeroInodeEntry:
    """A DirEntry as Windows returns it: stat() has st_ino, st_dev and st_nlink at zero."""

    def __init__(self, entry: os.DirEntry) -> None:
        self._entry = entry
        self.path, self.name = entry.path, entry.name

    def is_dir(self, follow_symlinks: bool = True) -> bool:
        return self._entry.is_dir(follow_symlinks=follow_symlinks)

    def stat(self, follow_symlinks: bool = True) -> os.stat_result:
        st = self._entry.stat(follow_symlinks=follow_symlinks)
        fields = list(st[:10])
        fields[1] = fields[2] = fields[3] = 0  # st_ino, st_dev, st_nlink
        extra = {"st_blocks": st.st_blocks} if hasattr(st, "st_blocks") else {}
        return os.stat_result(fields, extra)


def test_windows_dir_entries_without_inodes_are_all_counted(tmp_path: Path, monkeypatch) -> None:
    """
    The bug: with every DirEntry keyed (0, 0), the walk counted the first file and took
    all the others for duplicates of it. Hard links must still count once.
    """
    import service.utils.app_disk_usage as module

    real_scandir = os.scandir
    monkeypatch.setattr(
        module.os, "scandir", lambda p: [_ZeroInodeEntry(e) for e in real_scandir(p)]
    )
    outer = tmp_path / "data"
    model = outer / "finetune_output" / "lora"
    _write(model / "adapter.safetensors", 3 * MIB)
    _write(model / "config.json", 1 * MIB)
    original = _write(outer / "other.log", 1 * MIB)
    os.link(original, outer / "other-link.log")

    usage = collect_app_disk_usage(
        [StorageRoot("models", str(model)), StorageRoot("runtime", str(outer))], set()
    )

    assert _bytes(usage, "models") == pytest.approx(4 * MIB, rel=0.01)
    assert _bytes(usage, "runtime") == pytest.approx(1 * MIB, rel=0.01)


@pytest.mark.skipif(sys.platform == "win32", reason="st_blocks is POSIX-only")
def test_a_sparse_file_counts_what_the_disk_allocated(tmp_path: Path) -> None:
    """A 1 GiB swap file with one written MiB occupies one MiB, not one GiB."""
    swap = tmp_path / "offload" / "swap.tensor"
    swap.parent.mkdir()
    with open(swap, "wb") as f:
        f.write(b"\1" * MIB)
        f.truncate(GIB)
    if os.stat(swap).st_blocks * 512 >= GIB:
        pytest.skip("this filesystem does not support sparse files")

    usage = collect_app_disk_usage([StorageRoot("offload", str(swap.parent))], set())

    assert _bytes(usage, "offload") < 2 * MIB


def test_a_directory_link_loop_does_not_hang(tmp_path: Path) -> None:
    """Directory links are not followed, so a loop is just an entry."""
    _need_symlinks(tmp_path)
    root = tmp_path / "loop"
    _write(root / "data.bin", MIB)
    (root / "self").symlink_to(root, target_is_directory=True)

    usage = collect_app_disk_usage([StorageRoot("runtime", str(root))], set())

    assert _bytes(usage, "runtime") == pytest.approx(MIB, rel=0.01)


def test_a_protected_root_is_skipped_not_walked(tmp_path: Path) -> None:
    """A poisoned registry entry must not make every poll walk an OS tree."""
    protected = "C:\\Windows" if sys.platform == "win32" else "/etc"

    usage = collect_app_disk_usage([StorageRoot("models", protected, "poisoned")], set())

    assert usage.skipped == [protected]
    assert usage.entries == []


def test_a_model_not_downloaded_is_left_out(tmp_path: Path) -> None:
    """The seed registry names models that may never have been fetched."""
    usage = collect_app_disk_usage([StorageRoot("models", str(tmp_path / "absent"))], set())

    assert (usage.entries, usage.skipped, usage.total_gb) == ([], [], 0.0)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc/<pid>/fd")
def test_a_deleted_file_still_open_is_counted(tmp_path: Path) -> None:
    """No directory listing shows it, but the disk has not got the space back."""
    path = _write(tmp_path / "scratch.tmp", 3 * MIB)
    with open(path, "rb"):
        path.unlink()
        usage = collect_app_disk_usage([], {os.getpid()})

    ours = [e for e in usage.entries if e.path.startswith(str(path))]
    assert len(ours) == 1
    assert ours[0].category == "open_files"
    assert ours[0].size_bytes == pytest.approx(3 * MIB, rel=0.01)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc/<pid>/fd")
def test_an_open_file_inside_a_root_is_not_counted_again(tmp_path: Path) -> None:
    """llama-server holding its GGUF open must not add the model a second time."""
    gguf = _write(tmp_path / "models" / "m.gguf", 3 * MIB)
    with open(gguf, "rb"):
        usage = collect_app_disk_usage(
            [StorageRoot("models", str(tmp_path / "models"))], {os.getpid()}
        )

    assert _bytes(usage, "models") == pytest.approx(3 * MIB, rel=0.01)
    assert not [e for e in usage.entries if e.path == str(gguf)]


# --------------------------------------------------------------------------
# Which roots the endpoint measures
# --------------------------------------------------------------------------


def test_registry_entries_resolve_to_their_files(tmp_path: Path, monkeypatch) -> None:
    """
    A base model registered by Hub id lives under HF_HOME/hub; a fine-tuned one is its
    output_dir and never borrows its base model's repository.
    """
    hf_home = tmp_path / "hf"
    monkeypatch.setattr(app_module, "HF_HOME", str(hf_home))
    monkeypatch.setattr(app_module.model_manager, "config", None)
    monkeypatch.setattr(
        app_module.model_registry,
        "entries_with_type",
        lambda: [
            {"type": "base", "label": "Qwen3 4B", "base_model_name": "Qwen/Qwen3-4B"},
            {
                "type": "finetuned",
                "label": "lora",
                "base_model_name": "Qwen/Qwen3-4B",
                "output_dir": str(tmp_path / "out"),
            },
            {"type": "finetuned", "label": "broken", "base_model_name": "Qwen/Qwen3-4B"},
        ],
    )

    models = [r for r in app_module._app_storage_roots() if r.category == "models"]

    assert [(r.label, r.path) for r in models] == [
        ("Qwen3 4B", str(hf_home / "hub" / "models--Qwen--Qwen3-4B")),
        ("lora", str(tmp_path / "out")),
    ]


def test_only_scope_process_measures_the_disk(monkeypatch) -> None:
    """The walk is extra work; the machine-wide default must not pay for it."""
    calls: list[int] = []
    measured = AppDiskUsage(total_gb=1.0, by_category={"models": 1.0}, entries=[])

    def measure() -> object:
        calls.append(1)
        return measured

    monkeypatch.setattr(app_module, "_measure_app_disk_usage", measure)
    monkeypatch.setattr(
        app_module.system_monitor, "get_cpu_resource", lambda mode, force_by_process=False: {}
    )
    monkeypatch.setattr(
        app_module.system_monitor,
        "get_gpu_resource",
        lambda mode, force_by_process=False: {"available": False, "gpus": []},
    )
    monkeypatch.setattr(
        app_module.system_monitor,
        "get_disk_resource",
        lambda path, calc_size, mode: DiskResource(mounts=[]),
    )

    system = asyncio.run(app_module.get_system_resources(mode="usage"))
    process = asyncio.run(app_module.get_system_resources(mode="usage", scope="process"))

    assert calls == [1]
    assert system.disk.app is None
    assert process.disk.app == measured
