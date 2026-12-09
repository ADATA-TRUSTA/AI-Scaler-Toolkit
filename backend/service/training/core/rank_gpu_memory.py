"""
GPU memory of the training ranks that do not sample, handed to rank 0 through files.

Only rank 0 samples resources for the job's event stream. It attributes GPU memory to the job
by matching NVML's process list against its own process tree, siblings included. Inside a
container that match never succeeds: NVML reports host PIDs and the container's ``NSpid`` has
no host level to translate them. Rank 0 then falls back to its own torch allocator figure, so
every card that another rank uses showed 0 GB for the whole run (F-0153).

So each other rank writes its own allocator figure to ``rank-<n>.json`` in a directory the
training worker creates per launch, and rank 0 adds those figures to that fallback.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

# A rank that stopped writing (crashed or finished) must stop counting. Three missed
# samples is long enough to ride out a slow tick, short enough to drop a dead rank quickly.
STALE_AFTER_INTERVALS = 3.0

_FILE_PREFIX = "rank-"
_FILE_SUFFIX = ".json"


def rank_file(directory: Path, rank: int) -> Path:
    """The file one rank writes its GPU memory to."""
    return directory / f"{_FILE_PREFIX}{rank}{_FILE_SUFFIX}"


def write_rank_gpu_memory(
    directory: Path, rank: int, memory: dict[int, int], now: float | None = None
) -> None:
    """Atomically replace this rank's file with ``memory`` (physical GPU index -> bytes)."""
    payload = {
        "ts": time.time() if now is None else now,
        "gpus": {str(index): int(used) for index, used in memory.items()},
    }
    target = rank_file(directory, rank)
    tmp = target.with_name(f".{target.name}.tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    # os.replace is atomic, so the reader never sees a half-written file.
    os.replace(tmp, target)


def read_peer_gpu_memory(
    directory: Path, own_rank: int, max_age_s: float, now: float | None = None
) -> dict[int, int]:
    """
    Sum the other ranks' fresh figures per physical GPU index, in bytes.

    Skips this rank's own file, files older than ``max_age_s`` and anything unreadable:
    a missing figure is better than a sampling error in the middle of training.
    """
    now = time.time() if now is None else now
    total: dict[int, int] = {}
    try:
        candidates = list(directory.glob(f"{_FILE_PREFIX}*{_FILE_SUFFIX}"))
    except OSError:
        return total
    for path in candidates:
        if path.name == rank_file(directory, own_rank).name:
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if now - float(payload["ts"]) > max_age_s:
                continue
            gpus = {int(index): int(used) for index, used in payload["gpus"].items()}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
        for index, used in gpus.items():
            if used > 0:
                total[index] = total.get(index, 0) + used
    return total


def remove_rank_files(directory: Path) -> None:
    """Delete the rank files and then the directory itself, which must then be empty."""
    try:
        paths = list(directory.iterdir())
    except OSError:
        return
    for path in paths:
        name = path.name.removeprefix(".")
        if name.startswith(_FILE_PREFIX) and (
            name.endswith(_FILE_SUFFIX) or name.endswith(f"{_FILE_SUFFIX}.tmp")
        ):
            try:
                path.unlink()
            except OSError:
                pass
    try:
        directory.rmdir()
    except OSError:
        pass


def _own_cuda_memory() -> dict[int, int]:
    """This process's torch memory per physical GPU, or nothing before CUDA is up."""
    try:
        import torch
    except Exception:
        return {}
    # Never be the first to touch CUDA: initialising it here, before the trainer has set its
    # device, would open a context on the wrong card.
    if not torch.cuda.is_initialized():
        return {}
    from service.utils.system_monitor import system_monitor

    return system_monitor.get_own_cuda_memory_by_gpu()


def start_rank_gpu_memory_reporter(
    directory: Path, rank: int, interval: float
) -> tuple[threading.Thread, threading.Event]:
    """
    Start a daemon thread that writes this rank's GPU memory every ``interval`` seconds.

    Returns (thread, stop_event), like ``start_memory_sampler``.
    """
    stop_event = threading.Event()

    def _run() -> None:
        while True:
            try:
                memory = _own_cuda_memory()
                if memory:
                    write_rank_gpu_memory(directory, rank, memory)
            except Exception:
                pass  # reporting must never disturb training
            if stop_event.wait(interval):
                return

    thread = threading.Thread(target=_run, name="rank-gpu-mem-reporter", daemon=True)
    thread.start()
    return thread, stop_event
