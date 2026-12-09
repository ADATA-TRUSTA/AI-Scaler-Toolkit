"""
GPU memory of the ranks that do not sample, in a multi-GPU training run (F-0153).

Rank 0 alone samples resources for the job's event stream. Inside a container NVML reports
host PIDs, so the per-process match against rank 0's tree never succeeds and the figure falls
back to rank 0's own torch allocator: on a two-card run GPU 1 read 0 GB for the whole run
while it was as busy as GPU 0. The other ranks now report their own allocator figure through
files and rank 0 adds it to that fallback, and only to that fallback.
"""

import json
import os
import sys
import time
import types
from pathlib import Path

import pytest

from service.config_models import TrainingConfig
from service.training.core import job_logger
from service.training.core import rank_gpu_memory as rgm
from service.utils.system_monitor import SystemMonitor

pytestmark = pytest.mark.finetune

GIB = 1024**3
NVIDIA_NAME = "NVIDIA RTX 6000 Ada Generation"
# A host PID, as NVML reports it inside a container: never one of ours.
HOST_PID = 632547


# ------------------------------------------------------------------ the files between ranks


def test_peers_are_summed_per_card_and_the_own_rank_is_left_out(tmp_path: Path) -> None:
    now = 1000.0
    rgm.write_rank_gpu_memory(tmp_path, 0, {0: 5 * GIB}, now=now)
    rgm.write_rank_gpu_memory(tmp_path, 1, {1: 2 * GIB}, now=now)
    rgm.write_rank_gpu_memory(tmp_path, 2, {1: GIB, 2: 3 * GIB}, now=now)

    peers = rgm.read_peer_gpu_memory(tmp_path, own_rank=0, max_age_s=15.0, now=now + 1)

    assert peers == {1: 3 * GIB, 2: 3 * GIB}


def test_a_rank_that_stopped_writing_stops_counting(tmp_path: Path) -> None:
    rgm.write_rank_gpu_memory(tmp_path, 1, {1: 2 * GIB}, now=1000.0)

    assert rgm.read_peer_gpu_memory(tmp_path, 0, max_age_s=15.0, now=1010.0) == {1: 2 * GIB}
    assert rgm.read_peer_gpu_memory(tmp_path, 0, max_age_s=15.0, now=1016.0) == {}


@pytest.mark.parametrize(
    "content",
    ["", "{not json", '{"ts": 1000}', '{"gpus": {"1": 5}}', '{"ts": 1000, "gpus": [1]}'],
    ids=["empty", "corrupt", "no-gpus", "no-ts", "gpus-not-a-map"],
)
def test_an_unreadable_file_is_skipped_not_raised(tmp_path: Path, content: str) -> None:
    (tmp_path / "rank-1.json").write_text(content, encoding="utf-8")
    rgm.write_rank_gpu_memory(tmp_path, 2, {1: GIB}, now=1000.0)

    assert rgm.read_peer_gpu_memory(tmp_path, 0, max_age_s=15.0, now=1001.0) == {1: GIB}


def test_a_missing_directory_reads_as_no_peers(tmp_path: Path) -> None:
    assert rgm.read_peer_gpu_memory(tmp_path / "gone", 0, max_age_s=15.0) == {}


def test_the_write_leaves_no_temporary_file(tmp_path: Path) -> None:
    rgm.write_rank_gpu_memory(tmp_path, 1, {1: GIB})

    assert [p.name for p in tmp_path.iterdir()] == ["rank-1.json"]
    assert json.loads((tmp_path / "rank-1.json").read_text())["gpus"] == {"1": GIB}


def test_cleanup_removes_the_rank_files_and_the_directory(tmp_path: Path) -> None:
    d = tmp_path / "ranks"
    d.mkdir()
    rgm.write_rank_gpu_memory(d, 1, {1: GIB})
    (d / ".rank-2.json.tmp").write_text("{}")

    rgm.remove_rank_files(d)

    assert not d.exists()


def test_cleanup_deletes_nothing_it_did_not_write(tmp_path: Path) -> None:
    """The worker's directory is only ever emptied of rank files, never wiped."""
    d = tmp_path / "ranks"
    d.mkdir()
    rgm.write_rank_gpu_memory(d, 1, {1: GIB})
    (d / "something-else.txt").write_text("keep")

    rgm.remove_rank_files(d)

    assert [p.name for p in d.iterdir()] == ["something-else.txt"]


# ------------------------------------------------------------- the reporter on ranks 1..N-1


def test_the_reporter_never_touches_cuda_before_the_trainer_does(monkeypatch) -> None:
    """Initialising CUDA first would open a context on whatever card is current."""
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_initialized=lambda: False)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", torch)

    def _must_not_run(self):
        raise AssertionError("queried CUDA memory before CUDA was initialised")

    monkeypatch.setattr(SystemMonitor, "get_own_cuda_memory_by_gpu", _must_not_run)

    assert rgm._own_cuda_memory() == {}


def test_the_reporter_writes_this_ranks_figure_and_stops(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(rgm, "_own_cuda_memory", lambda: {1: 2 * GIB})

    thread, stop = rgm.start_rank_gpu_memory_reporter(tmp_path, rank=1, interval=0.05)
    deadline = time.monotonic() + 5
    while not (tmp_path / "rank-1.json").exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    stop.set()
    thread.join(timeout=5)

    assert not thread.is_alive()
    assert rgm.read_peer_gpu_memory(tmp_path, 0, max_age_s=15.0) == {1: 2 * GIB}


# ------------------------------------------------------- rank 0's sample in system_monitor


def _two_card_pynvml(listed: dict[int, list[tuple[int, int]]]) -> types.ModuleType:
    """Two NVIDIA cards; ``listed`` maps a card to the (pid, bytes) NVML lists on it."""
    mod = types.ModuleType("pynvml")
    mod.nvmlInit = lambda: None  # type: ignore[attr-defined]
    mod.nvmlShutdown = lambda: None  # type: ignore[attr-defined]
    mod.nvmlDeviceGetCount = lambda: 2  # type: ignore[attr-defined]
    mod.nvmlDeviceGetHandleByIndex = lambda i: i  # type: ignore[attr-defined]
    mod.nvmlDeviceGetUUID = lambda h: f"GPU-test-{h}"  # type: ignore[attr-defined]
    mod.nvmlDeviceGetName = lambda h: NVIDIA_NAME  # type: ignore[attr-defined]
    mod.nvmlDeviceGetMemoryInfo = lambda h: types.SimpleNamespace(  # type: ignore[attr-defined]
        total=48 * GIB, used=4 * GIB, free=44 * GIB
    )
    mod.nvmlDeviceGetTemperature = lambda h, sensor: 50  # type: ignore[attr-defined]
    mod.nvmlDeviceGetUtilizationRates = lambda h: types.SimpleNamespace(gpu=40)  # type: ignore[attr-defined]
    mod.nvmlDeviceGetComputeRunningProcesses = lambda h: [  # type: ignore[attr-defined]
        types.SimpleNamespace(pid=pid, usedGpuMemory=used) for pid, used in listed.get(h, [])
    ]
    mod.nvmlDeviceGetGraphicsRunningProcesses = lambda h: []  # type: ignore[attr-defined]
    return mod


@pytest.fixture
def rank0(monkeypatch, tmp_path) -> SystemMonitor:
    """Rank 0 of a two-card run: its own torch memory is on card 0 only."""
    monkeypatch.setattr(os, "name", "posix")
    # No torch.xpu and no Intel/AMD card in DRM sysfs: only the NVML branch reports.
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    monkeypatch.setattr(SystemMonitor, "_DRM_ROOT", tmp_path / "no-drm")
    monkeypatch.setattr(
        SystemMonitor, "_get_torch_cuda_process_memory_map", lambda self, u=None: {0: 2 * GIB}
    )
    return SystemMonitor()


def _used(monitor: SystemMonitor, peers: dict[int, int] | None) -> list[float | None]:
    gpus = monitor.get_gpu_resource("usage", force_by_process=True, peer_cuda_memory=peers).gpus
    return [g.used_gb for g in gpus]


def test_in_a_container_the_other_ranks_card_is_no_longer_zero(rank0, monkeypatch) -> None:
    """The bug: NVML lists both ranks under host PIDs, so nothing matched and GPU 1 read 0."""
    monkeypatch.setitem(
        sys.modules,
        "pynvml",
        _two_card_pynvml({0: [(HOST_PID, 2560 * 1024**2)], 1: [(HOST_PID + 1, 2560 * 1024**2)]}),
    )

    assert _used(rank0, None) == [2.0, 0.0]  # what F-0153 saw
    assert _used(rank0, {1: 2 * GIB}) == [2.0, 2.0]


def test_on_the_host_nvml_stands_and_peers_are_not_added(rank0, monkeypatch) -> None:
    """Where NVML matches the tree, siblings included, a peer figure would count twice."""
    me = os.getpid()
    monkeypatch.setitem(
        sys.modules, "pynvml", _two_card_pynvml({0: [(me, 3 * GIB)], 1: [(me, 3 * GIB)]})
    )

    assert _used(rank0, {1: 2 * GIB}) == [3.0, 3.0]


def test_the_own_ranks_card_adds_a_peer_sharing_it(rank0, monkeypatch) -> None:
    """Two ranks on one card (an oversubscribed run) are both the job's."""
    monkeypatch.setitem(sys.modules, "pynvml", _two_card_pynvml({}))

    assert _used(rank0, {0: GIB}) == [3.0, 0.0]


def test_the_snapshot_hands_the_peers_to_the_gpu_sample(monkeypatch) -> None:
    seen = {}

    def fake_gpu(mode, force_by_process=False, peer_cuda_memory=None):
        seen["peers"] = peer_cuda_memory
        return None

    monkeypatch.setattr(job_logger.system_monitor, "get_gpu_resource", fake_gpu)

    job_logger.build_resource_snapshot(None, None, {1: GIB})

    assert seen["peers"] == {1: GIB}


# ------------------------------------------------------------------- the launch, end to end


def test_the_launch_passes_a_rank_directory_and_removes_it(monkeypatch, tmp_path) -> None:
    from service.training import training_process as tp

    seen = {}

    class _Launched(Exception):
        pass

    def fake_popen(cmd, **kwargs):
        seen["cmd"] = cmd
        flag = cmd.index("--rank-gpu-mem-dir")
        seen["dir"] = Path(cmd[flag + 1])
        seen["existed"] = seen["dir"].is_dir()
        rgm.write_rank_gpu_memory(seen["dir"], 1, {1: GIB})  # as rank 1 would
        raise _Launched

    monkeypatch.setattr("subprocess.Popen", fake_popen)
    config = TrainingConfig(
        model_name="demo-model",
        method="lora",
        dataset_path="dataset/dataset.jsonl",
        output_dir=str(tmp_path / "out"),
        num_gpus=2,
    )
    with pytest.raises(_Launched):
        tp._run_deepspeed_subprocess(
            training_config=config,
            ds_config_path=None,
            session_id="s",
            status_q=None,  # type: ignore[arg-type]
            redis_client=None,
            inherited_devices="0,1",
            planned_env={"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "0,1"},
        )

    # After the script path, so the runner hands it to every rank rather than parsing it.
    assert seen["cmd"].index("--rank-gpu-mem-dir") > seen["cmd"].index("--session-id")
    assert seen["existed"]
    assert not seen["dir"].exists()
