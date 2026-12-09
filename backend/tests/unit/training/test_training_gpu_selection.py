"""
Which cards a fine-tuning run trains on: gpu_indexes, num_gpus, and the service's own limit.

A service confined by CUDA_VISIBLE_DEVICES used to train a multi-GPU run on every card of the
host: the worker dropped the variable and launched ``deepspeed --num_gpus N``, which takes cards
0..N-1 whatever is visible. These pin the planner (/training/start), the launch command and the
worker's single-GPU switch.
"""

import sys

import pytest
from fastapi.testclient import TestClient

import service.app as app_module
import service.training.training_process as tp
from service import platform_support
from service.config_models import GPUInfo, GPUResource, TrainingConfig
from service.inference.gpu_selection import (
    EMPTY_SELECTION_MESSAGE,
    GpuSelectionError,
    plan_training_gpus,
)

pytestmark = pytest.mark.finetune

client = TestClient(app_module.app, client=("127.0.0.1", 50000), base_url="http://127.0.0.1")


def _nvidia(index: int, nvml: int | None = None) -> GPUInfo:
    return GPUInfo(
        index=index,
        name="NVIDIA GeForce RTX 5060 Ti",
        total_gb=16.0,
        vendor="nvidia",
        backend="cuda",
        backend_index=index if nvml is None else nvml,
    )


def _arc(index: int, xpu: int) -> GPUInfo:
    return GPUInfo(
        index=index,
        name="Intel(R) Arc(TM) Pro B70 Graphics",
        total_gb=32.0,
        vendor="intel",
        backend="xpu",
        backend_index=xpu,
    )


THREE_RTX = [_nvidia(0), _nvidia(1), _nvidia(2)]
RTX_AND_ARC = [_nvidia(0), _arc(1, 0)]


def _plan(indexes, num_gpus=1, gpus=THREE_RTX, env=None, given=False, accel="cuda", uuids=None):
    return plan_training_gpus(
        indexes,
        num_gpus,
        gpus,
        num_gpus_given=given,
        accel=accel,
        env=env or {},
        uuid_to_index=lambda: uuids or {},
    )


# ----------------------------------------------------------------------- num_gpus, no indexes


def test_a_single_gpu_run_without_indexes_keeps_the_workers_own_choice():
    assert _plan(None, 1) is None


def test_a_multi_gpu_run_takes_the_first_cards_in_nvml_order():
    plan = _plan(None, 2)
    assert plan is not None
    assert plan.num_gpus == 2
    assert plan.worker_env == {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "0,1"}
    assert plan.indexes is None


def test_a_multi_gpu_run_stays_inside_the_services_cuda_visible_devices():
    plan = _plan(None, 2, env={"CUDA_VISIBLE_DEVICES": "2,1"})
    assert plan is not None
    assert plan.worker_env["CUDA_VISIBLE_DEVICES"] == "2,1"


def test_more_gpus_than_the_service_may_use_is_refused():
    with pytest.raises(GpuSelectionError) as raised:
        _plan(None, 2, env={"CUDA_VISIBLE_DEVICES": "1"})
    assert raised.value.status_code == 400
    assert "num_gpus 2" in str(raised.value)
    assert "1 NVIDIA GPU(s) visible" in str(raised.value)
    assert "CUDA_VISIBLE_DEVICES='1'" in str(raised.value)


def test_more_gpus_than_the_host_has_is_refused():
    with pytest.raises(GpuSelectionError, match="3 NVIDIA GPU"):
        _plan(None, 4)


def test_an_empty_cuda_visible_devices_leaves_no_card_for_a_multi_gpu_run():
    with pytest.raises(GpuSelectionError, match="sees none"):
        _plan(None, 2, env={"CUDA_VISIBLE_DEVICES": ""})


def test_a_card_cuda_visible_devices_names_but_the_host_lacks_is_not_counted():
    with pytest.raises(GpuSelectionError, match="1 NVIDIA GPU"):
        _plan(None, 2, env={"CUDA_VISIBLE_DEVICES": "2,7"})


def test_uuids_in_cuda_visible_devices_become_nvml_numbers():
    plan = _plan(
        None,
        2,
        env={"CUDA_VISIBLE_DEVICES": "GPU-bbb,GPU-ccc"},
        uuids={"GPU-aaa": 0, "GPU-bbb": 1, "GPU-ccc": 2},
    )
    assert plan is not None
    assert plan.worker_env["CUDA_VISIBLE_DEVICES"] == "1,2"


def test_an_unreadable_cuda_visible_devices_is_refused_not_ignored():
    with pytest.raises(GpuSelectionError, match="multi-GPU training cannot tell"):
        _plan(None, 2, env={"CUDA_VISIBLE_DEVICES": "MIG-1234"})


# ------------------------------------------------------------------------------ gpu_indexes


def test_one_index_picks_that_card_and_sets_num_gpus():
    plan = _plan([1])
    assert plan is not None
    assert plan.num_gpus == 1
    assert plan.indexes == [1]
    assert plan.worker_env == {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "1"}


def test_num_gpus_follows_gpu_indexes_when_not_given():
    plan = _plan([2, 0])
    assert plan is not None
    assert plan.num_gpus == 2
    assert plan.worker_env["CUDA_VISIBLE_DEVICES"] == "0,2"


def test_a_num_gpus_that_disagrees_with_gpu_indexes_is_refused():
    with pytest.raises(GpuSelectionError, match="num_gpus 3 does not match the 2 GPU"):
        _plan([0, 1], 3, given=True)


def test_a_num_gpus_that_agrees_with_gpu_indexes_is_fine():
    plan = _plan([0, 1], 2, given=True)
    assert plan is not None and plan.num_gpus == 2


def test_an_empty_gpu_indexes_is_refused_as_for_a_load():
    with pytest.raises(GpuSelectionError) as raised:
        _plan([])
    assert str(raised.value) == EMPTY_SELECTION_MESSAGE


def test_a_card_hidden_by_cuda_visible_devices_is_refused():
    with pytest.raises(GpuSelectionError, match="hidden from this service"):
        _plan([0], env={"CUDA_VISIBLE_DEVICES": "1,2"})


def test_an_unknown_index_is_refused():
    with pytest.raises(GpuSelectionError, match="not found"):
        _plan([5])


def test_a_card_of_the_other_environment_is_refused():
    with pytest.raises(GpuSelectionError, match="TRUSTA_ACCEL"):
        _plan([1], gpus=RTX_AND_ARC, accel="cuda")


def test_one_intel_card_is_chosen_with_the_oneapi_selector():
    plan = _plan([1], gpus=RTX_AND_ARC, accel="xpu")
    assert plan is not None
    assert plan.worker_env == {"ONEAPI_DEVICE_SELECTOR": "level_zero:0"}


def test_several_intel_cards_are_refused_because_deepspeed_needs_nvidia():
    gpus = [_arc(0, 0), _arc(1, 1)]
    with pytest.raises(GpuSelectionError, match="needs NVIDIA"):
        _plan([0, 1], gpus=gpus, accel="xpu")


# ------------------------------------------------------------------------- the deepspeed launch


def test_the_planned_cards_go_to_deepspeed_include_with_their_numbering():
    ids, env = tp._deepspeed_devices(
        2, "0", {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "1,2"}
    )
    assert ids == ["1", "2"]
    assert env == {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}


@pytest.mark.parametrize(
    ("inherited", "num_gpus", "expected"),
    [
        (None, 2, ["0", "1"]),
        ("1,2", 2, ["1", "2"]),
        ("3, 1, 2", 2, ["3", "1"]),
    ],
)
def test_without_a_plan_the_services_cuda_visible_devices_still_bounds_the_launch(
    inherited, num_gpus, expected
):
    ids, env = tp._deepspeed_devices(num_gpus, inherited, None)
    assert ids == expected
    assert env == {}


@pytest.mark.parametrize(
    ("inherited", "match"),
    [
        ("1", "more GPUs than this service can use"),
        ("", "more GPUs than this service can use"),
        ("1,-1,2", "more GPUs than this service can use"),
        ("GPU-abc,GPU-def", "not a GPU number"),
    ],
)
def test_without_a_plan_too_few_or_unusable_cards_fail_before_launch(inherited, match):
    with pytest.raises(ValueError, match=match):
        tp._deepspeed_devices(2, inherited, None)


def test_the_launch_command_uses_include_and_drops_the_workers_restriction(monkeypatch, tmp_path):
    seen = {}

    class _Launched(Exception):
        pass

    def fake_popen(cmd, **kwargs):
        seen["cmd"] = cmd
        seen["env"] = kwargs["env"]
        raise _Launched

    monkeypatch.setattr("subprocess.Popen", fake_popen)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")  # the worker's single-GPU narrowing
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
            inherited_devices="1,2",
            planned_env={"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "1,2"},
        )
    cmd = seen["cmd"]
    assert cmd[:5] == [
        sys.executable, "-m", "deepspeed.launcher.runner", "--include", "localhost:1,2"
    ]  # fmt: skip
    assert not any(arg.startswith("--num_gpus") for arg in cmd)
    assert "CUDA_VISIBLE_DEVICES" not in seen["env"]
    assert seen["env"]["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"


# --------------------------------------------------------------------- the single-GPU worker


def test_the_single_gpu_worker_switches_to_the_planned_card(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    tp._apply_single_gpu_env(
        {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "2"}, cuda_initialized=False
    )
    assert tp.os.environ["CUDA_VISIBLE_DEVICES"] == "2"
    assert tp.os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"


def test_the_single_gpu_worker_refuses_to_switch_once_cuda_started(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(RuntimeError, match="already opened a GPU"):
        tp._apply_single_gpu_env({"CUDA_VISIBLE_DEVICES": "2"}, cuda_initialized=True)
    assert tp.os.environ["CUDA_VISIBLE_DEVICES"] == "0"


def test_the_single_gpu_worker_accepts_a_plan_already_in_effect(monkeypatch):
    """ci-cuda: a service run with CUDA_VISIBLE_DEVICES=1 asked for [1], its only card."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    tp._apply_single_gpu_env(
        {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "1"}, cuda_initialized=True
    )
    assert tp.os.environ["CUDA_VISIBLE_DEVICES"] == "1"


def test_the_manager_hands_the_plan_to_the_worker(monkeypatch):
    mgr = tp.TrainingProcessManager()
    mgr.redis_client = None

    class _Q:
        def __init__(self):
            self.items = []

        def put(self, item):
            self.items.append(item)

    queue = _Q()
    monkeypatch.setattr(mgr, "_ensure_process", lambda: setattr(mgr, "request_q", queue))
    monkeypatch.setattr(mgr, "_wait_for_finished_worker", lambda: None)
    plan = {"env": {"CUDA_VISIBLE_DEVICES": "1"}, "num_gpus": 1}
    config = TrainingConfig(
        model_name="m", method="lora", dataset_path="d.jsonl", output_dir="runtime_data/x"
    )
    mgr.start_training(config, gpu=plan)
    assert queue.items[0]["gpu"] == plan


# ------------------------------------------------------------------------- /training/start


@pytest.fixture
def _host(monkeypatch):
    """A Linux CUDA host with three RTX cards, and a start_training that records its call."""
    monkeypatch.setattr(platform_support.platform, "system", lambda: "Linux")
    monkeypatch.setattr(platform_support, "torch_is_xpu_build", lambda: False)
    monkeypatch.setattr(app_module, "TRUSTA_ACCEL", "cuda")
    monkeypatch.setattr(
        app_module.system_monitor,
        "get_gpu_resource",
        lambda mode: GPUResource(available=True, gpus=THREE_RTX),
    )
    monkeypatch.setattr(app_module.model_manager, "is_loaded", lambda: False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    calls = []

    def fake_start(config, gpu=None):
        calls.append((config, gpu))
        return {"status": "starting", "session_id": "job-1"}

    monkeypatch.setattr(app_module.training_manager, "start_training", fake_start)
    return calls


def _payload(**overrides):
    payload = {
        "model_name": "demo-model",
        "method": "lora",
        "dataset_path": "dataset/dataset.jsonl",
        "output_dir": "runtime_data/fine_tuned/demo-model",
    }
    payload.update(overrides)
    return payload


def test_start_refuses_more_gpus_than_cuda_visible_devices_allows(_host, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    response = client.post("/training/start", json=_payload(num_gpus=2))
    assert response.status_code == 400
    assert "num_gpus 2" in response.json()["detail"]
    assert _host == []


def test_start_hands_the_visible_cards_to_a_multi_gpu_run(_host, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,1")
    response = client.post("/training/start", json=_payload(num_gpus=2))
    assert response.status_code == 200
    config, gpu = _host[0]
    assert config.num_gpus == 2
    assert gpu == {
        "env": {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "2,1"},
        "num_gpus": 2,
    }


def test_start_leaves_a_plain_single_gpu_run_to_the_worker(_host):
    response = client.post("/training/start", json=_payload())
    assert response.status_code == 200
    assert _host[0][1] is None


def test_start_derives_num_gpus_from_gpu_indexes(_host):
    response = client.post("/training/start", json=_payload(gpu_indexes=[0, 2]))
    assert response.status_code == 200
    assert response.json()["config"]["num_gpus"] == 2
    assert response.json()["config"]["gpu_indexes"] == [0, 2]
    config, gpu = _host[0]
    assert config.num_gpus == 2
    assert gpu["env"]["CUDA_VISIBLE_DEVICES"] == "0,2"


def test_start_refuses_a_num_gpus_that_disagrees_with_gpu_indexes(_host):
    response = client.post("/training/start", json=_payload(gpu_indexes=[1], num_gpus=2))
    assert response.status_code == 400
    assert "does not match" in response.json()["detail"]
    assert _host == []


def test_start_refuses_an_empty_gpu_indexes(_host):
    response = client.post("/training/start", json=_payload(gpu_indexes=[]))
    assert response.status_code == 400
    assert response.json()["detail"] == EMPTY_SELECTION_MESSAGE


@pytest.mark.parametrize(
    "card",
    [
        GPUInfo(index=1, name="AMD Radeon RX 7900", total_gb=24.0, vendor="amd"),
        GPUInfo(index=1, name="Intel Arc B390", total_gb=0.0, vendor="intel", is_integrated=True),
    ],
)
def test_a_card_no_torch_build_here_sees_is_refused_for_fine_tuning(card):
    with pytest.raises(GpuSelectionError, match="not visible to this install's PyTorch"):
        _plan([1], gpus=[_nvidia(0), card])


def test_the_api_facade_passes_the_plan_on(monkeypatch):
    import service.training_manager as facade_module

    seen = {}

    class _Process:
        def get_status(self):
            return type("S", (), {"is_training": False})()

        def start_training(self, config, gpu=None):
            seen["gpu"] = gpu
            return {"status": "starting"}

    monkeypatch.setattr(facade_module, "training_process_manager", _Process())
    facade = facade_module.TrainingManager()
    monkeypatch.setattr(facade, "_save_config", lambda config: None)  # not the real configs dir
    config = TrainingConfig(
        model_name="m", method="lora", dataset_path="d.jsonl", output_dir="runtime_data/x"
    )
    plan = {"env": {"CUDA_VISIBLE_DEVICES": "1"}, "num_gpus": 1}
    facade.start_training(config, gpu=plan)
    assert seen["gpu"] == plan


# --------------------------------------------------------------- /system/resources per card


def _resources(monkeypatch, accel, system="Linux"):
    monkeypatch.setattr(platform_support.platform, "system", lambda: system)
    monkeypatch.setattr(app_module, "TRUSTA_ACCEL", accel)
    monkeypatch.setattr(app_module, "supported_engines", lambda: [])
    monkeypatch.setattr(
        app_module,
        "list_llama_devices",
        lambda binary=None: app_module.LlamaDevicesResponse(
            available=False, binary="llama-server", devices=[]
        ),
    )
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    amd = GPUInfo(index=2, name="AMD Radeon RX 7900", total_gb=24.0, vendor="amd")
    return app_module._annotate_gpu_engines(
        GPUResource(available=True, gpus=[*RTX_AND_ARC, amd])
    ).gpus


def test_resources_offer_only_nvidia_cards_for_fine_tuning_in_a_cuda_environment(monkeypatch):
    rtx, arc, amd = _resources(monkeypatch, "cuda")
    assert rtx.fine_tuning is True and rtx.fine_tuning_issue is None
    assert arc.fine_tuning is False and "XPU device" in (arc.fine_tuning_issue or "")
    assert amd.fine_tuning is False and "not visible" in (amd.fine_tuning_issue or "")


def test_resources_offer_one_intel_card_in_an_xpu_environment(monkeypatch):
    rtx, arc, amd = _resources(monkeypatch, "xpu")
    assert arc.fine_tuning is True
    assert rtx.fine_tuning is False and amd.fine_tuning is False


def test_resources_hide_a_card_cuda_visible_devices_hides_from_fine_tuning(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setattr(platform_support.platform, "system", lambda: "Linux")
    monkeypatch.setattr(app_module, "TRUSTA_ACCEL", "cuda")
    monkeypatch.setattr(app_module, "supported_engines", lambda: [])
    monkeypatch.setattr(
        app_module,
        "list_llama_devices",
        lambda binary=None: app_module.LlamaDevicesResponse(
            available=False, binary="llama-server", devices=[]
        ),
    )
    gpus = app_module._annotate_gpu_engines(GPUResource(available=True, gpus=THREE_RTX)).gpus
    assert [g.fine_tuning for g in gpus] == [False, True, False]
    assert "hidden from this service" in (gpus[0].fine_tuning_issue or "")


def test_resources_refuse_every_card_where_fine_tuning_is_not_supported(monkeypatch):
    gpus = _resources(monkeypatch, "cuda", system="Windows")
    assert all(g.fine_tuning is False for g in gpus)
    assert all(g.fine_tuning_issue == platform_support.training_support().reason for g in gpus)


# ------------------------------------------------------------------ worker import order

_WORKER_START_PROBE = """
import json, queue, sys, threading
import service.training.training_process as tp
from service.config_models import TrainingConfig

def record(env, cuda_initialized):
    # What the worker had imported when it set the card: anything that opens CUDA at
    # import must come after, or CUDA has already read CUDA_VISIBLE_DEVICES.
    watched = ("service.training.core.pipeline", "peft", "bitsandbytes")
    print(json.dumps({m: m in sys.modules for m in watched}), flush=True)
    raise SystemExit(0)

tp._apply_single_gpu_env = record
requests = queue.Queue()
requests.put({
    "command": "start",
    "session_id": "probe",
    "config": TrainingConfig(
        model_name="m", method="lora", dataset_path="d.jsonl", output_dir="runtime_data/x"
    ).model_dump(),
    "gpu": {"env": {"CUDA_VISIBLE_DEVICES": "1"}, "num_gpus": 1},
})
tp._training_worker_process(requests, queue.Queue(), threading.Event())
print("null")
"""


def test_the_worker_sets_the_card_before_importing_what_opens_cuda():
    """
    Found on ci-cuda: peft imports bitsandbytes, which initialises CUDA at import, and the
    worker imported the pipeline (and so peft) before the start command set the card. A
    gpu_indexes [1] run then refused to start, and a plain run held a context on every GPU.
    A fresh interpreter, because this pytest process has imported peft long ago.
    """
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[3]
    result = subprocess.run(
        [sys.executable, "-c", _WORKER_START_PROBE],
        cwd=repo_root,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    loaded = json.loads(result.stdout.strip().splitlines()[-1])
    assert loaded == {
        "service.training.core.pipeline": False,
        "peft": False,
        "bitsandbytes": False,
    }, f"imported before the card was set: {loaded}"
