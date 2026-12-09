"""
gpu_indexes: one load field naming GPUs by their /system/resources index, mapped per engine.

The machines are made up but shaped like real ones: dual-cuda-xpu (an RTX next to an Arc Pro
B70), a two-RTX box, and a CUDA install where the Arc is only known to DRM sysfs.
"""

import asyncio
import os

import pytest
from fastapi import HTTPException

import service.app as app_module
from service.config_models import GPUInfo, GPUResource, InferenceConfig, ModelStatus
from service.inference import model_inference_process as mip
from service.inference.engines.strata_engine import apply_gpu_selection
from service.inference.gpu_selection import (
    EMPTY_SELECTION_MESSAGE,
    GpuSelectionError,
    InferenceEngine,
    cuda_env,
    engine_availability,
    gpu_indexes_for_llama_device,
    llama_device_for,
    match_llama_devices,
    pick_gpus,
    plan_gpu_selection,
    remap_device_fields,
    torch_accel,
)
from service.inference.llama_devices import LlamaDevice

pytestmark = pytest.mark.inference


def _nvidia(index: int, name: str = "NVIDIA GeForce RTX 5060 Ti", nvml: int | None = None):
    return GPUInfo(
        index=index,
        name=name,
        total_gb=16.0,
        vendor="nvidia",
        backend="cuda",
        backend_index=index if nvml is None else nvml,
    )


def _intel_xpu(index: int, xpu: int, name: str = "Intel(R) Arc(TM) Pro B70 Graphics"):
    return GPUInfo(
        index=index, name=name, total_gb=32.0, vendor="intel", backend="xpu", backend_index=xpu
    )


def _intel_sysfs(index: int, name: str, integrated: bool = False):
    # As the Linux DRM fallback lists a card no torch build here can see.
    return GPUInfo(
        index=index, name=name, total_gb=0.0 if integrated else 32.0, vendor="intel",
        is_integrated=integrated,
    )  # fmt: skip


# dual-cuda-xpu on an XPU install: NVML lists the RTX, torch.xpu the Arc.
MIXED_XPU = [_nvidia(0), _intel_xpu(1, 0)]
# The same machine on a CUDA install: the Arc comes from sysfs, with lspci's name.
MIXED_CUDA = [_nvidia(0), _intel_sysfs(1, "Intel Corporation Battlemage G31 [Arc Pro B70]")]
TWO_RTX = [_nvidia(0, "NVIDIA GeForce RTX 3090"), _nvidia(1, "NVIDIA GeForce RTX 3090")]
THREE_RTX = [_nvidia(0), _nvidia(1), _nvidia(2)]


def _llama(dev_id: str, name: str) -> LlamaDevice:
    backend = "".join(c for c in dev_id if c.isalpha())
    low = name.lower()
    vendor = "nvidia" if "nvidia" in low else "intel" if "intel" in low else None
    return LlamaDevice(id=dev_id, backend=backend, name=name, vendor=vendor, total_mib=16000)


# A Vulkan build numbers every adapter, NVIDIA's included, in the loader's order.
VULKAN_MIXED = [
    _llama("Vulkan0", "Intel(R) Arc(TM) Pro B70 Graphics"),
    _llama("Vulkan1", "NVIDIA GeForce RTX 5060 Ti"),
]
# A CUDA build with Vulkan too: the RTX is listed twice.
CUDA_AND_VULKAN = [
    _llama("CUDA0", "NVIDIA GeForce RTX 5060 Ti"),
    _llama("Vulkan0", "NVIDIA GeForce RTX 5060 Ti"),
    _llama("Vulkan1", "Intel(R) Arc(TM) Pro B70 Graphics"),
]


def _config(engine: str = "transformers", **fields) -> InferenceConfig:
    return InferenceConfig(model_name="demo", engine=engine, **fields)


def _plan(config: InferenceConfig, gpus: list[GPUInfo], **kwargs):
    kwargs.setdefault("accel", None)
    kwargs.setdefault("env", {})
    return plan_gpu_selection(config, gpus, **kwargs)


# --------------------------------------------------------------------------- the selection


def test_no_field_means_no_plan_and_todays_behaviour():
    assert _plan(_config(), MIXED_XPU) is None


def test_an_empty_selection_is_refused_with_what_to_do_instead():
    with pytest.raises(GpuSelectionError) as raised:
        pick_gpus([], MIXED_XPU)
    assert str(raised.value) == EMPTY_SELECTION_MESSAGE
    assert raised.value.status_code == 400
    assert "device_map 'cpu'" in str(raised.value)


def test_unknown_and_repeated_indexes_are_refused():
    with pytest.raises(GpuSelectionError, match=r"\[5\] not found.*0 \(NVIDIA"):
        pick_gpus([0, 5], MIXED_XPU)
    with pytest.raises(GpuSelectionError, match="more than once"):
        pick_gpus([1, 1], MIXED_XPU)


def test_order_does_not_matter():
    assert [g.index for g in pick_gpus([2, 0], THREE_RTX)] == [0, 2]


# ------------------------------------------------------------------------- CUDA visibility


def test_nvidia_selection_uses_nvml_numbers_in_pci_order():
    plan = _plan(_config(gpu_indexes=[2, 0]), THREE_RTX, accel="cuda")
    assert plan.worker_env == {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "0,2"}
    assert plan.index_map == {0: 0, 2: 1}
    assert [d["engine_device"] for d in plan.devices] == ["cuda:0", "cuda:1"]


def test_an_inherited_cuda_visible_devices_bounds_the_selection():
    # The service runs on cards 1 and 2 only; /system/resources still lists NVML's three.
    assert cuda_env([THREE_RTX[2]], "1,2")["CUDA_VISIBLE_DEVICES"] == "2"
    with pytest.raises(GpuSelectionError, match=r"hidden from this service.*\[1, 2\]"):
        cuda_env([THREE_RTX[0]], "1,2")
    with pytest.raises(GpuSelectionError, match="none"):
        cuda_env([THREE_RTX[0]], "")


def test_an_inherited_list_of_uuids_is_looked_up_and_mig_is_refused():
    uuids = {"GPU-aaaa-1111": 0, "GPU-bbbb-2222": 1}
    assert cuda_env([THREE_RTX[1]], "GPU-bbbb", lambda: uuids)["CUDA_VISIBLE_DEVICES"] == "1"
    with pytest.raises(GpuSelectionError, match="cannot be matched"):
        cuda_env([THREE_RTX[1]], "MIG-1234", lambda: uuids)


def test_a_negative_entry_ends_the_list_as_cuda_reads_it():
    with pytest.raises(GpuSelectionError, match="hidden"):
        cuda_env([THREE_RTX[2]], "0,-1,2")


# -------------------------------------------------------------------- mixed NVIDIA + Intel


def test_intel_on_an_xpu_install_gets_a_level_zero_selector():
    plan = _plan(_config(gpu_indexes=[1]), MIXED_XPU, accel="xpu")
    assert plan.worker_env == {"ONEAPI_DEVICE_SELECTOR": "level_zero:0"}
    assert plan.index_map == {1: 0}
    assert plan.devices[0]["engine_device"] == "xpu:0"


def test_an_inherited_oneapi_selector_cannot_be_translated():
    with pytest.raises(GpuSelectionError, match="ONEAPI_DEVICE_SELECTOR"):
        _plan(
            _config(gpu_indexes=[1]),
            MIXED_XPU,
            accel="xpu",
            env={"ONEAPI_DEVICE_SELECTOR": "level_zero:1"},
        )


def test_transformers_cannot_mix_vendors():
    with pytest.raises(GpuSelectionError, match="one GPU vendor at a time"):
        _plan(_config(gpu_indexes=[0, 1]), MIXED_XPU)


def test_nvidia_on_an_xpu_install_is_refused_for_torch_engines():
    with pytest.raises(GpuSelectionError, match="set up for XPU.*needs the CUDA environment"):
        _plan(_config(gpu_indexes=[0]), MIXED_XPU, accel="xpu")


def test_a_card_only_the_os_knows_points_at_its_environment():
    with pytest.raises(GpuSelectionError, match="not visible to this install's PyTorch.*XPU env"):
        _plan(_config(gpu_indexes=[1]), MIXED_CUDA, accel="cuda")


def test_torch_accel_prefers_the_installers_word(monkeypatch):
    assert torch_accel("xpu") == "xpu"
    monkeypatch.setattr("importlib.metadata.version", lambda name: "2.9.1+xpu")
    assert torch_accel("") == "xpu"
    monkeypatch.setattr("importlib.metadata.version", lambda name: "2.9.1+cu128")
    assert torch_accel("") == "cuda"


# --------------------------------------------------------------- max_memory / device_map


def test_max_memory_and_device_map_follow_the_selection():
    memory, device_map = remap_device_fields({2: "10GiB", "cpu": "30GiB"}, "cuda:2", {0: 0, 2: 1})
    assert memory == {1: "10GiB", "cpu": "30GiB"}
    assert device_map == "cuda:1"
    memory, device_map = remap_device_fields({"2": "9GiB"}, {"lm_head": 2, "x": "cpu"}, {2: 0})
    assert memory == {"0": "9GiB"} and device_map == {"lm_head": 0, "x": "cpu"}


def test_nothing_is_remapped_without_a_selection():
    assert remap_device_fields({0: "1GiB"}, "auto", {}) == ({0: "1GiB"}, "auto")


def test_a_gpu_number_outside_the_selection_is_refused_at_the_api():
    with pytest.raises(GpuSelectionError, match="max_memory names GPU 0"):
        _plan(_config(gpu_indexes=[2], max_memory={0: "10GiB"}), THREE_RTX, accel="cuda")


def test_the_worker_applies_the_environment_and_the_numbers(monkeypatch):
    for key in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER"):
        monkeypatch.delenv(key, raising=False)
    plan = _plan(
        _config(gpu_indexes=[2], max_memory={2: "10GiB", "cpu": "20GiB"}, device_map="cuda:2"),
        THREE_RTX,
        accel="cuda",
    )
    applied = mip._apply_gpu_selection(
        _config(gpu_indexes=[2], max_memory={2: "10GiB", "cpu": "20GiB"}, device_map="cuda:2"),
        plan.for_worker(),
    )
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "2"
    assert os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert applied.max_memory == {0: "10GiB", "cpu": "20GiB"}
    assert applied.device_map == "cuda:0"


# -------------------------------------------------------------------------------- vLLM


def test_vllm_tensor_parallel_follows_the_count():
    plan = _plan(_config("vllm", gpu_indexes=[0, 1]), TWO_RTX, accel="cuda")
    assert plan.config_updates == {"vllm_tensor_parallel_size": 2}
    assert plan.worker_env["CUDA_VISIBLE_DEVICES"] == "0,1"


def test_vllm_tensor_parallel_that_disagrees_is_refused():
    with pytest.raises(GpuSelectionError, match="does not match the 2 GPU"):
        _plan(
            _config("vllm", gpu_indexes=[0, 1], vllm_tensor_parallel_size=1),
            TWO_RTX,
            accel="cuda",
        )
    # Given and matching is fine.
    plan = _plan(
        _config("vllm", gpu_indexes=[0, 1], vllm_tensor_parallel_size=2), TWO_RTX, accel="cuda"
    )
    assert plan.config_updates == {}


def test_vllm_pipeline_parallel_in_extra_args_counts():
    plan = _plan(
        _config(
            "vllm", gpu_indexes=[0, 1], vllm_server_extra_args=["--pipeline-parallel-size", "2"]
        ),
        TWO_RTX,
        accel="cuda",
    )
    assert plan.config_updates == {"vllm_tensor_parallel_size": 1}


def test_vllm_on_intel_selects_through_level_zero():
    plan = _plan(_config("vllm", gpu_indexes=[1]), MIXED_XPU, accel="xpu")
    assert plan.worker_env == {"ONEAPI_DEVICE_SELECTOR": "level_zero:0"}


# --------------------------------------------------------------------------- llama.cpp


def test_vulkan_ids_are_matched_by_name_not_number():
    # Vulkan0 is the Arc here, though /system/resources lists the RTX as 0.
    assert llama_device_for([MIXED_XPU[1]], MIXED_XPU, VULKAN_MIXED) == "Vulkan0"
    assert llama_device_for([MIXED_XPU[0]], MIXED_XPU, VULKAN_MIXED) == "Vulkan1"


def test_llama_maps_each_card_to_its_own_vulkan_id():
    # With the environment unknown nothing is refused, which isolates the id mapping.
    plan = _plan(_config("llama_server", gpu_indexes=[0, 1]), MIXED_XPU, llama_devices=VULKAN_MIXED)
    assert plan.config_updates == {"llama_server_device": "Vulkan1,Vulkan0"}
    assert [d["engine_device"] for d in plan.devices] == ["Vulkan1", "Vulkan0"]


@pytest.mark.parametrize("engine", ["llama_server", "strata"])
def test_no_engine_takes_a_card_of_the_other_environment(engine):
    # The Vulkan build lists the RTX, and a CUDA Strata engine could drive it, but on an XPU
    # install every engine keeps to the Intel cards.
    config = _config(engine, gpu_indexes=[0])
    with pytest.raises(GpuSelectionError, match="not a GPU of this backend's XPU environment"):
        _plan(config, MIXED_XPU, accel="xpu", llama_devices=VULKAN_MIXED, strata_backend="cuda")
    with pytest.raises(GpuSelectionError, match="XPU environment"):
        _plan(
            _config("llama_server", gpu_indexes=[0, 1]),
            MIXED_XPU,
            accel="xpu",
            llama_devices=VULKAN_MIXED,
        )


def test_a_build_with_cuda_and_vulkan_uses_cuda_for_the_rtx():
    assert llama_device_for([MIXED_XPU[0]], MIXED_XPU, CUDA_AND_VULKAN) == "CUDA0"
    assert llama_device_for([MIXED_XPU[1]], MIXED_XPU, CUDA_AND_VULKAN) == "Vulkan1"


def test_lspci_names_still_find_the_vulkan_card():
    # "Battlemage G31 [Arc Pro B70]" and "Arc(TM) Pro B70 Graphics" share {arc, pro, b70}.
    assert llama_device_for([MIXED_CUDA[1]], MIXED_CUDA, VULKAN_MIXED) == "Vulkan0"


def test_identical_cards_pair_in_order():
    devices = [
        _llama("CUDA0", "NVIDIA GeForce RTX 3090"),
        _llama("CUDA1", "NVIDIA GeForce RTX 3090"),
    ]
    assert llama_device_for([TWO_RTX[1]], TWO_RTX, devices) == "CUDA1"


# F-0146 (ci-cuda): the service runs with CUDA_VISIBLE_DEVICES=1 on two identical cards. NVML
# still lists both, the CUDA build lists one CUDA0, and pairing 2 cards against 1 matched none.
HIDDEN_GPU0_LLAMA = [_llama("CUDA0", "NVIDIA GeForce RTX 3090")]


def test_a_card_hidden_by_cuda_visible_devices_is_left_out_before_pairing():
    matched = match_llama_devices(TWO_RTX, HIDDEN_GPU0_LLAMA, cuda_visible={1})
    assert {i: d.id for i, d in matched.items()} == {1: "CUDA0"}
    assert gpu_indexes_for_llama_device("CUDA0", TWO_RTX, HIDDEN_GPU0_LLAMA, {1}) == [1]


def test_a_llama_load_on_the_visible_one_of_two_identical_cards_gets_its_device():
    config = _config("llama_server", gpu_indexes=[1])
    env = {"CUDA_VISIBLE_DEVICES": "1"}
    plan = _plan(config, TWO_RTX, accel="cuda", env=env, llama_devices=HIDDEN_GPU0_LLAMA)
    assert plan is not None
    assert plan.config_updates == {"llama_server_device": "CUDA0"}


def test_the_picker_offers_llama_server_on_the_visible_card_only():
    result = _available(
        TWO_RTX,
        accel="cuda",
        env={"CUDA_VISIBLE_DEVICES": "1"},
        llama_devices=HIDDEN_GPU0_LLAMA,
    )
    assert "llama_server" not in result.engines[0]
    assert "llama_server" in result.engines[1]
    assert result.defaults["llama_server"] == [1]


def test_the_hidden_card_is_refused_as_hidden_not_as_unmatched():
    # F-0147: the 400 used to say "cannot be matched ... use llama_server_device instead".
    config = _config("llama_server", gpu_indexes=[0])
    env = {"CUDA_VISIBLE_DEVICES": "1"}
    with pytest.raises(GpuSelectionError, match="hidden from this service") as raised:
        _plan(config, TWO_RTX, accel="cuda", env=env, llama_devices=HIDDEN_GPU0_LLAMA)
    assert "llama_server_device" not in str(raised.value)
    result = _available(TWO_RTX, accel="cuda", env=env, llama_devices=HIDDEN_GPU0_LLAMA)
    assert "hidden from this service" in result.issues[0]["llama_server"]


def test_vulkan_ignores_cuda_visible_devices_so_its_devices_still_pair_with_every_card():
    devices = [
        _llama("Vulkan0", "NVIDIA GeForce RTX 3090"),
        _llama("Vulkan1", "NVIDIA GeForce RTX 3090"),
    ]
    matched = match_llama_devices(TWO_RTX, devices, cuda_visible={1})
    assert {i: d.id for i, d in matched.items()} == {0: "Vulkan0", 1: "Vulkan1"}


def test_an_igpu_and_an_arc_pair_by_name_then_by_elimination():
    gpus = [
        _intel_sysfs(0, "Intel Corporation Arrow Lake-S [Intel Graphics]", integrated=True),
        _intel_sysfs(1, "Intel Corporation Battlemage G31 [Arc Pro B70]"),
    ]
    devices = [
        _llama("Vulkan0", "Intel(R) Arc(TM) Pro B70 Graphics"),
        _llama("Vulkan1", "Intel(R) Graphics (ARL)"),
    ]
    matched = match_llama_devices(gpus, devices)
    assert {i: d.id for i, d in matched.items()} == {1: "Vulkan0", 0: "Vulkan1"}


def test_a_card_the_build_cannot_place_is_refused_not_guessed():
    gpus = [
        _intel_sysfs(0, "Intel GPU (0000:03:00.0)"),
        _intel_sysfs(1, "Intel GPU (0000:04:00.0)"),
    ]
    devices = [
        _llama("Vulkan0", "Intel(R) Arc(TM) B580"),
        _llama("Vulkan1", "Intel(R) Arc(TM) B570"),
    ]
    with pytest.raises(GpuSelectionError, match="llama_server_device instead"):
        llama_device_for([gpus[0]], gpus, devices)


def test_llama_server_device_that_agrees_is_fine_and_one_that_differs_is_refused():
    agree = _config("llama_server", gpu_indexes=[1], llama_server_device="vulkan0")
    assert _plan(agree, MIXED_XPU, llama_devices=VULKAN_MIXED) is not None
    differ = _config("llama_server", gpu_indexes=[1], llama_server_device="Vulkan1")
    with pytest.raises(GpuSelectionError, match="Give one of them"):
        _plan(differ, MIXED_XPU, llama_devices=VULKAN_MIXED)


def test_a_device_in_extra_args_cannot_be_combined():
    config = _config(
        "llama_server", gpu_indexes=[1], llama_server_extra_args=["--device", "Vulkan1"]
    )
    with pytest.raises(GpuSelectionError, match="give one"):
        _plan(config, MIXED_XPU, llama_devices=VULKAN_MIXED)


def test_without_the_build_list_the_cards_cannot_be_named():
    with pytest.raises(GpuSelectionError) as raised:
        _plan(
            _config("llama_server", gpu_indexes=[1]),
            MIXED_XPU,
            llama_devices=None,
            llama_probe_error="llama-server not found",
        )
    assert raised.value.status_code == 503


def test_a_pinned_device_is_reported_back_as_indexes():
    assert gpu_indexes_for_llama_device("Vulkan0", MIXED_XPU, VULKAN_MIXED) == [1]
    assert gpu_indexes_for_llama_device("Vulkan1,Vulkan0", MIXED_XPU, VULKAN_MIXED) == [0, 1]
    assert gpu_indexes_for_llama_device("SYCL3", MIXED_XPU, VULKAN_MIXED) is None


# ------------------------------------------------------------------------------- Strata


def test_strata_takes_one_gpu():
    with pytest.raises(GpuSelectionError, match="one GPU"):
        _plan(_config("strata", gpu_indexes=[0, 1]), TWO_RTX, strata_backend="cuda")


def test_strata_cuda_gets_the_nvml_number_in_its_run_config():
    plan = _plan(_config("strata", gpu_indexes=[2]), THREE_RTX, strata_backend="cuda")
    assert plan.strata_gpu == 2 and plan.worker_env == {}
    run = apply_gpu_selection({"gpu": 0, "args": ["--x"]}, plan.for_worker())
    assert run["gpu"] == 2


def test_strata_sycl_gets_a_selector_in_its_run_config_env():
    plan = _plan(_config("strata", gpu_indexes=[1]), MIXED_XPU, strata_backend="sycl")
    run = apply_gpu_selection({"env": {"STRATA_X": "1"}}, plan.for_worker())
    assert run["env"] == {"STRATA_X": "1", "ONEAPI_DEVICE_SELECTOR": "level_zero:0"}


def test_strata_refuses_a_card_of_the_other_build():
    with pytest.raises(GpuSelectionError, match="sycl build"):
        _plan(_config("strata", gpu_indexes=[0]), MIXED_XPU, strata_backend="sycl")


# -------------------------------------------------------------------- worker and the API


class _AliveProcess:
    pid = 1

    def is_alive(self) -> bool:
        return True


def test_a_worker_that_loaded_with_other_gpus_is_replaced(monkeypatch):
    proc = mip.ModelInferenceProcess()
    events: list[str] = []
    sent: list[dict] = []

    class _Queue:
        def put(self, item, *a, **k):
            sent.append(item)

    def start():
        events.append("start")
        proc.process = _AliveProcess()  # pyright: ignore[reportAttributeAccessIssue]
        proc.request_queue = _Queue()  # pyright: ignore[reportAttributeAccessIssue]
        proc._worker_env = None

    def stop(*a, **k):
        events.append("stop")
        proc.process = None

    monkeypatch.setattr(proc, "start_process", start)
    monkeypatch.setattr(proc, "stop_process", stop)
    monkeypatch.setattr(proc, "_reap_engine_servers", lambda: None)

    first = {"env": {"CUDA_VISIBLE_DEVICES": "1"}}
    proc.load_model(_config(), first)
    proc.load_model(_config(), first)  # same GPUs: the worker is kept
    proc.load_model(_config())  # none: CUDA already saw card 1 only, so a new worker
    assert events == ["start", "stop", "start"]
    assert sent[0]["gpu_selection"] == first and sent[-1]["gpu_selection"] is None


def test_the_load_endpoint_answers_an_empty_selection_with_400(monkeypatch):
    monkeypatch.setattr(
        app_module.system_monitor,
        "get_gpu_resource",
        lambda mode: GPUResource(available=True, gpus=MIXED_XPU),
    )
    with pytest.raises(HTTPException) as raised:
        asyncio.run(app_module._apply_gpu_selection(_config(gpu_indexes=[])))
    assert raised.value.status_code == 400
    assert raised.value.detail == EMPTY_SELECTION_MESSAGE


def test_the_load_endpoint_fills_in_the_llama_device(monkeypatch):
    monkeypatch.setattr(app_module, "TRUSTA_ACCEL", "xpu")
    monkeypatch.setattr(
        app_module.system_monitor,
        "get_gpu_resource",
        lambda mode: GPUResource(available=True, gpus=MIXED_XPU),
    )
    monkeypatch.setattr(
        app_module,
        "list_llama_devices",
        lambda binary=None: app_module.LlamaDevicesResponse(
            available=True, binary="llama-server", devices=VULKAN_MIXED
        ),
    )
    original = _config("llama_server", gpu_indexes=[1])
    config, plan = asyncio.run(app_module._apply_gpu_selection(original))
    assert config.llama_server_device == "Vulkan0" and config.gpu_indexes == [1]
    assert original.llama_server_device is None
    assert plan is not None and plan.devices[0]["index"] == 1


def test_the_status_reports_the_selection_and_the_devices():
    status = ModelStatus(
        loaded=True,
        gpu_indexes=[1],
        gpu_devices=[{"index": 1, "vendor": "intel", "name": "B70", "engine_device": "Vulkan0"}],
    )
    assert status.gpu_indexes == [1] and status.gpu_devices[0]["engine_device"] == "Vulkan0"
    assert ModelStatus(loaded=True).gpu_indexes is None


# ------------------------------------------------- /system/resources: each card, each engine

ALL_ENGINES = [
    InferenceEngine.TRANSFORMERS,
    InferenceEngine.VLLM,
    InferenceEngine.LLAMA_SERVER,
    InferenceEngine.STRATA,
]
CUDA_ONLY_LLAMA = [_llama("CUDA0", "NVIDIA GeForce RTX 5060 Ti")]


def _available(gpus, **kwargs):
    kwargs.setdefault("engines", ALL_ENGINES)
    kwargs.setdefault("env", {})
    return engine_availability(gpus, **kwargs)


def test_a_cuda_environment_lists_the_intel_card_and_says_it_needs_xpu():
    result = _available(
        MIXED_CUDA, accel="cuda", llama_devices=CUDA_ONLY_LLAMA, strata_backend="cuda"
    )
    assert result.engines[0] == ["transformers", "vllm", "llama_server", "strata"]
    assert result.engines[1] == []
    for engine in ("transformers", "vllm", "llama_server"):
        assert "needs the XPU environment" in result.issues[1][engine]
    assert result.defaults == {"transformers": [0], "vllm": [0], "llama_server": [0], "strata": [0]}


def test_an_xpu_environment_offers_the_rtx_to_no_engine_even_through_vulkan():
    result = _available(MIXED_XPU, accel="xpu", llama_devices=VULKAN_MIXED, strata_backend="sycl")
    assert result.engines[0] == []
    for engine in ("transformers", "vllm", "llama_server", "strata"):
        assert "needs the CUDA environment" in result.issues[0][engine]
    # The id is still reported, so the picker can name the card.
    assert result.llama[0].backend == "Vulkan"
    assert result.engines[1] == ["transformers", "vllm", "llama_server", "strata"]
    assert result.defaults["llama_server"] == [1] and result.defaults["transformers"] == [1]


def test_an_xpu_install_with_the_cuda_llama_build_has_no_llama_card():
    # setup_env's auto llama backend is CUDA whenever nvidia-smi works, whatever TRUSTA_ACCEL:
    # that build lists only the RTX, which belongs to the other environment.
    result = _available(
        MIXED_XPU, accel="xpu", llama_devices=CUDA_ONLY_LLAMA, strata_backend="sycl"
    )
    assert "needs the CUDA environment" in result.issues[0]["llama_server"]
    assert "lists no device" in result.issues[1]["llama_server"]
    assert result.defaults["llama_server"] == [] and result.defaults["transformers"] == [1]


def test_an_environment_that_does_not_say_defaults_to_cuda_first():
    result = _available(MIXED_XPU, accel=None, llama_devices=VULKAN_MIXED, strata_backend="cuda")
    assert result.defaults["transformers"] == [0] and result.defaults["llama_server"] == [0]


def test_defaults_prefer_discrete_cards_and_give_strata_one():
    igpu = _intel_xpu(0, 0, "Intel(R) Graphics")
    igpu.is_integrated = True
    gpus = [igpu, _intel_xpu(1, 1), _intel_xpu(2, 2)]
    result = _available(gpus, accel="xpu", strata_backend="sycl", llama_devices=None)
    assert result.defaults["transformers"] == [1, 2]
    assert result.defaults["strata"] == [1]
    assert result.defaults["llama_server"] == []


def test_an_unreadable_llama_list_is_a_reason_not_a_failure():
    result = _available(TWO_RTX, accel="cuda", llama_devices=None, llama_probe_error="not found")
    assert result.issues[0]["llama_server"] == (
        "llama-server's device list could not be read (not found)."
    )
    assert result.engines[0][:2] == ["transformers", "vllm"]


def test_a_card_hidden_from_the_service_is_not_offered():
    result = _available(THREE_RTX, accel="cuda", env={"CUDA_VISIBLE_DEVICES": "1,2"})
    assert "transformers" not in result.engines[0] and "transformers" in result.engines[1]
    assert "hidden" in result.issues[0]["transformers"]


def test_only_supported_engines_get_rules_and_defaults():
    result = _available(
        TWO_RTX, engines=[InferenceEngine.TRANSFORMERS, InferenceEngine.LLAMA_SERVER], accel="cuda"
    )
    assert result.rules == {"transformers": "same_backend", "llama_server": "same_backend"}
    assert set(result.defaults) == {"transformers", "llama_server"}


@pytest.mark.parametrize(
    ("gpus", "accel", "llama", "strata"),
    [
        (MIXED_CUDA, "cuda", CUDA_ONLY_LLAMA, "cuda"),
        (MIXED_XPU, "xpu", VULKAN_MIXED, "sycl"),
        (MIXED_XPU, "cuda", CUDA_AND_VULKAN, "cuda"),
    ],
)
def test_the_picker_and_the_load_agree(gpus, accel, llama, strata):
    # What /system/resources offers for a card loads, and what it refuses the load refuses.
    # The torch engines and Strata run the very same check, so the words match too; llama
    # words its "no device" for a list of cards rather than for one.
    result = _available(gpus, accel=accel, llama_devices=llama, strata_backend=strata)
    for gpu in gpus:
        for engine in ALL_ENGINES:
            config = _config(str(engine.value), gpu_indexes=[gpu.index])
            kwargs = {"accel": accel, "llama_devices": llama, "strata_backend": strata}
            issue = result.issues[gpu.index].get(str(engine.value))
            if issue is None:
                assert _plan(config, gpus, **kwargs) is not None
            else:
                with pytest.raises(GpuSelectionError) as raised:
                    _plan(config, gpus, **kwargs)
                if engine != InferenceEngine.LLAMA_SERVER:
                    assert str(raised.value) == issue


def _patch_resources(monkeypatch, llama):
    monkeypatch.setattr(app_module, "list_llama_devices", lambda binary=None: llama)
    monkeypatch.setattr(app_module, "TRUSTA_ACCEL", "xpu")
    monkeypatch.setattr(
        app_module,
        "supported_engines",
        lambda: [InferenceEngine.TRANSFORMERS, InferenceEngine.LLAMA_SERVER],
    )


def test_the_resources_spec_says_what_each_card_is_to_each_engine(monkeypatch):
    _patch_resources(
        monkeypatch,
        app_module.LlamaDevicesResponse(
            available=True, binary="llama-server", devices=VULKAN_MIXED
        ),
    )
    original = GPUResource(available=True, gpus=MIXED_XPU)
    annotated = app_module._annotate_gpu_engines(original)
    rtx, arc = annotated.gpus
    assert rtx.native_accel == "cuda" and rtx.engines == []
    assert rtx.llama_device == "Vulkan1" and rtx.llama_backend == "Vulkan"
    assert "transformers" in (rtx.engine_issues or {})
    assert arc.native_accel == "xpu" and arc.engines == ["transformers", "llama_server"]
    assert annotated.environment is not None
    assert annotated.environment.accel == "xpu"
    assert annotated.environment.llama_backends == ["Vulkan"]
    assert annotated.default_gpu_indexes == {"transformers": [1], "llama_server": [1]}
    assert annotated.selection_rules == {
        "transformers": "same_backend",
        "llama_server": "same_backend",
    }
    # The monitor's own object is left alone.
    assert original.gpus[0].engines is None and original.environment is None


def test_the_resources_spec_survives_a_failure_to_work_it_out(monkeypatch):
    def broken(binary=None):
        raise RuntimeError("boom")

    monkeypatch.setattr(app_module, "list_llama_devices", broken)
    original = GPUResource(available=True, gpus=TWO_RTX)
    assert app_module._annotate_gpu_engines(original) is original
