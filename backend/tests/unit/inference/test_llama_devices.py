"""llama-server's own device list: what `--device` takes, and which one suits the install."""

import subprocess

import pytest
from fastapi.testclient import TestClient

import service.app as app_module
from service.inference import llama_devices
from service.inference.llama_devices import (
    LlamaDevice,
    LlamaDevicesResponse,
    default_device_for,
    list_llama_devices,
    parse_list_devices,
)

pytestmark = pytest.mark.inference

# The shape llama-server prints, from its source (the `Available devices:` block in
# common/arg.cpp), with the loader chatter a Vulkan build puts before it. Not captured from a
# particular machine: the names and sizes are made up.
TWO_CARDS = """\
ggml_vulkan: Found 2 Vulkan devices:
ggml_vulkan: 0 = NVIDIA GeForce RTX 5060 Ti (NVIDIA) | uma: 0 | fp16: 1 | warp size: 32
ggml_vulkan: 1 = Intel(R) Arc(TM) B580 Graphics (Intel) | uma: 0 | fp16: 1 | warp size: 32
Available devices:
  Vulkan0: NVIDIA GeForce RTX 5060 Ti (16311 MiB, 15870 MiB free)
  Vulkan1: Intel(R) Arc(TM) B580 Graphics (12272 MiB, 12100 MiB free)
"""


def _local_client() -> TestClient:
    return TestClient(app_module.app, client=("127.0.0.1", 50000), base_url="http://127.0.0.1")


@pytest.fixture(autouse=True)
def _fresh_cache():
    llama_devices._cache.clear()
    yield
    llama_devices._cache.clear()


# ----------------------------------------------------------------------- parsing


def test_the_device_lines_are_read_and_the_loader_chatter_is_not():
    devices = parse_list_devices(TWO_CARDS)
    assert [d.id for d in devices] == ["Vulkan0", "Vulkan1"]
    nvidia, intel = devices
    assert (nvidia.backend, nvidia.vendor, nvidia.total_mib, nvidia.free_mib) == (
        "Vulkan",
        "nvidia",
        16311,
        15870,
    )
    # A name with parentheses of its own is not cut short by them.
    assert intel.name == "Intel(R) Arc(TM) B580 Graphics"
    assert intel.vendor == "intel"


def test_an_older_build_that_prints_no_free_figure_still_parses():
    (device,) = parse_list_devices("Available devices:\n  CUDA0: NVIDIA GeForce RTX 3090 (24575 MiB)\n")
    assert (device.id, device.backend, device.total_mib, device.free_mib) == (
        "CUDA0",
        "CUDA",
        24575,
        None,
    )


def test_nothing_that_looks_like_a_device_is_an_empty_list():
    assert parse_list_devices("") == []
    assert parse_list_devices("Available devices:\nerror: no devices found\n") == []


def test_an_unfamiliar_vendor_is_left_unnamed_not_guessed():
    (device,) = parse_list_devices("  SYCL0: Some New Accelerator (8000 MiB, 7000 MiB free)\n")
    assert device.vendor is None


# ------------------------------------------------------------------- the suggestion


def _listing(*pairs: tuple[str, str, int]) -> list[LlamaDevice]:
    return parse_list_devices(
        "\n".join(f"  {i}: {name} ({mib} MiB, {mib} MiB free)" for i, name, mib in pairs)
    )


BOTH = _listing(("Vulkan0", "NVIDIA GeForce RTX 5060 Ti", 16311), ("Vulkan1", "Intel(R) Graphics", 9000))


def test_intel_is_suggested_when_an_unpinned_build_would_pick_the_other_card():
    assert default_device_for("xpu", BOTH) == "Vulkan1"


def test_nothing_is_suggested_for_cuda_or_when_the_choice_changes_nothing():
    assert default_device_for("cuda", BOTH) is None
    assert default_device_for("", BOTH) is None
    only_intel = _listing(("Vulkan0", "Intel(R) Graphics", 9000))
    assert default_device_for("xpu", only_intel) is None
    only_nvidia = _listing(("Vulkan0", "NVIDIA GeForce RTX 5060 Ti", 16311))
    assert default_device_for("xpu", only_nvidia) is None


def test_among_several_intel_devices_the_largest_wins():
    devices = _listing(
        ("Vulkan0", "NVIDIA GeForce RTX 5060 Ti", 16311),
        ("Vulkan1", "Intel(R) Graphics", 9000),
        ("Vulkan2", "Intel(R) Arc(TM) B580 Graphics", 12272),
    )
    assert default_device_for("xpu", devices) == "Vulkan2"


# --------------------------------------------------------------------- asking the binary


class _Done:
    def __init__(self, stdout="", stderr="", returncode=0):
        self.stdout, self.stderr, self.returncode = stdout, stderr, returncode


def test_the_binary_is_asked_with_an_argument_list(monkeypatch):
    seen = {}

    def run(cmd, **kwargs):
        seen["cmd"] = cmd
        return _Done(stdout=TWO_CARDS)

    monkeypatch.setattr(llama_devices.subprocess, "run", run)
    monkeypatch.setattr(llama_devices, "TRUSTA_ACCEL", "xpu")
    result = list_llama_devices("C:/llama/llama-server.exe")
    assert seen["cmd"] == ["C:/llama/llama-server.exe", "--list-devices"]
    assert result.available and result.suggested_device == "Vulkan1"


def test_a_list_printed_on_stderr_is_still_found(monkeypatch):
    monkeypatch.setattr(
        llama_devices.subprocess, "run", lambda cmd, **kw: _Done(stderr=TWO_CARDS)
    )
    assert len(list_llama_devices("llama-server").devices) == 2


def test_a_missing_binary_is_reported_not_raised(monkeypatch):
    def run(cmd, **kwargs):
        raise FileNotFoundError(cmd[0])

    monkeypatch.setattr(llama_devices.subprocess, "run", run)
    result = list_llama_devices("no-such-llama")
    assert not result.available and "not found" in (result.error or "")


def test_a_binary_that_hangs_is_reported(monkeypatch):
    def run(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, 30)

    monkeypatch.setattr(llama_devices.subprocess, "run", run)
    result = list_llama_devices("llama-server")
    assert not result.available and "did not answer" in (result.error or "")


def test_a_failing_binary_says_why(monkeypatch):
    monkeypatch.setattr(
        llama_devices.subprocess,
        "run",
        lambda cmd, **kw: _Done(stderr="error: unknown argument: --list-devices\n", returncode=1),
    )
    result = list_llama_devices("llama-server")
    assert not result.available
    assert "exited with 1" in (result.error or "") and "unknown argument" in (result.error or "")


def test_a_good_answer_is_remembered_briefly_and_a_failure_is_not(monkeypatch):
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        return _Done(stdout=TWO_CARDS)

    monkeypatch.setattr(llama_devices.subprocess, "run", run)
    list_llama_devices("llama-server")
    list_llama_devices("llama-server")
    assert len(calls) == 1

    llama_devices._cache.clear()
    monkeypatch.setattr(
        llama_devices.subprocess, "run", lambda cmd, **kw: _Done(returncode=2)
    )
    list_llama_devices("llama-server")
    assert not llama_devices._cache


# --------------------------------------------------------------------------- the API


def test_the_endpoint_returns_the_listing(monkeypatch):
    listing = LlamaDevicesResponse(
        available=True,
        binary="llama-server",
        devices=parse_list_devices(TWO_CARDS),
        suggested_device="Vulkan1",
    )
    asked = []
    monkeypatch.setattr(
        app_module, "list_llama_devices", lambda binary: asked.append(binary) or listing
    )
    response = _local_client().get("/system/llama-devices", params={"binary": "other-llama"})
    assert response.status_code == 200
    body = response.json()
    assert body["available"] is True
    assert [d["id"] for d in body["devices"]] == ["Vulkan0", "Vulkan1"]
    assert body["suggested_device"] == "Vulkan1"
    assert asked == ["other-llama"]


def test_the_endpoint_reports_an_unusable_binary_in_the_body(monkeypatch):
    monkeypatch.setattr(
        app_module,
        "list_llama_devices",
        lambda binary: LlamaDevicesResponse(
            available=False, binary="llama-server", devices=[], error="llama-server not found"
        ),
    )
    response = _local_client().get("/system/llama-devices")
    assert response.status_code == 200
    assert response.json()["available"] is False


# ------------------------------------------------------------- a device that is not there


from service.inference.llama_devices import (  # noqa: E402
    DevicePolicy,
    check_device,
    resolve_llama_device,
)

VULKAN_BOTH = parse_list_devices(TWO_CARDS)


def test_a_device_the_build_has_is_fine_including_lists_and_none():
    assert check_device("Vulkan1", VULKAN_BOTH) is None
    assert check_device("vulkan0", VULKAN_BOTH) is None
    assert check_device("Vulkan0, Vulkan1", VULKAN_BOTH) is None
    assert check_device("none", VULKAN_BOTH) is None


def test_a_device_it_does_not_have_is_refused_with_what_it_does_have():
    message = check_device("CUDA0", VULKAN_BOTH)
    assert message is not None
    assert "CUDA0" in message and "Vulkan0 (NVIDIA GeForce RTX 5060 Ti)" in message
    assert "Vulkan1 (Intel(R) Arc(TM) B580 Graphics)" in message


def test_only_the_missing_part_of_a_list_is_named():
    message = check_device("Vulkan0,CUDA1", VULKAN_BOTH)
    assert message is not None
    named = message.split("Available")[0]
    assert "CUDA1" in named and "Vulkan0" not in named


def test_nothing_is_claimed_from_a_list_that_could_not_be_read():
    assert check_device("CUDA0", []) is None


def _answer(monkeypatch, devices, *, available=True, accel="xpu"):
    asked = []

    def fake(binary=None):
        asked.append(binary)
        return LlamaDevicesResponse(available=available, binary="llama-server", devices=devices)

    monkeypatch.setattr(llama_devices, "list_llama_devices", fake)
    monkeypatch.setattr(llama_devices, "TRUSTA_ACCEL", accel)
    return asked


def test_a_load_that_names_a_missing_device_is_refused(monkeypatch):
    _answer(monkeypatch, VULKAN_BOTH)
    policy = resolve_llama_device("CUDA0", None, "llama-server")
    assert policy.error and "Vulkan1" in policy.error
    assert policy.device == "CUDA0" and policy.source == "request"


def test_a_load_that_names_a_device_that_exists_is_left_as_it_is(monkeypatch):
    _answer(monkeypatch, VULKAN_BOTH)
    assert resolve_llama_device("Vulkan0", None) == DevicePolicy("Vulkan0", "request")


def test_with_no_device_named_a_machine_set_up_for_intel_gets_the_intel_card(monkeypatch):
    asked = _answer(monkeypatch, VULKAN_BOTH)
    policy = resolve_llama_device(None, [], "other-llama")
    assert policy == DevicePolicy("Vulkan1", "default")
    assert asked == ["other-llama"]


def test_a_machine_not_set_up_for_intel_is_never_asked_anything(monkeypatch):
    asked = _answer(monkeypatch, VULKAN_BOTH, accel="cuda")
    assert resolve_llama_device(None, None) == DevicePolicy(None, "none")
    assert resolve_llama_device(None, None) == DevicePolicy(None, "none")
    assert asked == []  # no llama-server started for a load that needs no answer


def test_a_default_is_not_made_up_where_it_would_change_nothing(monkeypatch):
    _answer(monkeypatch, _listing_of(("Vulkan0", "Intel(R) Graphics", 9000)))
    assert resolve_llama_device(None, None) == DevicePolicy(None, "none")


def _listing_of(*pairs):
    return parse_list_devices(
        "\n".join(f"  {i}: {name} ({mib} MiB, {mib} MiB free)" for i, name, mib in pairs)
    )


def test_a_device_in_the_loads_own_extra_args_is_the_persons_word(monkeypatch):
    asked = _answer(monkeypatch, VULKAN_BOTH)
    for args in (["--device", "CUDA0"], ["-dev", "CUDA0"], ["--device=CUDA0"]):
        assert resolve_llama_device(None, args) == DevicePolicy(None, "request")
        assert resolve_llama_device("CUDA0", args) == DevicePolicy("CUDA0", "request")
    assert asked == []


def test_a_probe_that_cannot_run_does_not_stop_a_load(monkeypatch):
    _answer(monkeypatch, [], available=False)
    assert resolve_llama_device("CUDA0", None) == DevicePolicy("CUDA0", "request")
    assert resolve_llama_device(None, None) == DevicePolicy(None, "none")


def test_an_unreadable_list_does_not_refuse_a_device(monkeypatch):
    _answer(monkeypatch, [])
    assert resolve_llama_device("CUDA0", None).error is None


# ------------------------------------------------------------------ in the load request


def _config(**fields):
    from service.config_models import InferenceConfig

    return InferenceConfig(
        model_name="demo", model_path="/tmp/demo.gguf", engine="llama_server", **fields
    )


def test_load_refuses_a_missing_device_with_a_400_that_lists_the_real_ones(monkeypatch):
    import asyncio

    from fastapi import HTTPException

    monkeypatch.setattr(
        app_module,
        "resolve_llama_device",
        lambda *a: DevicePolicy("CUDA0", "request", "CUDA0 is not a device. Available: Vulkan0."),
    )
    with pytest.raises(HTTPException) as raised:
        asyncio.run(app_module._apply_llama_device_policy(_config(llama_server_device="CUDA0")))
    assert raised.value.status_code == 400 and "Available: Vulkan0" in raised.value.detail


def test_load_uses_the_default_device_and_says_so_in_the_config_it_returns(monkeypatch):
    import asyncio

    monkeypatch.setattr(
        app_module, "resolve_llama_device", lambda *a: DevicePolicy("Vulkan1", "default")
    )
    original = _config()
    applied = asyncio.run(app_module._apply_llama_device_policy(original))
    assert applied.llama_server_device == "Vulkan1"
    assert original.llama_server_device is None  # the caller's config is not edited


def test_load_goes_ahead_as_asked_when_the_check_itself_fails(monkeypatch):
    import asyncio

    def boom(*args):
        raise RuntimeError("probe broke")

    monkeypatch.setattr(app_module, "resolve_llama_device", boom)
    config = _config(llama_server_device="Vulkan0")
    assert asyncio.run(app_module._apply_llama_device_policy(config)) is config


def test_the_status_reports_the_device_a_load_runs_on(monkeypatch):
    # Without this a page reload cannot say which card a loaded model is on. It was dropped
    # silently once: the status dict had the key and the response model had no field for it.
    from service.config_models import ModelStatus

    assert ModelStatus(loaded=True, llama_server_device="Vulkan1").llama_server_device == "Vulkan1"
    assert ModelStatus(loaded=True).llama_server_device is None
