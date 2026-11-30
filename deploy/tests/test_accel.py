"""Which PyTorch build is installed is decided in accel.py, from gpu.py's list of cards."""

import pytest

from launcher import accel, env_file, gpu, preflight, provision
from launcher.provision import Cancelled


def card(backend, name, usable=True, vendor=None):
    vendor = vendor or {"cuda": "nvidia", "xpu": "intel"}.get(backend, backend)
    return gpu.Device(id=f"{backend}:0", backend=backend, vendor=vendor, name=name, index=0,
                      memory_mb=None, driver="", usable=usable, note="")


RTX = card("cuda", "NVIDIA GeForce RTX 5060 Ti")
ARC = card("xpu", "Intel(R) Arc(TM) B580 Graphics")
CORE_ULTRA = card("xpu", "Intel(R) Graphics")
UHD = card("xpu", "Intel(R) UHD Graphics 630")
AMD = card("", "AMD Radeon RX 7800", usable=False, vendor="amd")
CPU = gpu.Device(id="cpu", backend="cpu", vendor="cpu", name="CPU", index=0, memory_mb=None,
                 driver="", usable=True, note="")


@pytest.fixture
def store(monkeypatch):
    """The launcher state, in memory: these tests must never touch the real state file."""
    values: dict = {}
    monkeypatch.setattr(accel.state, "get", lambda key: values.get(key))
    monkeypatch.setattr(accel.state, "set", lambda key, value: values.__setitem__(key, value))
    monkeypatch.delenv("TRUSTA_ACCEL", raising=False)
    return values


def cards(monkeypatch, *found):
    monkeypatch.setattr(gpu, "devices", lambda refresh=False: list(found) + [CPU])


# ----------------------------------------------------------------------- resolve


def test_one_nvidia_card_needs_no_question():
    r = accel.resolve([RTX, CPU])
    assert (r.accel, r.source) == ("cuda", "only")


def test_one_intel_card_needs_no_question():
    r = accel.resolve([ARC, CPU])
    assert (r.accel, r.source) == ("xpu", "only")


def test_two_real_cards_are_a_question():
    r = accel.resolve([RTX, ARC, CPU])
    assert (r.accel, r.source) == (None, "ask")
    assert [o.accel for o in r.options] == ["cuda", "xpu"]


def test_a_core_ultra_igpu_counts_as_a_real_card():
    # The name is just "Intel(R) Graphics", and the XPU build does drive it.
    assert accel.resolve([RTX, CORE_ULTRA]).source == "ask"


def test_old_intel_igpu_beside_a_geforce_is_not_a_second_choice():
    # Most laptops with a GeForce also carry a UHD part, and offering it is a download
    # that can only fail at the compute check.
    r = accel.resolve([RTX, UHD, CPU])
    assert (r.accel, r.source) == ("cuda", "only")


def test_old_intel_igpu_alone_still_installs_as_it_always_did():
    r = accel.resolve([UHD, CPU])
    assert (r.accel, r.source) == ("xpu", "legacy")


def test_a_remembered_choice_is_obeyed():
    r = accel.resolve([RTX, ARC], stored="xpu")
    assert (r.accel, r.source) == ("xpu", "chosen")


def test_a_remembered_choice_whose_card_is_gone_is_not():
    r = accel.resolve([RTX, CPU], stored="xpu")
    assert (r.accel, r.source) == ("cuda", "only")


def test_the_environment_variable_wins_even_over_detection():
    r = accel.resolve([RTX, CPU], stored="cuda", override="xpu")
    assert (r.accel, r.source) == ("xpu", "forced")


@pytest.mark.parametrize("found", [[CPU], [AMD, CPU], []])
def test_nothing_that_can_run_torch(found):
    r = accel.resolve(found)
    assert (r.accel, r.source) == (None, "none")


def test_an_unusable_card_is_not_offered():
    old_driver = card("cuda", "NVIDIA GeForce GTX 1060", usable=False)
    assert accel.resolve([old_driver, ARC]).accel == "xpu"


# ------------------------------------------------------------------------ settle


def test_settle_asks_and_remembers_the_answer(store, monkeypatch):
    cards(monkeypatch, RTX, ARC)
    asked = []

    def choose(options):
        asked.append([o.accel for o in options])
        return "xpu"

    assert accel.settle(choose) == "xpu"
    assert asked == [["cuda", "xpu"]]
    assert store["accel_choice"] == "xpu"
    # Second time round it is remembered, so it is not asked again.
    assert accel.settle(choose) == "xpu"
    assert len(asked) == 1


def test_unattended_takes_nvidia_as_it_always_did(store, monkeypatch):
    cards(monkeypatch, RTX, ARC)
    assert accel.settle(None) == "cuda"
    assert store["accel_choice"] == "cuda"


@pytest.mark.parametrize("answer", [None, "rocm", ""])
def test_a_missing_or_nonsense_answer_falls_back_to_the_first_option(store, monkeypatch, answer):
    cards(monkeypatch, RTX, ARC)
    assert accel.settle(lambda options: answer) == "cuda"


def test_a_single_card_is_settled_without_asking(store, monkeypatch):
    cards(monkeypatch, ARC)

    def never(_options):
        raise AssertionError("asked a question with one answer")

    assert accel.settle(never) == "xpu"


def test_a_forced_build_is_not_written_down(store, monkeypatch):
    cards(monkeypatch, RTX, ARC)
    monkeypatch.setenv("TRUSTA_ACCEL", "xpu")
    assert accel.settle(None) == "xpu"
    # A variable set for one run must not become the next run's remembered choice.
    assert "accel_choice" not in store


def test_nothing_to_settle_on_a_machine_with_no_usable_card(store, monkeypatch):
    cards(monkeypatch, AMD)
    assert accel.settle(None) is None
    assert "accel_choice" not in store


# --------------------------------------------------- installs that predate the choice


def test_an_existing_install_counts_as_having_chosen_what_it_has(store, monkeypatch):
    cards(monkeypatch, RTX, ARC)
    store["accelerator"] = "xpu"
    # Not asked, and not handed the other one either: an update must not change builds.
    assert accel.settle(lambda options: pytest.fail("asked an installed machine")) == "xpu"


def test_the_users_choice_outranks_what_the_last_setup_reported(store):
    store["accelerator"] = "cuda"
    store["accel_choice"] = "xpu"
    assert accel.stored_choice() == "xpu"


def test_garbage_in_the_state_file_is_ignored(store):
    store["accel_choice"] = "rocm"
    store["accelerator"] = None
    assert accel.stored_choice() is None


# --------------------------------------------------------------------- describe


def test_describe_offers_a_switch_only_with_two_real_cards(store, monkeypatch):
    cards(monkeypatch, RTX, ARC)
    store["accelerator"] = "cuda"
    d = accel.describe()
    assert d["can_switch"] and d["installed"] == "cuda"
    assert [o["accel"] for o in d["options"]] == ["cuda", "xpu"]

    cards(monkeypatch, RTX, UHD)
    assert not accel.describe()["can_switch"]


# ---------------------------------------------------- what reaches setup_env


def test_the_chosen_build_is_named_to_the_windows_script(monkeypatch):
    monkeypatch.setattr(provision.config, "IS_WINDOWS", True)
    assert provision.build_command("xpu")[-2:] == ["-Accel", "xpu"]
    assert "-Accel" not in provision.build_command(None)
    assert "-Accel" not in provision.build_command("rocm")


def test_the_linux_script_is_told_through_the_environment_not_a_parameter(monkeypatch):
    # setup_env.sh has TRUSTA_ACCEL and no -Accel; naming it twice would be a second source.
    monkeypatch.setattr(provision.config, "IS_WINDOWS", False)
    command = provision.build_command("xpu")
    assert command[0] == "bash" and "-Accel" not in command
    monkeypatch.delenv("TRUSTA_ACCEL", raising=False)
    assert provision.build_env("xpu")["TRUSTA_ACCEL"] == "xpu"


def test_the_chosen_build_is_named_to_the_environment(monkeypatch):
    monkeypatch.delenv("TRUSTA_ACCEL", raising=False)
    assert provision.build_env("cuda")["TRUSTA_ACCEL"] == "cuda"
    # With nothing decided, nothing is invented: setup_env is left to look for itself.
    assert "TRUSTA_ACCEL" not in provision.build_env(None)


def test_intel_gets_the_vulkan_llama_even_beside_an_nvidia_card(monkeypatch):
    monkeypatch.delenv("TRUSTA_LLAMA_BACKEND", raising=False)
    assert provision.build_env("xpu")["TRUSTA_LLAMA_BACKEND"] == "vulkan"
    assert "TRUSTA_LLAMA_BACKEND" not in provision.build_env("cuda")


def test_an_explicit_llama_backend_still_wins(monkeypatch):
    monkeypatch.setenv("TRUSTA_LLAMA_BACKEND", "cpu")
    assert provision.build_env("xpu")["TRUSTA_LLAMA_BACKEND"] == "cpu"


# --------------------------------------------------------------------- preflight


def test_preflight_passes_a_two_card_machine_and_says_it_will_ask(store, monkeypatch):
    cards(monkeypatch, RTX, ARC)
    check = preflight.check_accelerator()
    assert check.ok and "asked" in check.detail


def test_preflight_names_the_card_it_found(store, monkeypatch):
    cards(monkeypatch, RTX)
    check = preflight.check_accelerator()
    assert check.ok and "RTX 5060 Ti" in check.detail


def test_preflight_refuses_an_amd_only_machine_and_says_why(store, monkeypatch):
    cards(monkeypatch, AMD)
    check = preflight.check_accelerator()
    assert not check.ok and "AMD" in check.detail


def test_preflight_refuses_a_machine_with_no_gpu(store, monkeypatch):
    cards(monkeypatch)
    check = preflight.check_accelerator()
    assert not check.ok and "no NVIDIA or Intel GPU" in check.detail


def test_preflight_honours_the_override_with_no_probe(store, monkeypatch):
    cards(monkeypatch)
    monkeypatch.setenv("TRUSTA_ACCEL", "cuda")
    check = preflight.check_accelerator()
    assert check.ok and "TRUSTA_ACCEL=cuda" in check.detail


# ----------------------------------------------- a choice that cannot work must not stick


def test_a_failed_first_install_forgets_the_choice_so_the_next_start_asks(store, monkeypatch):
    cards(monkeypatch, RTX, ARC)
    store["accel_choice"] = "xpu"          # nothing installed: "accelerator" was never set
    accel.forget_failed()
    assert store["accel_choice"] is None
    assert accel.current().source == "ask"


def test_a_failed_update_keeps_what_is_installed(store, monkeypatch):
    cards(monkeypatch, RTX, ARC)
    store.update(accelerator="cuda", accel_choice="cuda")
    accel.forget_failed()
    assert store["accel_choice"] == "cuda"


def test_a_dropped_connection_keeps_the_choice(store, monkeypatch):
    cards(monkeypatch, RTX, ARC)
    store["accel_choice"] = "xpu"
    accel.forget_failed(network=True)
    assert store["accel_choice"] == "xpu"


def test_a_single_card_machine_has_nothing_to_forget(store, monkeypatch):
    cards(monkeypatch, ARC)
    store["accel_choice"] = "xpu"
    accel.forget_failed()
    assert store["accel_choice"] == "xpu"


def test_a_forced_build_is_never_forgotten(store, monkeypatch):
    cards(monkeypatch, RTX, ARC)
    store["accel_choice"] = "xpu"
    monkeypatch.setenv("TRUSTA_ACCEL", "xpu")
    accel.forget_failed()
    assert store["accel_choice"] == "xpu"


@pytest.fixture
def run_stubbed(monkeypatch, tmp_path):
    """provision.run with everything but its failure handling stubbed out."""
    monkeypatch.setattr(provision, "disk_free_gb", lambda path: 100.0)
    monkeypatch.setattr(provision, "check_disk", lambda: None)
    monkeypatch.setattr(provision, "discard_broken_environment", lambda venv=None: False)
    monkeypatch.setattr(provision.env_file, "ensure", lambda port: [])
    monkeypatch.setattr(provision.state, "service_port", lambda: 8571)
    monkeypatch.setattr(provision.config, "log_dir", lambda: tmp_path)
    monkeypatch.setattr(provision.progress, "reset_plan", lambda: None)
    monkeypatch.setattr(provision.accel_mod, "settle", lambda choose=None: "xpu")
    monkeypatch.setattr(provision, "build_command", lambda accel=None: ["setup"])
    monkeypatch.setattr(provision, "build_env", lambda accel=None: {})
    forgotten = []
    monkeypatch.setattr(provision.accel_mod, "forget_failed",
                        lambda network=False: forgotten.append(network))

    def fail_with(exc):
        def boom(*args, **kwargs):
            raise exc
        monkeypatch.setattr(provision, "_run_setup", boom)
        return forgotten

    return fail_with


def test_a_failed_setup_tells_accel_so(run_stubbed):
    forgotten = run_stubbed(RuntimeError("the XPU check failed (exit 1)"))
    with pytest.raises(RuntimeError):
        provision.run()
    assert forgotten == [False]


def test_a_failed_download_is_reported_as_the_network(run_stubbed):
    forgotten = run_stubbed(RuntimeError("error sending request for url"))
    with pytest.raises(RuntimeError):
        provision.run()
    assert forgotten == [True]


def test_quitting_mid_setup_is_not_a_failure(run_stubbed):
    forgotten = run_stubbed(Cancelled("stopped"))
    with pytest.raises(Cancelled):
        provision.run()
    assert forgotten == []


# ------------------------------------------------------------------------- Linux
#
# There is nothing Linux-specific in choosing: an Intel card is a choice when its compute runtime
# is installed, which gpu.py decides and these tests set. The old rule kept the Intel build out
# beside an NVIDIA card because the runtime was not installed there; AppRun installs it now.


@pytest.fixture
def linux_machine(monkeypatch):
    """gpu.detect_devices on Linux with an NVIDIA card (from nvidia-smi) and an Intel one (lspci)."""
    monkeypatch.setattr(gpu.config, "IS_WINDOWS", False)
    monkeypatch.setattr(gpu, "_nvidia_devices", lambda: [RTX])
    monkeypatch.setattr(gpu, "_linux_adapters", lambda: [
        {"Name": "Intel Corporation Battlemage G21 [Intel Arc B580]", "PNPDeviceID": "VEN_8086",
         "DriverVersion": ""}])
    monkeypatch.setattr(gpu, "_linux_intel_signal", lambda: False)
    monkeypatch.setattr(gpu, "_drm_vendor_ids", lambda: set())
    return monkeypatch


def test_linux_offers_both_cards_when_the_intel_runtime_is_installed(linux_machine):
    linux_machine.setattr(gpu, "_level_zero_present", lambda: True)
    r = accel.resolve(gpu.detect_devices())
    assert (r.accel, r.source) == (None, "ask")
    assert [o.accel for o in r.options] == ["cuda", "xpu"]


def test_linux_does_not_offer_an_intel_card_whose_runtime_is_missing(linux_machine):
    linux_machine.setattr(gpu, "_level_zero_present", lambda: False)
    found = gpu.detect_devices()
    intel = next(d for d in found if d.vendor == "intel")
    assert not intel.usable and "apt install" in intel.note       # listed, and told how to fix it
    r = accel.resolve(found)
    assert (r.accel, r.source) == ("cuda", "only")


def test_linux_intel_found_only_by_the_kernel_needs_the_runtime_too(monkeypatch):
    monkeypatch.setattr(gpu.config, "IS_WINDOWS", False)
    monkeypatch.setattr(gpu, "_nvidia_devices", lambda: [])
    monkeypatch.setattr(gpu, "_linux_adapters", lambda: [])        # no lspci on this machine
    monkeypatch.setattr(gpu, "_linux_intel_signal", lambda: True)
    monkeypatch.setattr(gpu, "_drm_vendor_ids", lambda: set())
    monkeypatch.setattr(gpu, "_level_zero_present", lambda: False)
    assert not next(d for d in gpu.detect_devices() if d.vendor == "intel").usable
    monkeypatch.setattr(gpu, "_level_zero_present", lambda: True)
    assert next(d for d in gpu.detect_devices() if d.vendor == "intel").usable


def test_windows_never_asks_about_the_linux_runtime(monkeypatch):
    monkeypatch.setattr(gpu.config, "IS_WINDOWS", True)
    monkeypatch.setattr(gpu, "_nvidia_devices", lambda: [])
    monkeypatch.setattr(gpu, "_windows_adapters", lambda: [
        {"Name": "Intel(R) Arc(TM) B580 Graphics", "PNPDeviceID": "VEN_8086&DEV_E20B",
         "DriverVersion": "32.0.101.8974"}])
    monkeypatch.setattr(gpu, "_level_zero_present", lambda: pytest.fail("asked on Windows"))
    assert next(d for d in gpu.detect_devices() if d.vendor == "intel").usable


def test_the_switch_is_offered_on_linux_with_two_usable_cards(store, monkeypatch):
    cards(monkeypatch, RTX, ARC)
    assert accel.describe()["can_switch"]


# ----------------------------------------------------- what the backend is told


def test_the_backend_env_carries_the_chosen_build(store):
    store["accel_choice"] = "xpu"
    assert env_file.desired(8571)["TRUSTA_ACCEL"] == "xpu"


def test_the_backend_env_says_nothing_until_something_is_chosen(store):
    assert "TRUSTA_ACCEL" not in env_file.desired(8571)


def test_the_backend_env_is_updated_when_the_build_changes(run_stubbed, monkeypatch):
    written = []
    monkeypatch.setattr(provision.environments, "sync_backend_env", written.append)
    run_stubbed(RuntimeError("stop here"))
    with pytest.raises(RuntimeError):
        provision.run()
    assert written == ["xpu"]


def test_a_build_forced_by_the_environment_is_not_written_into_the_backend_env(
        run_stubbed, monkeypatch):
    written = []
    monkeypatch.setattr(provision.environments, "sync_backend_env", written.append)
    monkeypatch.setenv("TRUSTA_ACCEL", "xpu")
    run_stubbed(RuntimeError("stop here"))
    with pytest.raises(RuntimeError):
        provision.run()
    assert written == []


# ---------------------------------------- ComfyUI's compute check on a cold Intel compile


class _Out:
    def __init__(self):
        self.notes, self.lines = [], []

    def note(self, text):
        self.notes.append(text)

    def line(self, text):
        self.lines.append(text)


@pytest.fixture
def verify(monkeypatch, tmp_path):
    """comfyui._verify with the subprocess replaced, recording how long it was given."""
    from launcher import comfyui

    monkeypatch.setattr(comfyui, "env_dir", lambda backend: tmp_path / backend)
    (tmp_path / "xpu").mkdir()
    (tmp_path / "cuda").mkdir()
    seen = {}

    def run_with(outcome):
        def fake_run(command, **kwargs):
            seen["timeout"] = kwargs["timeout"]
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome
        monkeypatch.setattr(comfyui.subprocess, "run", fake_run)
        return seen

    return comfyui, run_with, tmp_path


def test_the_intel_check_is_given_long_enough_for_a_cold_compile(verify):
    import subprocess

    comfyui, run_with, _ = verify
    seen = run_with(subprocess.TimeoutExpired("check", 900))
    out = _Out()
    assert comfyui._verify("xpu", out) is False
    assert seen["timeout"] == 900          # 282 s measured; the 300 it was failed a working card
    text = " ".join(out.notes)
    assert "compiles its kernels" in text and "try again" in text
    assert "15 minutes" in text


def test_other_builds_are_not_made_to_wait_a_quarter_of_an_hour(verify):
    import subprocess

    comfyui, run_with, _ = verify
    seen = run_with(subprocess.TimeoutExpired("check", 300))
    out = _Out()
    assert comfyui._verify("cuda", out) is False
    assert seen["timeout"] == 300
    assert "compiles its kernels" not in " ".join(out.notes)
    assert "5 minutes" in " ".join(out.notes)


def test_a_timed_out_check_does_not_mark_the_environment_usable(verify):
    import subprocess

    comfyui, run_with, tmp_path = verify
    run_with(subprocess.TimeoutExpired("check", 900))
    comfyui._verify("xpu", _Out())
    assert not (tmp_path / "xpu" / ".trusta-ready.json").exists()


def test_a_check_that_passes_marks_the_environment_usable(verify):
    comfyui, run_with, tmp_path = verify

    class Done:
        returncode = 0
        stdout = b"ok"
        stderr = b""

    run_with(Done())
    assert comfyui._verify("xpu", _Out()) is True
    assert (tmp_path / "xpu" / ".trusta-ready.json").is_file()
