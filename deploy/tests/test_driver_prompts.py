"""A graphics driver that is too old is said in words, at install and before an update.

Before this, a card with an old driver was left out of the list and the install answered "no
NVIDIA or Intel GPU was found on this machine": the card was fine, and updating its driver was
the fix. These tests pin what is said and where, without a real driver to downgrade: nvidia-smi
and the adapter list are replaced with text.
"""

import pytest

from launcher import __main__ as app
from launcher import accel, config, gpu, preflight, updater


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
    """No real state file, no environment override, no cached card list."""
    values: dict = {}
    monkeypatch.setattr(accel.state, "get", lambda key: values.get(key))
    monkeypatch.setattr(accel.state, "set", lambda key, value: values.__setitem__(key, value))
    monkeypatch.setattr(updater.state, "get", lambda key: values.get(key))
    monkeypatch.delenv("TRUSTA_ACCEL", raising=False)
    return values


def smi(monkeypatch, driver, name="NVIDIA GeForce RTX 5060 Ti", windows=True):
    monkeypatch.setattr(gpu.shutil, "which", lambda cmd: "nvidia-smi")
    monkeypatch.setattr(gpu, "_run", lambda command, timeout=15: f"0, {name}, 16311, {driver}\n")
    monkeypatch.setattr(config, "IS_WINDOWS", windows)
    return gpu._nvidia_devices()


def card(backend, name, usable=True, vendor=None, driver="", note="", too_old=False):
    vendor = vendor or {"cuda": "nvidia", "xpu": "intel"}.get(backend, backend)
    return gpu.Device(id=f"{backend}:0", backend=backend, vendor=vendor, name=name, index=0,
                      memory_mb=None, driver=driver, usable=usable, note=note,
                      driver_too_old=too_old)


CPU = card("cpu", "CPU")
OLD_RTX = card("cuda", "NVIDIA GeForce RTX 3060", usable=False, driver="552.22",
               note="Driver 552.22 is too old; this needs 580 or newer.", too_old=True)
ARC = card("xpu", "Intel(R) Arc(TM) B580 Graphics", driver="32.0.101.8900")


def cards(monkeypatch, *found):
    monkeypatch.setattr(gpu, "devices", lambda refresh=False: list(found) + [CPU])


# ---------------------------------------------------------------- reading the driver


def test_an_nvidia_driver_below_580_is_flagged_not_just_unusable(monkeypatch):
    (device,) = smi(monkeypatch, "552.22")
    assert not device.usable and device.driver_too_old


def test_580_is_enough(monkeypatch):
    (device,) = smi(monkeypatch, "580.12")
    assert device.usable and not device.driver_too_old and device.note == ""


def test_an_unreadable_driver_is_not_called_old(monkeypatch):
    (device,) = smi(monkeypatch, "N/A")
    assert not device.driver_too_old


def test_on_linux_580_to_594_installs_but_warns_about_vllm(monkeypatch):
    (device,) = smi(monkeypatch, "585.10", windows=False)
    assert device.usable and not device.driver_too_old
    assert "vLLM" in device.note and "595" in device.note


def test_on_linux_595_has_nothing_to_warn_about(monkeypatch):
    (device,) = smi(monkeypatch, "595.20", windows=False)
    assert device.usable and device.note == ""


def test_on_windows_the_vllm_warning_never_shows_because_vllm_is_not_there(monkeypatch):
    (device,) = smi(monkeypatch, "585.10", windows=True)
    assert device.usable and device.note == ""


def test_an_old_intel_driver_on_windows_is_flagged(monkeypatch):
    monkeypatch.setattr(config, "IS_WINDOWS", True)
    monkeypatch.setattr(gpu, "_nvidia_devices", lambda: [])
    monkeypatch.setattr(gpu, "_windows_adapters", lambda: [
        {"Name": "Intel(R) Arc(TM) A770", "PNPDeviceID": "PCI\\VEN_8086&DEV_56A0",
         "DriverVersion": "31.0.101.4502"}])
    intel = next(d for d in gpu.detect_devices() if d.vendor == "intel")
    assert not intel.usable and intel.driver_too_old


def test_a_missing_level_zero_is_not_an_old_driver(monkeypatch):
    monkeypatch.setattr(config, "IS_WINDOWS", False)
    monkeypatch.setattr(gpu, "_nvidia_devices", lambda: [])
    monkeypatch.setattr(gpu, "_linux_adapters", lambda: [
        {"Name": "Intel Corporation Arc", "PNPDeviceID": "VEN_8086", "DriverVersion": ""}])
    monkeypatch.setattr(gpu, "_level_zero_present", lambda: False)
    intel = next(d for d in gpu.detect_devices() if d.vendor == "intel")
    assert not intel.usable and not intel.driver_too_old


def test_a_missing_level_zero_names_the_package_source_a_recent_intel_gpu_needs(monkeypatch):
    monkeypatch.setattr(config, "IS_WINDOWS", False)
    monkeypatch.setattr(gpu, "_nvidia_devices", lambda: [])
    monkeypatch.setattr(gpu, "_linux_adapters", lambda: [
        {"Name": "Intel Corporation Panther Lake", "PNPDeviceID": "VEN_8086", "DriverVersion": ""}])
    monkeypatch.setattr(gpu, "_level_zero_present", lambda: False)
    intel = next(d for d in gpu.detect_devices() if d.vendor == "intel")
    assert "ppa:kobuk-team/intel-graphics" in intel.note and "libze1" in intel.note


# ------------------------------------------------------------------- the words


def test_the_message_names_the_card_both_versions_and_where_to_get_one():
    text = gpu.driver_message(OLD_RTX)
    assert "RTX 3060" in text and "552.22" in text and "580" in text
    assert "nvidia.com/drivers" in text and "restart" in text


def test_the_intel_message_gives_the_intel_floor():
    old = card("xpu", "Intel(R) Arc(TM) A770", usable=False, driver="31.0.101.4502", too_old=True)
    text = gpu.driver_message(old)
    assert "32.0.101.8801" in text and "Intel Driver & Support Assistant" in text


def test_only_cards_that_are_too_old_are_listed():
    found = [OLD_RTX, ARC, CPU]
    assert gpu.driver_too_old_devices(found) == [OLD_RTX]
    assert gpu.driver_too_old_devices(found, backend="xpu") == []
    assert gpu.driver_too_old_devices(found, backend="cuda") == [OLD_RTX]


# ---------------------------------------------------------------------- install


def test_install_says_the_driver_is_old_instead_of_no_gpu_found(monkeypatch):
    cards(monkeypatch, OLD_RTX)
    check = preflight.check_accelerator()
    assert not check.ok and check.required
    assert "552.22" in check.detail and "580" in check.detail
    assert "no NVIDIA or Intel GPU" not in check.detail


def test_install_explains_a_card_that_is_there_but_cannot_be_used_for_another_reason(monkeypatch):
    broken = card("", "NVIDIA GeForce RTX 3060", usable=False, vendor="nvidia",
                  note="nvidia-smi was not found, so the NVIDIA driver is missing or broken.")
    cards(monkeypatch, broken)
    check = preflight.check_accelerator()
    assert not check.ok and "RTX 3060" in check.detail and "nvidia-smi" in check.detail


def test_install_still_goes_ahead_on_the_other_card_and_names_the_one_it_skipped(monkeypatch):
    cards(monkeypatch, OLD_RTX, ARC)
    check = preflight.check_accelerator()
    assert check.ok
    assert "Arc" in check.detail and "RTX 3060 is not used" in check.detail


def test_install_carries_the_vllm_note_for_a_usable_card(monkeypatch):
    note = "Driver 585.10 runs everything except vLLM, which needs 595 or newer."
    cards(monkeypatch, card("cuda", "NVIDIA GeForce RTX 5060 Ti", driver="585.10", note=note))
    check = preflight.check_accelerator()
    assert check.ok and "vLLM" in check.detail


def test_an_amd_only_machine_still_says_amd(monkeypatch):
    cards(monkeypatch, card("", "AMD Radeon RX 7800", usable=False, vendor="amd"))
    check = preflight.check_accelerator()
    assert not check.ok and "AMD" in check.detail


# ----------------------------------------------------------------------- update


def test_update_warns_about_the_installed_builds_card(monkeypatch, quiet):
    quiet["accelerator"] = "cuda"
    cards(monkeypatch, OLD_RTX)
    text = updater.driver_warning()
    assert text and "552.22" in text and "does not change this" in text


def test_update_ignores_a_card_for_the_build_that_is_not_installed(monkeypatch, quiet):
    quiet["accelerator"] = "xpu"
    cards(monkeypatch, OLD_RTX, ARC)
    assert updater.driver_warning() is None


def test_update_is_quiet_when_every_driver_is_new_enough(monkeypatch, quiet):
    quiet["accelerator"] = "cuda"
    cards(monkeypatch, card("cuda", "NVIDIA GeForce RTX 5060 Ti", driver="595.20"))
    assert updater.driver_warning() is None


class FakeLauncher:
    pass


def settings_api(monkeypatch, warning):
    api = app.SettingsApi(FakeLauncher())
    api._update = updater.UpdateStatus(current="0.4.0", latest="0.4.1", available=True)
    monkeypatch.setattr(updater, "driver_warning", lambda: warning)
    started = []
    monkeypatch.setattr(app.threading, "Thread",
                        lambda *a, **k: type("T", (), {"start": lambda self: started.append(1)})())
    return api, started


def test_the_update_stops_first_with_the_driver_message_and_downloads_nothing(monkeypatch):
    api, started = settings_api(monkeypatch, "Your driver is old.")
    result = api.install_update()
    assert result == {"ok": False, "driver": True, "error": "Your driver is old."}
    assert started == []
    assert api._install == {}


def test_update_anyway_goes_ahead(monkeypatch):
    api, started = settings_api(monkeypatch, "Your driver is old.")
    assert api.install_update(ignore_driver=True) == {"ok": True}
    assert started == [1]


def test_a_machine_with_a_good_driver_updates_with_no_extra_step(monkeypatch):
    api, started = settings_api(monkeypatch, None)
    assert api.install_update() == {"ok": True}
    assert started == [1]
