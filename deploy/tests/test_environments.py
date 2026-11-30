"""One environment per card: where they live, switching between them, removing one."""

import json
import os
import sys
from pathlib import Path

import pytest

from launcher import comfyui, config, environments, maintenance, state


@pytest.fixture
def machine(monkeypatch, tmp_path):
    """An install under tmp_path on the platform the tests run on, with state in memory and nothing
    installed yet. Not forced to Windows: maintenance.remove_tree and size_bytes go through
    Windows' long-path form on Windows and plain paths elsewhere, and forcing the one onto a
    host that is the other fails for a reason that has nothing to do with what is tested."""
    store: dict = {}
    monkeypatch.setattr(state, "get", lambda key: store.get(key))
    monkeypatch.setattr(state, "set", lambda key, value: store.__setitem__(key, value))
    monkeypatch.setattr(state, "save", lambda values: store.update(values))
    monkeypatch.setattr(config, "IS_WINDOWS", sys.platform == "win32")
    monkeypatch.setattr(config, "service_root", lambda: tmp_path / "service")
    llama = tmp_path / "backend" / "service" / "utils" / "llama-bin"
    monkeypatch.setattr(config, "llama_dir", lambda: llama)
    monkeypatch.setattr(config, "strata_dir", lambda: tmp_path / "strata")
    keys = []
    monkeypatch.setattr(environments.env_file, "set_key", lambda key, value: keys.append((key, value)))
    (tmp_path / "service").mkdir()
    machine = type("Machine", (), {})()
    machine.store, machine.root, machine.llama, machine.keys = store, tmp_path, llama, keys
    return machine


def make_env(path: Path, accel: str | None, *, marker: bool = True, lock: str = "abc") -> Path:
    """A directory that looks like an environment, in the layout of the platform being run.
    `accel` is what its torch is built for."""
    if config.IS_WINDOWS:
        return _build_env(path, accel, marker, lock, "Scripts/python.exe", "Lib/site-packages")
    return _build_env(path, accel, marker, lock, "bin/python", "lib/python3.12/site-packages")


def _build_env(path: Path, accel, marker, lock, python: str, site: str) -> Path:
    (path / python).parent.mkdir(parents=True)
    (path / python).write_bytes(b"")
    if accel:
        tag = {"cuda": "+cu130", "xpu": "+xpu"}[accel]
        (path / site / f"torch-2.13.0{tag}.dist-info").mkdir(parents=True)
    if marker and accel:
        environments.write_marker(path, accel, lock, environments.LLAMA_FOR[accel])
    return path


def make_llama(path: Path, backend: str) -> Path:
    path.mkdir(parents=True)
    (path / "llama-server.exe").write_bytes(b"")
    if backend != "cpu":
        (path / f"ggml-{backend}.dll").write_bytes(b"")
    return path


# ------------------------------------------------------------------------- where they live


def test_the_first_environment_built_is_called_venv(machine):
    assert config.venv_dir("cuda") == machine.root / "service" / ".venv"
    assert config.venv_dir("xpu") == machine.root / "service" / ".venv"


def test_an_existing_environment_is_kept_where_it_is_and_the_other_card_gets_its_own(machine):
    make_env(machine.root / "service" / ".venv", "cuda", marker=False)   # from before markers
    assert config.venv_dir("cuda") == machine.root / "service" / ".venv"
    assert config.venv_dir("xpu") == machine.root / "service" / ".venv-xpu"


def test_which_card_an_environment_is_for_is_read_from_it_not_from_its_name(machine):
    make_env(machine.root / "service" / ".venv", "xpu", marker=False)
    assert config.venv_dir("xpu") == machine.root / "service" / ".venv"
    assert config.venv_dir("cuda") == machine.root / "service" / ".venv-cuda"
    make_env(machine.root / "service" / ".venv-cuda", "cuda")
    assert config.venv_dir("cuda") == machine.root / "service" / ".venv-cuda"


def test_the_marker_outranks_what_torch_says(machine):
    env = make_env(machine.root / "service" / ".venv", "cuda")
    environments.write_marker(env, "xpu", "abc", "vulkan")
    assert config.venv_accelerator(env) == "xpu"


def test_a_setup_that_stopped_before_torch_is_carried_on_from(machine):
    (machine.root / "service" / ".venv").mkdir()          # no torch, no marker: unfinished
    assert config.venv_dir("xpu") == machine.root / "service" / ".venv"
    assert config.venv_dir("cuda") == machine.root / "service" / ".venv"


def test_the_environment_in_use_is_the_one_state_says(machine):
    make_env(machine.root / "service" / ".venv", "cuda")
    make_env(machine.root / "service" / ".venv-xpu", "xpu")
    machine.store["accelerator"] = "xpu"
    assert config.venv_dir() == machine.root / "service" / ".venv-xpu"
    machine.store["accelerator"] = "cuda"
    assert config.venv_dir() == machine.root / "service" / ".venv"


# ------------------------------------------------------------------- what is installed


def test_an_environment_from_before_markers_is_adopted_in_place(machine):
    env = make_env(machine.root / "service" / ".venv", "cuda", marker=False)
    make_llama(machine.llama, "cuda")
    machine.store.update(provisioned=True, accelerator="cuda", environment_lock="deadbeef")
    assert environments.installed_accels() == ["cuda"]
    marker = environments.read_marker(env)
    assert marker["accelerator"] == "cuda" and marker["lock"] == "deadbeef"
    assert marker["llama"] == "cuda"


def test_nothing_is_adopted_that_setup_did_not_vouch_for(machine):
    make_env(machine.root / "service" / ".venv", "cuda", marker=False)
    machine.store.update(provisioned=False, accelerator="cuda")
    assert environments.installed_accels() == []


def test_only_the_one_in_use_is_adopted(machine):
    make_env(machine.root / "service" / ".venv", "cuda", marker=False)
    make_env(machine.root / "service" / ".venv-xpu", "xpu", marker=False)
    machine.store.update(provisioned=True, accelerator="cuda")
    assert environments.installed_accels() == ["cuda"]


def test_a_finished_environment_is_one_with_a_marker(machine):
    make_env(machine.root / "service" / ".venv", "cuda")
    make_env(machine.root / "service" / ".venv-xpu", "xpu")
    assert environments.installed_accels() == ["cuda", "xpu"]
    assert environments.is_installed("xpu")


def test_which_llama_build_a_directory_holds(machine):
    assert environments.llama_backend_of(make_llama(machine.root / "a", "cuda")) == "cuda"
    assert environments.llama_backend_of(make_llama(machine.root / "b", "vulkan")) == "vulkan"
    assert environments.llama_backend_of(make_llama(machine.root / "c", "cpu")) == "cpu"
    assert environments.llama_backend_of(machine.root / "missing") is None


# --------------------------------------------------------------------------- switching


def both_installed(machine, *, active="cuda"):
    make_env(machine.root / "service" / ".venv", "cuda", lock="cudalock")
    make_env(machine.root / "service" / ".venv-xpu", "xpu", lock="xpulock")
    make_llama(machine.llama, "cuda" if active == "cuda" else "vulkan")
    other = "vulkan" if active == "cuda" else "cuda"
    make_llama(machine.llama.with_name(f"llama-bin.{other}"), other)
    machine.store.update(provisioned=True, accelerator=active, accel_choice=active)


def test_switching_to_a_built_card_swaps_the_llama_runtimes_and_records_the_choice(machine):
    both_installed(machine)
    (machine.root / "strata").mkdir()
    environments.activate("xpu")
    assert environments.llama_backend_of(machine.llama) == "vulkan"
    assert environments.llama_backend_of(machine.llama.with_name("llama-bin.cuda")) == "cuda"
    assert machine.store["accelerator"] == "xpu" and machine.store["accel_choice"] == "xpu"
    assert machine.store["environment_lock"] == "xpulock"
    assert ("TRUSTA_ACCEL", "xpu") in machine.keys
    assert not (machine.root / "strata").exists()        # belongs to the card it was set up for
    # nothing was removed: both environments are still there
    assert environments.installed_accels() == ["cuda", "xpu"]
    assert config.venv_dir() == machine.root / "service" / ".venv-xpu"


def test_switching_there_and_back_ends_where_it_started(machine):
    both_installed(machine)
    environments.activate("xpu")
    environments.activate("cuda")
    assert environments.llama_backend_of(machine.llama) == "cuda"
    assert environments.llama_backend_of(machine.llama.with_name("llama-bin.vulkan")) == "vulkan"
    assert machine.store["accelerator"] == "cuda"
    assert machine.store["environment_lock"] == "cudalock"


def test_a_missing_runtime_stops_the_switch_before_anything_moves(machine):
    both_installed(machine)
    maintenance.remove_tree(machine.llama.with_name("llama-bin.vulkan"))
    with pytest.raises(environments.SwitchError):
        environments.activate("xpu")
    assert environments.llama_backend_of(machine.llama) == "cuda"
    assert machine.store["accelerator"] == "cuda"


def test_a_failure_after_the_runtimes_moved_puts_them_back(machine, monkeypatch):
    both_installed(machine)

    def refuse(key, value):
        raise OSError("disk full")

    monkeypatch.setattr(environments.env_file, "set_key", refuse)
    with pytest.raises(environments.SwitchError):
        environments.activate("xpu")
    assert environments.llama_backend_of(machine.llama) == "cuda"
    assert environments.llama_backend_of(machine.llama.with_name("llama-bin.vulkan")) == "vulkan"
    assert machine.store["accelerator"] == "cuda" and machine.store["accel_choice"] == "cuda"


def test_there_is_nothing_to_switch_to_that_is_not_built(machine):
    make_env(machine.root / "service" / ".venv", "cuda")
    make_llama(machine.llama, "cuda")
    machine.store.update(provisioned=True, accelerator="cuda")
    with pytest.raises(environments.SwitchError):
        environments.activate("xpu")


# ---------------------------------------------------------------- building a second one


def test_building_the_other_card_keeps_the_runtime_of_the_one_in_use(machine):
    make_env(machine.root / "service" / ".venv", "cuda")
    make_llama(machine.llama, "cuda")
    machine.store.update(provisioned=True, accelerator="cuda", accel_choice="cuda")
    build = environments.begin_build("xpu")
    assert not machine.llama.exists()                       # setup_env installs into a clear place
    assert environments.llama_backend_of(machine.llama.with_name("llama-bin.cuda")) == "cuda"
    assert build.previous == "cuda" and build.stashed is not None


def test_a_build_that_does_not_finish_leaves_the_card_in_use_exactly_as_it_was(machine):
    make_env(machine.root / "service" / ".venv", "cuda")
    make_llama(machine.llama, "cuda")
    machine.store.update(provisioned=True, accelerator="cuda", accel_choice="cuda")
    build = environments.begin_build("xpu")
    # what a setup that failed part-way leaves behind
    make_llama(machine.llama, "vulkan")
    partial = make_env(machine.root / "service" / ".venv-xpu", "xpu", marker=False)
    machine.store["accel_choice"] = "xpu"

    environments.abort_build(build)

    assert environments.llama_backend_of(machine.llama) == "cuda"
    assert not partial.exists()
    assert machine.store["accel_choice"] == "cuda" and machine.store["accelerator"] == "cuda"
    assert ("TRUSTA_ACCEL", "cuda") in machine.keys
    assert environments.installed_accels() == ["cuda"]


def test_aborting_never_removes_a_finished_environment(machine):
    make_env(machine.root / "service" / ".venv", "cuda")
    done = make_env(machine.root / "service" / ".venv-xpu", "xpu")        # has its marker
    make_llama(machine.llama, "cuda")
    machine.store.update(provisioned=True, accelerator="cuda")
    build = environments.Build(target="xpu", previous="cuda", stashed=None)
    environments.abort_build(build)
    assert done.exists()


def test_a_build_with_the_right_runtime_already_in_place_moves_nothing(machine):
    make_env(machine.root / "service" / ".venv", "cuda")
    make_llama(machine.llama, "cuda")
    machine.store.update(provisioned=True, accelerator="cuda")
    assert environments.begin_build("cuda").stashed is None
    assert environments.llama_backend_of(machine.llama) == "cuda"


# ------------------------------------------------------------------------------ removing


def test_removing_the_card_not_in_use_frees_its_environment_and_its_runtime(machine):
    both_installed(machine)
    (machine.root / "service" / ".venv-xpu" / "big.bin").write_bytes(b"x" * 5000)
    freed = environments.remove("xpu")
    assert freed >= 5000
    assert not (machine.root / "service" / ".venv-xpu").exists()
    assert not machine.llama.with_name("llama-bin.vulkan").exists()
    # the card in use is untouched
    assert environments.installed_accels() == ["cuda"]
    assert environments.llama_backend_of(machine.llama) == "cuda"


def test_the_card_in_use_cannot_be_removed(machine):
    both_installed(machine)
    with pytest.raises(environments.InUse):
        environments.remove("cuda")
    assert (machine.root / "service" / ".venv").exists()


def test_nothing_is_removed_when_it_cannot_be_told_which_is_in_use(machine):
    make_env(machine.root / "service" / ".venv-xpu", "xpu")
    with pytest.raises(environments.InUse):
        environments.remove("xpu")


def test_removing_what_is_not_installed_says_so(machine):
    make_env(machine.root / "service" / ".venv", "cuda")
    machine.store.update(provisioned=True, accelerator="cuda")
    with pytest.raises(environments.EnvironmentProblem):
        environments.remove("xpu")


def test_the_size_counts_what_is_under_a_directory(machine):
    root = machine.root / "sized"
    (root / "a" / "b").mkdir(parents=True)
    (root / "a" / "one").write_bytes(b"1" * 100)
    (root / "a" / "b" / "two").write_bytes(b"2" * 250)
    assert maintenance.size_bytes(root) == 350
    assert maintenance.size_bytes(machine.root / "missing") == 0


# ------------------------------------------------------------- a repair, and a reset


@pytest.fixture
def wipeable(machine, monkeypatch):
    """The other places a repair and a reset remove, pointed at nothing in particular."""
    for name in ("llama_build_dir", "legacy_llama_binary", "gguf_tools_dir", "llama_staging_dir",
                 "state_file"):
        monkeypatch.setattr(config, name, lambda name=name: machine.root / f"none-{name}")
    monkeypatch.setattr(config, "backend_dir", lambda: machine.root / "backend")
    both_installed(machine)
    return machine


def test_a_repair_removes_the_environment_in_use_and_leaves_the_other_card_alone(wipeable):
    result = maintenance.provisioning_output(dry_run=True)
    removed = " ".join(result.removed)
    assert "virtual environment" in removed
    assert "kept for the other card" not in removed


def test_a_reset_removes_every_environment_and_every_kept_runtime(wipeable):
    result = maintenance.provisioning_output(dry_run=True, everything=True)
    assert sum("virtual environment" in label for label in result.removed) == 2
    assert any("kept for the other card" in label for label in result.removed)


def test_the_marker_is_plain_json_a_person_can_read(machine):
    env = make_env(machine.root / "service" / ".venv", "cuda", lock="abc123")
    data = json.loads((env / config.ENV_MARKER).read_text(encoding="utf-8"))
    assert data["accelerator"] == "cuda" and data["lock"] == "abc123" and data["llama"] == "cuda"


# ----------------------------------------------------------------------- ComfyUI builds


@pytest.fixture
def comfy(monkeypatch, tmp_path):
    envs = tmp_path / "envs"
    for name in ("cuda", "xpu", "cpu"):
        (envs / name).mkdir(parents=True)
        (envs / name / "payload").write_bytes(b"x" * 1000)
    monkeypatch.setattr(comfyui, "env_dir", lambda backend: envs / backend)
    monkeypatch.setattr(comfyui, "selected_device_id", lambda: "cuda:0")
    monkeypatch.setattr(comfyui, "status", lambda: {"phase": "stopped", "device_id": ""})
    return envs


def test_a_comfyui_build_not_in_use_can_be_removed_and_its_models_are_not_in_it(comfy):
    freed = comfyui.remove_env("xpu")
    assert freed >= 1000
    assert not (comfy / "xpu").exists()
    assert (comfy / "cuda").exists() and (comfy / "cpu").exists()


def test_the_build_comfyui_is_set_to_use_cannot_be_removed(comfy):
    with pytest.raises(comfyui.Refused, match="set to use"):
        comfyui.remove_env("cuda")
    assert (comfy / "cuda").exists()


def test_a_build_comfyui_is_running_on_cannot_be_removed(comfy, monkeypatch):
    monkeypatch.setattr(comfyui, "status", lambda: {"phase": "running", "device_id": "xpu:0"})
    with pytest.raises(comfyui.Refused, match="running"):
        comfyui.remove_env("xpu")
    assert (comfy / "xpu").exists()


def test_a_running_comfyui_does_not_stop_another_build_being_removed(comfy, monkeypatch):
    monkeypatch.setattr(comfyui, "status", lambda: {"phase": "running", "device_id": "cuda:0"})
    comfyui.remove_env("cpu")
    assert not (comfy / "cpu").exists()


def test_removing_something_that_is_not_there_or_not_a_build_says_so(comfy):
    with pytest.raises(comfyui.Refused):
        comfyui.remove_env("rocm")
    maintenance.remove_tree(comfy / "xpu")
    with pytest.raises(comfyui.Refused, match="not installed"):
        comfyui.remove_env("xpu")


def test_the_only_environment_is_adopted_even_if_state_never_said_which_card(machine):
    make_env(machine.root / "service" / ".venv", "xpu", marker=False)
    machine.store.update(provisioned=True)              # no "accelerator", no choice
    assert environments.installed_accels() == ["xpu"]
    assert machine.store["accelerator"] == "xpu"


def test_two_unmarked_environments_and_no_word_from_state_are_left_alone(machine):
    make_env(machine.root / "service" / ".venv", "cuda", marker=False)
    make_env(machine.root / "service" / ".venv-xpu", "xpu", marker=False)
    machine.store.update(provisioned=True)
    assert environments.installed_accels() == []


# --------------------------------------------------------------- Linux has them too


@pytest.fixture
def linux(machine, monkeypatch):
    """The same machine, as Linux: bin/python, lib/pythonX/site-packages."""
    monkeypatch.setattr(config, "IS_WINDOWS", False)
    return machine


def make_linux_env(path: Path, accel: str | None, *, marker: bool = True, lock: str = "abc") -> Path:
    return _build_env(path, accel, marker, lock, "bin/python", "lib/python3.12/site-packages")


def test_on_linux_a_second_card_gets_its_own_environment_too(linux):
    make_linux_env(linux.root / "service" / ".venv", "cuda")
    assert config.venv_dir("cuda") == linux.root / "service" / ".venv"
    assert config.venv_dir("xpu") == linux.root / "service" / ".venv-xpu"
    make_linux_env(linux.root / "service" / ".venv-xpu", "xpu")
    assert environments.installed_accels() == ["cuda", "xpu"]


def test_on_linux_an_environment_from_before_markers_is_read_from_its_torch(linux):
    make_linux_env(linux.root / "service" / ".venv", "xpu", marker=False)
    assert config.venv_accelerator(linux.root / "service" / ".venv") == "xpu"
    assert config.venv_dir("cuda") == linux.root / "service" / ".venv-cuda"


def test_a_llama_runtime_says_what_it_is_by_its_marker_not_by_its_file_names(machine):
    # A Linux build links its backends in or names them differently from a Windows release; the
    # marker is a fact where the names are a guess.
    bare = make_llama(machine.root / "bare", "cpu")                  # just llama-server
    environments.write_llama_marker(bare, "vulkan")
    assert environments.llama_backend_of(bare) == "vulkan"
    contradicted = make_llama(machine.root / "named", "cuda")
    environments.write_llama_marker(contradicted, "vulkan")
    assert environments.llama_backend_of(contradicted) == "vulkan"
    assert environments.llama_backend_of(make_llama(machine.root / "unmarked", "cuda")) == "cuda"


def test_a_marker_that_says_nonsense_is_ignored(machine):
    odd = make_llama(machine.root / "odd", "cuda")
    (odd / environments.LLAMA_MARKER).write_text("rocm\n", encoding="utf-8")
    assert environments.llama_backend_of(odd) == "cuda"


def test_adopting_an_install_also_marks_its_llama_runtime(machine):
    make_env(machine.root / "service" / ".venv", "cuda", marker=False)
    make_llama(machine.llama, "cuda")
    machine.store.update(provisioned=True, accelerator="cuda")
    environments.installed_accels()
    assert (machine.llama / environments.LLAMA_MARKER).read_text(encoding="utf-8").strip() == "cuda"


def test_switching_tells_the_backend_the_card_and_only_on_linux_where_vllm_is(machine, monkeypatch):
    # vLLM is Linux's: a Windows backend has no use for where its environment is, and must not be
    # handed a directory to look in.
    both_installed(machine)
    environments.activate("xpu")
    assert ("TRUSTA_ACCEL", "xpu") in machine.keys
    assert any(key == "VLLM_SERVER_PROJECT_DIR" for key, _ in machine.keys) is (
        not config.IS_WINDOWS)


@pytest.mark.skipif(sys.platform == "win32", reason="needs symlinks, which Windows keeps for admins")
def test_on_linux_switching_also_points_vllm_at_the_environment_now_in_use(linux):
    make_linux_env(linux.root / "service" / ".venv", "cuda", lock="cudalock")
    make_linux_env(linux.root / "service" / ".venv-xpu", "xpu", lock="xpulock")
    make_llama(linux.llama, "cuda")
    make_llama(linux.llama.with_name("llama-bin.vulkan"), "vulkan")
    linux.store.update(provisioned=True, accelerator="cuda", accel_choice="cuda")

    environments.activate("xpu")
    project = linux.root / "service" / "vllm-xpu"
    assert ("VLLM_SERVER_PROJECT_DIR", str(project)) in linux.keys
    # what the backend does with it: <dir>/.venv/bin/python
    assert (project / ".venv").is_symlink()
    assert (project / ".venv" / "bin" / "python").is_file()
    assert Path(os.readlink(project / ".venv")) == linux.root / "service" / ".venv-xpu"

    linux.keys.clear()
    environments.activate("cuda")
    assert ("VLLM_SERVER_PROJECT_DIR", str(linux.root / "service")) in linux.keys
    assert (linux.root / "service" / ".venv" / "bin" / "python").is_file()


@pytest.mark.skipif(sys.platform == "win32", reason="needs symlinks, which Windows keeps for admins")
def test_the_vllm_directory_is_made_once_and_repaired_if_it_points_elsewhere(linux):
    from launcher import env_file

    make_linux_env(linux.root / "service" / ".venv", "cuda")
    make_linux_env(linux.root / "service" / ".venv-xpu", "xpu")
    first = env_file.vllm_project_dir("xpu")
    assert env_file.vllm_project_dir("xpu") == first
    link = first / ".venv"
    link.unlink()
    os.symlink(linux.root / "service" / ".venv", link, target_is_directory=True)   # pointing at the wrong one
    assert env_file.vllm_project_dir("xpu") == first
    assert Path(os.readlink(link)) == linux.root / "service" / ".venv-xpu"


def test_the_first_environment_needs_no_vllm_directory_of_its_own(linux):
    from launcher import env_file

    make_linux_env(linux.root / "service" / ".venv", "cuda")
    assert env_file.vllm_project_dir("cuda") == linux.root / "service"


@pytest.mark.skipif(sys.platform == "win32", reason="needs symlinks, which Windows keeps for admins")
def test_removing_a_card_on_linux_takes_its_vllm_directory_with_it(linux):
    from launcher import env_file

    make_linux_env(linux.root / "service" / ".venv", "cuda")
    make_linux_env(linux.root / "service" / ".venv-xpu", "xpu")
    make_llama(linux.llama, "cuda")
    linux.store.update(provisioned=True, accelerator="cuda", accel_choice="cuda")
    project = env_file.vllm_project_dir("xpu")
    assert (project / ".venv").is_symlink()
    environments.remove("xpu")
    assert not project.exists()                       # not left linking to something that is gone
    assert not (linux.root / "service" / ".venv-xpu").exists()
    assert (linux.root / "service" / ".venv" / "bin" / "python").is_file()


def test_a_reset_also_takes_the_vllm_directories(wipeable):
    (wipeable.root / "service" / "vllm-xpu").mkdir()
    result = maintenance.provisioning_output(dry_run=True, everything=True)
    assert any("vLLM directory" in label for label in result.removed)
    # a repair leaves them: they belong to an environment it does not touch
    assert not any("vLLM directory" in label
                   for label in maintenance.provisioning_output(dry_run=True).removed)
