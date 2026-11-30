"""One Python environment per card: what is installed, switching between them, removing one.

The cuda and xpu builds of torch cannot live in one environment, so a machine that has used
both cards has two. Switching to one that is already built costs seconds; the alternative,
tearing the other down and building again, cost ten minutes each way and left the machine with
no working engine if the new build then failed.

An environment is only part of what belongs to a card. The llama runtime is another: the CUDA
build and the Vulkan build that the Intel card uses are different binaries, and setup_env
replaces the one directory it installs into. The runtime of the card that is not in use is
therefore kept beside it (llama-bin.cuda, llama-bin.vulkan) and swapped by rename. Unlike an
environment a llama runtime holds no absolute paths, so it can be moved, and the backend goes
on finding it where it always has: backend/service/utils/llama-bin.

Strata is not kept. It carries a virtual environment of its own, which cannot be moved, and its
package is chosen by the card; it is installed again from the payload the next time Strata is
loaded.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from . import applog, config, env_file, maintenance, state

log = applog.get("environments")

# The llama runtime that goes with each card's torch: the Intel card runs the Vulkan build.
LLAMA_FOR = {"cuda": "cuda", "xpu": "vulkan"}


class EnvironmentProblem(RuntimeError):
    """Base for what this module refuses or fails to do; the message is for the user."""


class SwitchError(EnvironmentProblem):
    pass


class InUse(EnvironmentProblem):
    pass


def _python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if config.IS_WINDOWS else "bin/python")


# ------------------------------------------------------------------------------- markers


def read_marker(venv: Path) -> dict:
    try:
        data = json.loads((venv / config.ENV_MARKER).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def write_marker(venv: Path, accelerator: str, lock: str, llama: str | None) -> None:
    """Record that setup finished for this environment, and what it was set up from."""
    (venv / config.ENV_MARKER).write_text(json.dumps({
        "accelerator": accelerator,
        "lock": lock,
        "llama": llama,
        "written": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }) + "\n", encoding="utf-8")


LLAMA_MARKER = ".trusta-llama"


def write_llama_marker(directory: Path, backend: str | None) -> None:
    """Say, inside a llama runtime, which build it is. Setup's output names its files by
    platform and by how it was built (ggml-cuda.dll, libggml-cuda.so, or neither when the
    backends are linked in), so a name is a guess where this is a fact."""
    if backend and directory.is_dir():
        (directory / LLAMA_MARKER).write_text(backend + "\n", encoding="utf-8")


def llama_backend_of(directory: Path) -> str | None:
    """Which llama build a runtime directory holds: "cuda", "vulkan", "cpu", or None.

    By its marker when it has one, else by the names of its files."""
    try:
        said = (directory / LLAMA_MARKER).read_text(encoding="utf-8").strip()
        if said in ("cuda", "vulkan", "cpu"):
            return said
    except OSError:
        pass
    try:
        names = [entry.name.lower() for entry in directory.iterdir()]
    except OSError:
        return None
    if any("ggml-cuda" in name for name in names):
        return "cuda"
    if any("ggml-vulkan" in name for name in names):
        return "vulkan"
    if any(name in ("llama-server", "llama-server.exe") for name in names):
        return "cpu"
    return None


# ---------------------------------------------------------------------------- what is there


def env_path(accel: str) -> Path | None:
    """The environment built for `accel` that has an interpreter, or None."""
    for candidate in config.venv_candidates():
        if candidate.is_dir() and config.venv_accelerator(candidate) == accel \
                and _python(candidate).is_file():
            return candidate
    return None


def adopt_existing() -> None:
    """Give the environment this machine was already running on a marker, in place.

    An install from before there were several environments has one, called .venv, and no
    marker. State says it finished setup and for which card, so that is taken at its word
    once and written down where the environment itself can say it.
    """
    if not state.get("provisioned"):
        return
    accel = config.active_accelerator()
    path = env_path(accel) if accel else None
    if accel is None:
        # State that never recorded which card it was set up for: if there is one environment
        # and its torch says, that is the one.
        built = [(c, a) for c in config.venv_candidates()
                 if c.is_dir() and _python(c).is_file() and (a := config.venv_accelerator(c))]
        if len(built) != 1:
            return
        path, accel = built[0]
        state.save({"accelerator": accel})
    if path is None or (path / config.ENV_MARKER).is_file():
        return
    llama = llama_backend_of(config.llama_dir())
    if llama_backend_of(config.llama_dir()) is not None:
        write_llama_marker(config.llama_dir(), llama)
    try:
        write_marker(path, accel, state.get("environment_lock") or "", llama)
        log.info("adopted %s as the %s environment", path, accel)
    except OSError:
        log.exception("could not record that %s is the %s environment", path, accel)


def installed_accels() -> list[str]:
    """The cards that have a finished environment, in the order they are offered."""
    adopt_existing()
    found = []
    for accel in config.ACCELERATORS:
        path = env_path(accel)
        if path is not None and (path / config.ENV_MARKER).is_file():
            found.append(accel)
    return found


def is_installed(accel: str) -> bool:
    return accel in installed_accels()


def size_bytes(path: Path) -> int:
    """Bytes under a directory, at most: see maintenance.size_bytes."""
    return maintenance.size_bytes(path)


def _stash(llama: str) -> Path:
    return config.llama_dir().with_name(f"{config.llama_dir().name}.{llama}")


def stashes() -> list[Path]:
    """The llama runtimes kept beside the one in use."""
    base = config.llama_dir()
    try:
        return sorted(p for p in base.parent.glob(f"{base.name}.*") if p.is_dir())
    except OSError:
        return []


# ------------------------------------------------------------------------------ switching


def _undo(moves: list[tuple[Path, Path]]) -> None:
    """Put back renames made, newest first. Each is (where it went, where it came from)."""
    for moved_to, moved_from in reversed(moves):
        try:
            moved_to.rename(moved_from)
        except OSError:
            log.exception("could not move %s back to %s", moved_to, moved_from)


def _swap_llama(want: str) -> list[tuple[Path, Path]]:
    """Make the llama runtime in place the `want` build, keeping the one it replaces."""
    current = config.llama_dir()
    have = llama_backend_of(current) if current.is_dir() else None
    if have == want:
        return []
    wanted = _stash(want)
    if not wanted.is_dir():
        raise SwitchError(f"The {want} llama runtime is not on this machine, so there is "
                          "nothing to switch to. Install that card again from Settings.")
    moves: list[tuple[Path, Path]] = []
    try:
        if have:
            kept = _stash(have)
            if kept.exists():
                maintenance.remove_tree(kept)
            current.rename(kept)
            moves.append((kept, current))
        elif current.exists():
            maintenance.remove_tree(current)
        wanted.rename(current)
        moves.append((current, wanted))
    except OSError as exc:
        _undo(moves)
        raise SwitchError(f"Could not switch the llama runtime ({exc}). Close anything using "
                          "it and try again.") from exc
    return moves


def drop_strata() -> None:
    """Remove Strata's install, which belongs to the card it was set up for. It comes back from
    the payload the next time Strata is loaded; what it derived from a model is kept elsewhere."""
    strata = config.strata_dir()
    if strata.exists():
        try:
            maintenance.remove_tree(strata)
        except OSError:
            log.exception("could not remove %s", strata)


def sync_backend_env(accel_name: str) -> None:
    """Tell the backend which card it is on: TRUSTA_ACCEL, and on Linux where vLLM's environment
    is (see env_file.vllm_project_dir). Replaced, not filled in: a switch leaves the old values
    in a .env that survives it."""
    env_file.set_key("TRUSTA_ACCEL", accel_name)
    if not config.IS_WINDOWS:
        env_file.set_key("VLLM_SERVER_PROJECT_DIR", str(env_file.vllm_project_dir(accel_name)))


def activate(target: str) -> None:
    """Make an environment that is already built the one the service runs on.

    The service must be stopped. Nothing is downloaded and nothing is removed: the llama
    runtimes change places, the choice is recorded, and the backend is told which card it is
    on. If any step fails the ones before it are undone.
    """
    if not is_installed(target):
        raise SwitchError(f"There is no {target} environment on this machine to switch to.")
    before = {key: state.get(key) for key in ("accelerator", "accel_choice", "environment_lock")}
    moves = _swap_llama(LLAMA_FOR[target])
    try:
        marker = read_marker(env_path(target))
        state.save({"accelerator": target, "accel_choice": target,
                    "environment_lock": marker.get("lock") or None})
        sync_backend_env(target)
    except Exception as exc:
        _undo(moves)
        state.save(before)
        raise SwitchError(f"Could not switch: {exc}") from exc
    drop_strata()
    log.info("switched to the %s environment", target)


@dataclass
class Build:
    """What to put back if building an environment for another card does not finish."""

    target: str
    previous: str | None
    stashed: Path | None


def begin_build(target: str) -> Build:
    """Get out of the way of a build for `target`: keep the llama runtime of the card in use.

    setup_env installs into the one directory, replacing what is in it, so the runtime that
    is there for another card has to be moved before it runs.
    """
    previous = config.active_accelerator()
    current = config.llama_dir()
    have = llama_backend_of(current) if current.is_dir() else None
    stashed = None
    if have and have != LLAMA_FOR[target]:
        stashed = _stash(have)
        if stashed.exists():
            maintenance.remove_tree(stashed)
        current.rename(stashed)
        log.info("kept the %s llama runtime at %s", have, stashed)
    return Build(target, previous, stashed)


def abort_build(build: Build) -> None:
    """A build for another card did not finish: take away what it left, put back what it moved."""
    partial = config.venv_dir(build.target)
    try:
        if partial.is_dir() and not (partial / config.ENV_MARKER).is_file() \
                and build.target != build.previous:
            maintenance.remove_tree(partial)
    except OSError:
        log.exception("could not remove the unfinished environment at %s", partial)
    if build.stashed is not None:
        current = config.llama_dir()
        try:
            if current.exists():
                maintenance.remove_tree(current)
            build.stashed.rename(current)
        except OSError:
            log.exception("could not put the llama runtime back from %s", build.stashed)
    state.save({"accel_choice": build.previous})
    if build.previous:
        try:
            sync_backend_env(build.previous)
        except OSError:
            log.exception("could not put the backend's card settings back")


# -------------------------------------------------------------------------------- removing


def remove(accel: str) -> int:
    """Remove the environment for a card that is not in use, and its llama runtime. Returns the
    most space that freed. Never the one the service runs on, and never what a person
    downloaded: models are not in here."""
    active = config.active_accelerator()
    if active is None:
        raise InUse("Cannot tell which card is in use, so nothing was removed.")
    if accel == active:
        raise InUse("That is the card in use. Switch to the other one first.")
    path = env_path(accel)
    if path is None:
        raise EnvironmentProblem("That environment is not installed.")
    kept = _stash(LLAMA_FOR[accel])
    freed = size_bytes(path) + (size_bytes(kept) if kept.is_dir() else 0)
    maintenance.remove_tree(path)
    if kept.is_dir():
        maintenance.remove_tree(kept)
    # On Linux, the directory that pointed the backend's vLLM lookup at this environment: a link
    # to something that is gone is worse than no link (see env_file.vllm_project_dir).
    project = path.parent / ("vllm-" + path.name.removeprefix(".venv-"))
    if path.name != ".venv" and project.is_dir():
        maintenance.remove_tree(project)
    log.info("removed the %s environment (%s) freeing up to %d bytes", accel, path, freed)
    return freed
