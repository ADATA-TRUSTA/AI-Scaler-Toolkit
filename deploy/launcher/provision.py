"""First-run provisioning: call the backend's setup_env and show what it is doing.

This module deliberately does very little. setup_env already detects the accelerator,
runs uv sync with the right extras, verifies an XPU install by actually computing on
it, installs the pinned llama binaries, fetches the GGUF conversion tooling and records
LLAMA_SERVER_BINARY. Reimplementing any of that here would mean maintaining a second
copy that drifts from the backend's within a release or two.

So the job is: write the .env keys the launcher owns, run the script, stream its output
to the progress window, and translate its `[setup_env]` lines into something coarse
enough for a person to read.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import accel as accel_mod
from . import applog, config, env_file, environments, maintenance, progress, state

log = applog.get("provision")

# The setup_env process while one is running, so quitting can stop it.
#
# Without this it outlived the window: closing the application ended the window loop
# and left provisioning running to completion in a process with no interface, which
# then started a service -- while a second launch, seeing the guard released, started
# its own. Two copies provisioning and two services on one port, from one click.
#
# Stopping it is safe because setup is resumable: state records that setup began, and
# setup_env installs only what is missing, so the next run carries on rather than
# starting over.
_running: subprocess.Popen | None = None
_cancelled = False


class Cancelled(RuntimeError):
    """Setup was stopped on purpose. Not a failure, and not worth reporting as one."""


def cancel() -> bool:
    """Stop a setup that is in progress. True if there was one."""
    global _cancelled
    process = _running
    if process is None or process.poll() is not None:
        return False
    _cancelled = True
    log.info("cancelling setup_env (pid %s)", process.pid)

    # The tree, not the process. setup_env is a shell script whose actual work happens
    # in children -- uv resolving and downloading, curl fetching a runtime, git doing a
    # sparse checkout. Killing only the shell leaves those writing into a virtual
    # environment nobody is watching any more, which is how a half-written environment
    # that reports itself as installed gets made.
    if config.IS_WINDOWS:
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                           capture_output=True, timeout=20,
                           creationflags=config.subprocess_flags())
    with contextlib.suppress(OSError):
        process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        log.warning("setup_env did not stop within 10s; killing it")
        with contextlib.suppress(OSError):
            process.kill()
    return True

MARKER = re.compile(r"^\[setup_env\]\s*(?P<message>.*)$")
ACCEL_SUMMARY = re.compile(r"^\s*Accelerator\s*:\s*(?P<accel>\S+)")
SUCCESS = "Environment setup complete"


@dataclass(frozen=True)
class Phase:
    key: str
    label: str


# Display order. setup_env fetches the conversion tools before the llama runtime on
# Windows and the other way round on Linux, so the interface tracks which phases have
# been *seen* rather than assuming this order holds.
#
# "detect" is not here. It finishes in well under a second -- it is a check for
# nvidia-smi -- so as a step it only ever appeared already complete, which reads as
# one that was skipped.
PHASES: tuple[Phase, ...] = (
    Phase("sync", "Installing Python packages"),
    Phase("xpu", "Checking the GPU can compute"),
    Phase("convert", "Fetching conversion tools"),
    Phase("llama", "Downloading the GPU runtime"),
    Phase("done", "Finishing up"),
)

# Phases that only happen on some accelerators. Showing one that will not run leaves
# a permanent gap in the middle of the row, which looks like something broke rather
# than like a step that does not apply here.
ACCELERATOR_ONLY: dict[str, str] = {"xpu": "xpu"}

ACCEL_MARKER = re.compile(r"^accelerator=(?P<accel>\S+)")


def phases_for(accelerator: str) -> tuple[Phase, ...]:
    """The steps this machine will actually take."""
    return tuple(
        phase for phase in PHASES
        if phase.key not in ACCELERATOR_ONLY or ACCELERATOR_ONLY[phase.key] == accelerator
    )

# Substrings of setup_env's own output, in the order it emits them. Matching on its
# messages keeps this readable, and a message it stops printing shows up as a phase
# that never advances rather than as a crash.
PHASE_HINTS: tuple[tuple[str, str], ...] = (
    ("uv sync", "sync"),
    ("verifying the XPU install", "xpu"),
    ("skipping the XPU check", "convert"),
    # Conversion tooling: resolving the pinned commit is the first thing it prints.
    ("resolves to", "convert"),
    ("sparse checkout of the convert tooling", "convert"),
    ("fetching the convert scripts", "convert"),
    # Conversion tooling finished, so the runtime is next. Matching the *end* of one
    # phase to the start of the next is what keeps the display honest when a phase is
    # skipped entirely.
    ("convert tooling ready", "llama"),
    ("convert tooling already present", "llama"),
    ("torch ships", "llama"),
    ("publishes llama-", "llama"),
    ("downloading llama-", "llama"),
    ("downloading the official install", "llama"),
    ("llama backend=", "llama"),
    # Runtime in place; all that is left is recording where it went.
    ("installed:", "done"),
    ("llama binary already present", "done"),
    ("skipping llama", "done"),
    ("recorded LLAMA_SERVER_BINARY", "done"),
    ("llama install failed", "done"),
)


def label_for(key: str) -> str:
    return next((p.label for p in PHASES if p.key == key), key)


def phase_for(message: str) -> str | None:
    lowered = message.lower()
    for hint, key in PHASE_HINTS:
        if hint.lower() in lowered:
            return key
    return None


def disk_free_gb(path: Path) -> float:
    target = path
    while not target.exists() and target != target.parent:
        target = target.parent
    return shutil.disk_usage(target).free / (1024**3)


def check_disk() -> None:
    """Stop before starting rather than halfway through a multi-gigabyte download."""
    free = disk_free_gb(config.components_root())
    if free < config.MIN_FREE_DISK_GB:
        raise RuntimeError(
            f"Only {free:.1f} GB free where the environment is installed; "
            f"at least {config.MIN_FREE_DISK_GB} GB is needed "
            + ("(virtual environment ~3.7 GB, GPU runtime ~2.7 GB, llama a few hundred MB)."
               if config.IS_WINDOWS else
               "(Linux also installs vLLM: the virtual environment and the download cache "
               "come to about 12 GB each on an Intel GPU).")
        )


def environment_interpreter(venv: Path | None = None) -> Path:
    """The interpreter of an environment: the one in use unless another is named."""
    venv = venv if venv is not None else config.venv_dir()
    return venv / ("Scripts/python.exe" if config.IS_WINDOWS else "bin/python")


def discard_broken_environment(venv: Path | None = None) -> bool:
    """Remove an environment directory that is not an environment. True if it did.

    uv refuses to sync into one: "cannot be used because it is not a valid Python
    environment (no Python executable was found)", and setup stops there every time it
    is tried, because nothing here ever cleared it.

    What leaves one behind is an uninstall. The environment sits in the program
    directory, it holds paths past 260 characters, and an uninstaller that cannot
    delete those leaves the tree with its interpreter gone and its deepest files still
    there. The next install then lands on it. The uninstaller removes them now (see
    installer.iss), but a directory left by an older one is still on people's disks,
    and an interrupted removal of any kind leaves the same thing.

    Nothing of value can be in it: without an interpreter and a pyvenv.cfg it cannot
    run, and uv would have to build it again from nothing either way.
    """
    venv = venv if venv is not None else config.venv_dir()
    if not venv.exists():
        return False
    if environment_interpreter(venv).is_file() and (venv / "pyvenv.cfg").is_file():
        return False
    log.warning("%s is not a usable environment (no interpreter or no pyvenv.cfg); "
                "removing it so setup can build one", venv)
    try:
        maintenance.remove_tree(venv)
    except OSError as exc:
        raise RuntimeError(
            f"An earlier installation left a broken environment at {venv}, and it could "
            f"not be removed ({exc}). Delete that folder and start setup again."
        ) from exc
    return True


def build_command(accel: str | None = None) -> list[str]:
    """The setup_env invocation, with the build named when it has been decided.

    On Windows the script takes the build as a parameter and has no environment
    variable for it, so it goes here; build_env sets TRUSTA_ACCEL for the Linux script.
    """
    script = config.setup_env_script()
    log.info("setup_env script: %s (exists: %s)", script, script.is_file())
    if not script.is_file():
        raise RuntimeError(f"provisioning script not found: {script}")
    if config.IS_WINDOWS:
        command = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)]
        if accel in accel_mod.ACCELS:
            command += ["-Accel", str(accel)]
        return command
    return ["bash", str(script)]


def build_env(accel: str | None = None) -> dict[str, str]:
    env = os.environ.copy()
    if accel in accel_mod.ACCELS:
        # Named, so setup_env's own detection never gets a vote: on a machine with both
        # an NVIDIA and an Intel card it would answer CUDA every time, whatever was chosen.
        env["TRUSTA_ACCEL"] = str(accel)
        if accel == "xpu":
            # The llama build follows the card the user picked, not the one setup_env
            # would find first: its "auto" is CUDA whenever nvidia-smi answers, which
            # would pair Intel PyTorch with a llama that cannot see the Intel card. The
            # Vulkan build sees every card, Intel's included. An explicit setting in the
            # environment still wins.
            env.setdefault("TRUSTA_LLAMA_BACKEND", "vulkan")
    # uv would otherwise create .venv inside the payload directory. Keeping it in the
    # per-user data directory means a reinstall does not re-download it and the program
    # directory does not grow by gigabytes after setup.
    # The environment of the card being set up, which is not the one in use while a second card
    # is being added: that one is left as it is.
    env["UV_PROJECT_ENVIRONMENT"] = str(config.venv_dir(accel))
    env["HF_HOME"] = str(config.hf_home())
    # Where setup_env finds the Visual C++ runtime to place beside torch and llama.
    # Passed rather than derived: the backend project is also run straight from a
    # checkout, where there is no payload and no need for one.
    runtime = config.vcruntime_dir()
    if config.IS_WINDOWS and runtime.is_dir():
        env["TRUSTA_VCRUNTIME_DIR"] = str(runtime)
    # The uv the payload carries. Without it setup_env downloads astral.sh's install
    # script and runs it, which is fine on a developer's machine and not something to
    # do on a user's behalf. Also puts it on PATH, because uv re-executes itself by
    # name in places and a bare "uv" has to resolve to the same binary.
    uv = config.uv_binary()
    if uv is not None:
        env["TRUSTA_UV"] = str(uv)
        env["PATH"] = str(uv.parent) + os.pathsep + env.get("PATH", "")
    if not config.IS_WINDOWS:
        # setup_env leaves an ordinary desktop's system packages alone unless it is asked,
        # which is the right default for a script someone runs by hand but the wrong one
        # here: the user launched an installer, so installing what it needs to build
        # (cmake, git, build-essential, the Vulkan headers) is the job. Without this the
        # tools stay missing, llama.cpp is never built, and the only trace is one line in
        # the log telling a user with no terminal open to run apt themselves. An explicit
        # setting in the environment still wins, including 0 to forbid it.
        env.setdefault("TRUSTA_APT_INSTALL", "1")
    # The build is named by the caller, which asked accel.settle. Everything else
    # setup_env exposes is left alone: it proves an XPU install by running a real GEMM
    # plus a training step before declaring success, and a guess here would not.
    return env


def run(on_line: Callable[[str], None] | None = None,
        on_phase: Callable[[str, str], None] | None = None,
        on_progress: Callable[[progress.Progress], None] | None = None,
        on_phases: Callable[[tuple[Phase, ...]], None] | None = None,
        choose_accel: Callable[[list[accel_mod.Option]], str | None] | None = None) -> str:
    """Run provisioning to completion. Returns the accelerator setup_env settled on.

    choose_accel is asked only when a machine has a real card of each kind and nothing
    was chosen before (see accel.settle); left out, an unattended run takes NVIDIA.

    Raises RuntimeError with the tail of the output if it fails; the full log is kept
    on disk either way, because "provisioning failed" with no detail is unactionable.
    """
    log.info("provisioning requested")

    free = disk_free_gb(config.components_root())
    log.info("disk free at %s: %.1f GB (need %s GB)",
             config.components_root(), free, config.MIN_FREE_DISK_GB)
    check_disk()

    port = state.service_port()
    written = env_file.ensure(port)
    log.info("env keys written: %s", ", ".join(written) if written else "none needed")

    config.log_dir().mkdir(parents=True, exist_ok=True)
    log_path = config.log_dir() / "provision.log"

    accelerator_choice = accel_mod.settle(choose_accel)
    target_env = config.venv_dir(accelerator_choice)
    discard_broken_environment(target_env)
    if accelerator_choice and not accel_mod.forced():
        # Replaced, not filled in: a switch to the other card leaves the old value in a .env
        # that survives it, and the backend would go on reading the card that was given up.
        environments.sync_backend_env(accelerator_choice)
    command = build_command(accelerator_choice)
    environment = build_env(accelerator_choice)
    log.info("command    : %s", " ".join(command))
    log.info("cwd        : %s", config.backend_dir())
    log.info("UV_PROJECT_ENVIRONMENT=%s", environment.get("UV_PROJECT_ENVIRONMENT"))
    log.info("HF_HOME=%s", environment.get("HF_HOME"))
    log.info("output goes to %s", log_path)

    progress.reset_plan()
    meter = progress.Meter(on_progress) if on_progress else None

    try:
        return _run_setup(command, environment, log_path, meter, on_line, on_phase, on_phases,
                          target_env)
    except Cancelled:
        raise
    except Exception as exc:
        accel_mod.forget_failed(network=looks_like_network_failure(str(exc)))
        raise
    finally:
        if meter:
            meter.close()


def _run_setup(command, environment, log_path, meter, on_line, on_phase, on_phases=None,
               venv: Path | None = None) -> str:
    seen_phase: str | None = None
    accelerator = ""
    tail: list[str] = []

    global _running, _cancelled
    _cancelled = False
    with log_path.open("w", encoding="utf-8") as log_file:
        log.info("starting setup_env")
        process = subprocess.Popen(
            command,
            cwd=config.backend_dir(),  # setup_env resolves the project root from its own location
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            # Otherwise a PowerShell console sits open for the whole install.
            creationflags=config.subprocess_flags(),
        )
        assert process.stdout is not None
        _running = process
        for raw in process.stdout:
            line = raw.rstrip("\n")
            log_file.write(line + "\n")
            log_file.flush()  # so the log is readable while a long install is still running
            tail.append(line)
            del tail[:-40]
            if on_line:
                on_line(line)
            if meter:
                progress.plan_from_line(line, environment)

            summary = ACCEL_SUMMARY.match(line)
            if summary:
                accelerator = summary.group("accel")

            marker = MARKER.match(line)
            if not marker:
                continue
            message = marker.group("message")

            # The accelerator is the first thing setup_env prints, which is early
            # enough to publish a step list with the steps this machine will skip
            # already left out.
            accel_line = ACCEL_MARKER.match(message)
            if accel_line and on_phases:
                accelerator = accel_line.group("accel")
                on_phases(phases_for(accelerator))

            phase = phase_for(message)
            if phase and phase != seen_phase:
                seen_phase = phase
                log.info("phase -> %s", phase)
                if meter:
                    meter.set_phase(phase, label_for(phase))
                if on_phase:
                    label = next((p.label for p in PHASES if p.key == phase), phase)
                    on_phase(phase, label)

        code = process.wait()
        _running = None
    log.info("setup_env exited with %s", code)

    if _cancelled:
        # We stopped it. Reporting a non-zero exit as a failure would put
        # "Provisioning failed" in the log for someone who pressed Quit, which is the
        # first thing anyone reads when something is actually wrong.
        raise Cancelled("setup was cancelled")

    if code != 0:
        raise RuntimeError(
            f"Provisioning failed (exit {code}). Full log: {log_path}\n\n" + "\n".join(tail[-15:])
        )

    if not any(SUCCESS in line for line in tail):
        # An exit code of zero without the completion banner means the script ended
        # somewhere unexpected. Treating that as success is how a half-provisioned
        # install reaches a user.
        raise RuntimeError(f"Provisioning ended without reporting completion. Full log: {log_path}")

    # The banner is what setup_env says, not what it did. It has said "Environment
    # setup complete" over an environment with no packages in it: `uv sync` failed,
    # nothing checked its exit code, and the script carried on to the end. That has
    # been fixed in the script, but "provisioned" is this application's claim to its
    # user, so it is checked here against the one artefact that has to exist.
    interpreter = environment_interpreter(venv)
    if not interpreter.is_file():
        raise RuntimeError(
            "Setup reported success but installed no Python environment "
            f"({interpreter} is not there). Full log: {log_path}\n\n"
            + "\n".join(tail[-15:])
        )

    progress.record_package_count()
    lock = lock_fingerprint()
    state.save({"provisioned": True, "accelerator": accelerator or None,
                "environment_lock": lock})
    if accelerator in config.ACCELERATORS:
        # Written beside the packages, so the environment says which card it is for and what it
        # was set up from wherever it is looked at later -- see environments.py.
        try:
            llama = environments.LLAMA_FOR[accelerator]
            environments.write_llama_marker(config.llama_dir(), llama)
            environments.write_marker(venv if venv is not None else config.venv_dir(accelerator),
                                      accelerator, lock, llama)
        except OSError:
            log.exception("could not record the finished environment")
    log.info("provisioning complete, accelerator=%s", accelerator or "unknown")
    return accelerator


# What setup's tools print when the network is what failed -- uv, curl.exe, the
# PowerShell cmdlets and Python's urllib, in their own words. Matched in the output of
# a failed run, so a connection lost halfway through setup is told as that rather than
# as a wall of log; the check before setup covers the machine that was never online.
_NETWORK_MARKERS = (
    "failed to download",
    "request failed after",
    "error sending request",
    "dns error",
    "failed to lookup address",
    "temporary failure in name resolution",
    "name or service not known",
    "could not resolve host",
    "the remote name could not be resolved",
    "no such host is known",
    "network is unreachable",
    "connection timed out",
    "the operation has timed out",
    "connection refused",
    "connection reset",
)


def looks_like_network_failure(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in _NETWORK_MARKERS)


def is_provisioned() -> bool:
    """Trust the recorded flag, but only alongside the artefacts it claims exist."""
    if not state.get("provisioned"):
        return False
    return (config.venv_dir() / ("Scripts" if config.IS_WINDOWS else "bin")).is_dir()


def pinned_llama_version() -> str:
    """The llama.cpp build this payload's setup_env installs, e.g. "b11701"; "" if unknown.

    Read from the setup script itself, which is where the pin lives (both scripts name the
    same build; the backend's tests hold them to it).
    """
    script = (config.backend_dir() / "scripts" /
              ("windows/setup_env.ps1" if config.IS_WINDOWS else "linux/setup_env.sh"))
    try:
        text = script.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return ""
    match = re.search(r'^\s*(?:\$LlamaVersionDefault|LLAMA_VERSION_DEFAULT)\s*=\s*"(b\d+)"',
                      text, re.MULTILINE)
    return match.group(1) if match else ""


def lock_fingerprint() -> str:
    """What the environment was set up for, hashed; "" when the lock file is missing.

    The lock file, and the llama.cpp build the setup script pins. The lock alone left a
    llama upgrade out: a release that moved only the pin did not count as a change, setup
    did not run, and every machine already set up kept the old build.
    """
    try:
        lock = (config.backend_dir() / "uv.lock").read_bytes()
    except OSError:
        return ""
    llama = pinned_llama_version().encode("ascii")
    return hashlib.sha256(lock + b"\0llama=" + llama).hexdigest()[:16]


def environment_is_stale() -> bool:
    """Set up, but for dependencies other than the ones this payload ships.

    An update replaces the backend and leaves the environment it runs in as it was:
    "provisioned" said nothing about which lock file. A machine upgraded from 0.4.8
    went on running the new backend on packages from September. An install that
    predates the fingerprint counts as stale once; setup_env installs only what
    differs, so on an unchanged lock that costs a minute, not a reinstall.
    """
    current = lock_fingerprint()
    return bool(current) and state.get("environment_lock") != current


if __name__ == "__main__":
    try:
        accel = run(on_line=lambda line: print(line, flush=True),
                    on_phase=lambda _key, label: print(f"== {label}", flush=True))
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc
    print(f"provisioned, accelerator={accel or 'unknown'}")
