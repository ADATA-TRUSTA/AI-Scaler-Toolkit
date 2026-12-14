"""Check the machine can run what we are about to install, and fix what we can.

The split is deliberate: prerequisites *we* need are detected and installed here;
optional third-party tools are not this application's business at all.

git was checked here until setup_env stopped needing it. It fetched the GGUF conversion
tooling with a sparse checkout, so a machine without git failed partway through setup;
now that the sources come from an archive of the pinned tag there is nothing to check,
and on Windows nothing to install -- winget has no per-user git, so that check was the
only thing in a deliberately per-user installer that raised a UAC prompt.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from . import accel, applog, config, gpu

log = applog.get("preflight")


@dataclass
class Check:
    key: str
    label: str
    ok: bool
    # A missing requirement stops provisioning; a missing optional degrades a feature.
    required: bool = True
    detail: str = ""
    # Shown when we cannot fix it ourselves.
    remedy: str = ""
    fixer: str = ""


@dataclass
class Report:
    checks: list[Check] = field(default_factory=list)

    @property
    def blocking(self) -> list[Check]:
        return [c for c in self.checks if c.required and not c.ok]

    @property
    def ok(self) -> bool:
        return not self.blocking


def _on_path(name: str) -> bool:
    return shutil.which(name) is not None


def _reg_value_exists(root: str, key: str, value: str) -> bool:
    if not config.IS_WINDOWS:
        return False
    try:
        proc = subprocess.run(
            ["reg", "query", rf"{root}\{key}", "/v", value],
            capture_output=True,
            text=True,
            timeout=15,
            creationflags=config.subprocess_flags(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return proc.returncode == 0


def check_webview2() -> Check:
    """pywebview renders the window with Edge WebView2 on Windows.

    Present on most up-to-date Windows 11 installs, absent often enough on managed
    machines to be worth checking -- without it the app starts and shows nothing.
    """
    if not config.IS_WINDOWS:
        return Check("webview2", "WebView2 runtime", ok=True, required=False,
                     detail="Not used on this platform.")
    key = r"SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"
    found = _reg_value_exists("HKLM", key, "pv") or _reg_value_exists(
        "HKCU", key.replace("WOW6432Node\\", ""), "pv"
    )
    return Check("webview2", "WebView2 runtime", ok=found, required=True,
                 detail="Renders the application window.",
                 remedy="https://developer.microsoft.com/microsoft-edge/webview2/",
                 fixer="webview2")


def check_accelerator() -> Check:
    """A GPU this build has a PyTorch for, which means NVIDIA or Intel.

    Required, and it did not used to be: this reported the NVIDIA driver and said a
    machine without one was a valid configuration. It is not. There are two torch
    extras, cuda and xpu, and nothing else -- so on a machine with neither, setup used
    to download several gigabytes and then fail inside a package build, with an error
    about a missing CUDA toolkit that named nothing a user could act on.

    Checked here because preflight runs before the first byte is downloaded. Whoever
    has such a machine learns it in a sentence instead of ten minutes.

    What counts as a card, and what to do about two of them, is accel.py's and gpu.py's
    to say; this reports their answer. TRUSTA_ACCEL still overrides it, exactly as it
    overrides setup_env's own detection: a check that cannot be overridden is worse than
    no check when the detection is wrong, and it is sometimes wrong -- an unusual driver
    install, a container, a remote session. Someone who names their hardware has said
    more than any probe can.
    """
    resolution = accel.current()
    if resolution.source == "forced":
        return Check("accelerator", "GPU", ok=True, required=True,
                     detail=f"TRUSTA_ACCEL={resolution.accel}, so detection is skipped.")
    if resolution.source == "ask":
        return Check("accelerator", "GPU", ok=True, required=True,
                     detail="NVIDIA and Intel: you will be asked which one to set up.")
    if resolution.accel is not None:
        option = next(o for o in resolution.options if o.accel == resolution.accel)
        how = {"chosen": "as chosen", "only": "the one found",
               "legacy": "the only one found"}[resolution.source]
        detail = f"{option.card}, so the {option.label} build ({how})."
        # Say what is left out and why, so a card that is there but not used does not look like
        # one that was missed. These do not stop the install: the build above has a card.
        for device in gpu.driver_too_old_devices():
            detail += (f" {device.name} is not used: its driver ({device.driver}) is below "
                       f"{gpu.driver_floor(device)}.")
        for device in option.devices:
            if device.note:
                detail += f" {device.note}"
        return Check("accelerator", "GPU", ok=True, required=True, detail=detail)

    # A card that is there and cannot be used says why, in its own words: an old driver names the
    # version it needs and where to get it. "No GPU was found" sent people to check a card that
    # was fine, and an update of the driver is the one thing that fixes this.
    unusable = [d for d in gpu.devices() if d.vendor in ("nvidia", "intel") and not d.usable]
    if unusable:
        parts = [gpu.driver_message(d) if d.driver_too_old
                 else f"{d.name} was found but cannot be used: {d.note}" for d in unusable]
        # The override is for people who know what it does and is written up in the FAQ;
        # here it only sent everyone else to read about it. It goes to the log instead.
        log.info("a card was found but cannot be used; TRUSTA_ACCEL=cuda or xpu skips this "
                 "check, and the install will fail if the driver really is too old")
        return Check("accelerator", "GPU", ok=False, required=True, detail=" ".join(parts),
                     remedy="Update the graphics driver, then open AI Scaler Toolkit again.")

    # Name what is here, when something is. "No NVIDIA or Intel GPU" reads as "no GPU",
    # and for an AMD card that sends someone to check a driver that is working: the card
    # is fine, it is the PyTorch build that does not exist.
    amd = any(d.vendor == "amd" for d in gpu.devices())
    log.info("no supported GPU; TRUSTA_ACCEL=cuda or xpu overrides the detection")
    return Check(
        "accelerator", "GPU", ok=False, required=True,
        detail="An AMD GPU was found, which this version does not support."
               if amd else "No NVIDIA or Intel GPU was found on this machine.",
        remedy="This version supports NVIDIA and Intel graphics cards only."
               if amd else
               "This version supports NVIDIA and Intel graphics cards only. If you have "
               "one and it was not found, update its graphics driver and open AI Scaler "
               "Toolkit again.",
    )


def check_vulkan() -> Check:
    """The Intel path uses the Vulkan build of llama; the runtime normally arrives with
    the Intel driver."""
    if config.IS_WINDOWS:
        found = (Path(os.environ.get("SYSTEMROOT", "C:/Windows")) / "System32" / "vulkan-1.dll").is_file()
    else:
        found = _on_path("vulkaninfo")
    return Check("vulkan", "Vulkan runtime", ok=found, required=False,
                 detail="Used by the llama build for Intel and AMD cards.",
                 remedy="Usually installed with the graphics driver.")


def check_webkitgtk() -> Check:
    """Linux only. Not bundled in the AppImage on purpose: it is large and conflicts
    with the system copy often enough that shipping it causes more breakage than the
    dependency does."""
    if config.IS_WINDOWS:
        return Check("webkitgtk", "WebKitGTK", ok=True, required=False,
                     detail="Not used on this platform.")
    candidates = ("/usr/lib", "/usr/lib64", "/usr/lib/x86_64-linux-gnu")
    found = any(Path(d).glob("libwebkit2gtk-*.so*") for d in candidates if Path(d).is_dir())
    return Check("webkitgtk", "WebKitGTK", ok=found, required=True,
                 detail="Renders the application window on Linux.",
                 remedy="Install your distribution's webkit2gtk package.")


def check_disk() -> Check:
    from .provision import disk_free_gb  # local import: provision imports config, not this

    # Where setup actually writes its gigabytes, which on an installed Windows build is
    # the drive chosen in the installer and not necessarily the one holding the profile.
    root = config.components_root()
    free = disk_free_gb(root)
    return Check("disk", "Free disk space", ok=free >= config.MIN_FREE_DISK_GB, required=True,
                 detail=f"{free:.1f} GB available on {root.anchor or root}, "
                        f"{config.MIN_FREE_DISK_GB} GB needed for setup.",
                 remedy="Free up space and start again.")


def check_path_length() -> Check:
    """Strata's folder follows the program directory, and Strata's tree is deep."""
    root = config.components_root()
    budget = config.STRATA_PATH_BUDGET
    used = len(str(root / "strata"))
    return Check("path-length", "Install path length", ok=used <= budget, required=False,
                 detail=f"{used} of {budget} characters used by {root / 'strata'}.",
                 remedy="Reinstall into a shorter path. Strata cannot be set up from here, "
                        "though everything else works.")


CHECKS = (
    check_disk,
    check_path_length,
    check_webview2,
    check_webkitgtk,
    check_accelerator,
    check_vulkan,
)


def run() -> Report:
    log.info("running %d checks", len(CHECKS))
    report = Report()
    for check in CHECKS:
        try:
            result = check()
            log.info("%-14s %-9s %s", result.key,
                     "ok" if result.ok else ("BLOCKING" if result.required else "missing"),
                     result.detail)
            report.checks.append(result)
        except Exception as exc:  # a probe failing is not the same as the thing missing
            log.warning("%s could not be checked: %s", check.__name__, exc)
            report.checks.append(
                Check(check.__name__, check.__name__, ok=True, required=False,
                      detail=f"could not be checked: {exc}")
            )
    log.info("preflight %s", "passed" if report.ok else
             "BLOCKED by " + ", ".join(c.key for c in report.blocking))
    return report


def describe(checks: Iterable[Check]) -> str:
    lines = []
    for c in checks:
        mark = "ok " if c.ok else ("!! " if c.required else " ? ")
        lines.append(f"{mark} {c.label}: {c.detail}".rstrip())
        if not c.ok and c.remedy:
            lines.append(f"     -> {c.remedy}")
    return "\n".join(lines)


if __name__ == "__main__":
    report = run()
    print(describe(report.checks))
    print()
    print("ready" if report.ok else f"blocked by: {', '.join(c.label for c in report.blocking)}")
