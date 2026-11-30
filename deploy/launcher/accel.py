"""Which PyTorch build this machine gets, decided here and nowhere else.

setup_env used to decide it alone: CUDA when nvidia-smi answered, XPU otherwise. On a
machine with one card that is right. On a laptop with a GeForce and an Intel GPU it is
a coin the user never sees flipped, and every later run -- an update, a repair -- flipped
it again from scratch. So the choice is the launcher's: made once, remembered as the
user's intent (state "accel_choice"), and handed to setup_env on every run so its own
detection never gets a vote.

Only two builds exist -- cuda and xpu are the torch extras and there is nothing else --
so a choice is one of those two, and there is only anything to ask when both have a card.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from dataclasses import dataclass

from . import applog, config, gpu, state

log = applog.get("accel")

ACCELS = ("cuda", "xpu")

# Whether a Linux machine with an NVIDIA card is offered the Intel build as well. It is not,
# for now: AppRun installs the Intel compute runtime (Level Zero, the Vulkan toolchain)
# before the launcher starts, and skips it whenever nvidia-smi answers, so an Intel choice
# made afterwards fails the XPU check several gigabytes in -- and, with nowhere to go but
# the same screen, would fail again on every start. Set this once AppRun installs those
# packages for an Intel card that is not the only one. TRUSTA_ACCEL=xpu still works.
LINUX_OFFERS_BOTH = False

# Roughly what a first install downloads, so the choice can say so before it is made.
# Same figures ComfyUI's card shows for the same builds.
DOWNLOAD_GB = {"cuda": 2.3, "xpu": 1.8}

LABELS = {"cuda": "NVIDIA (CUDA)", "xpu": "Intel (XPU)"}


@dataclass(frozen=True)
class Option:
    accel: str                          # "cuda" or "xpu"
    devices: tuple[gpu.Device, ...]     # the usable cards that build can drive
    legacy: bool                        # every one of them is an Intel part XPU cannot use

    @property
    def label(self) -> str:
        return LABELS[self.accel]

    @property
    def card(self) -> str:
        """The card to name on a button: the first, and how many more there are."""
        first = self.devices[0].name
        return first if len(self.devices) == 1 else f"{first} (+{len(self.devices) - 1} more)"


def _legacy_intel(device: gpu.Device) -> bool:
    """An Intel part from before Xe: UHD and HD Graphics.

    The XPU build drives Arc, Iris Xe and the Core Ultra iGPU. It does not drive these,
    and most laptops that also carry a GeForce carry one of them -- so counting it as a
    second choice offers a download that can only fail at the compute check, several
    gigabytes in. It still counts when it is the only thing there (see resolve): that is
    how a machine with just one has always installed, and refusing it now would change
    what used to work.
    """
    if device.vendor != "intel":
        return False
    name = device.name
    if re.search(r"\b(Iris|Xe|Arc)\b", name, re.IGNORECASE):
        return False
    return bool(re.search(r"\b(UHD|HD)\s+Graphics\b", name, re.IGNORECASE))


def options(found: list[gpu.Device] | None = None) -> list[Option]:
    """One option per build that has a card to run on, in the order they are offered."""
    found = gpu.devices() if found is None else found
    result = []
    for accel in ACCELS:
        cards = tuple(d for d in found if d.backend == accel and d.usable)
        if cards:
            result.append(Option(accel, cards, all(_legacy_intel(d) for d in cards)))
    return result


def choosable(opts: list[Option]) -> list[Option]:
    """The options a person can be asked to pick between.

    Not the same as the ones that exist: an old Intel part is only ever a fallback, and
    on Linux the Intel build is not offered beside an NVIDIA card (LINUX_OFFERS_BOTH).
    Both still count as available -- a machine that already runs one keeps running it.
    """
    real = [o for o in opts if not o.legacy]
    if not config.IS_WINDOWS and not LINUX_OFFERS_BOTH and any(o.accel == "cuda" for o in real):
        real = [o for o in real if o.accel == "cuda"]
    return real


@dataclass(frozen=True)
class Resolution:
    accel: str | None
    # forced:  TRUSTA_ACCEL named it            chosen: the user picked it earlier
    # only:    the one build with a real card   legacy: only an old Intel part is here
    # ask:     two real choices, nothing remembered   none: nothing can run torch
    source: str
    options: tuple[Option, ...]


def forced() -> str | None:
    value = os.environ.get("TRUSTA_ACCEL", "").strip().lower()
    return value if value in ACCELS else None


def resolve(found: list[gpu.Device] | None = None, stored: str | None = None,
            override: str | None = None) -> Resolution:
    opts = options(found)
    offered = tuple(opts)
    if override in ACCELS:
        # Said by someone who knows their hardware better than a probe does. Honoured
        # even when no card of that kind was found: a check that cannot be overridden is
        # worse than none when the detection is wrong.
        return Resolution(override, "forced", offered)

    available = {o.accel for o in opts}
    if stored in available:
        return Resolution(stored, "chosen", offered)
    # A remembered choice whose card is gone falls through to detection rather than
    # being obeyed into an install that cannot work.

    real = choosable(opts)
    if len(real) == 1:
        return Resolution(real[0].accel, "only", offered)
    if len(real) > 1:
        return Resolution(None, "ask", offered)
    if opts:
        return Resolution(opts[0].accel, "legacy", offered)
    return Resolution(None, "none", offered)


def stored_choice() -> str | None:
    """What the user wants, or failing that what is already installed.

    An install made before this existed has no recorded choice, only the accelerator its
    setup reported. Treating that as the choice is what stops an update from asking a
    question of someone who has been running happily on one build for months -- and, on a
    machine with two cards, from answering it differently than the first time did.
    """
    for key in ("accel_choice", "accelerator"):
        value = state.get(key)
        if value in ACCELS:
            return value
    return None


def current() -> Resolution:
    return resolve(stored=stored_choice(), override=forced())


def settle(choose: Callable[[list[Option]], str | None] | None = None) -> str | None:
    """The build to install, asking only when there is a real question.

    `choose` is handed the options and returns an accel, or None for "no answer" (a
    window closed mid-question). Without one -- an unattended install -- the first
    option wins, which is NVIDIA: the card that has always been picked when both were
    there, so a headless run does what it did before this existed.

    The answer is written down. That is what keeps an update or a repair from asking
    again, or worse from answering differently.
    """
    resolution = current()
    accel = resolution.accel
    if resolution.source == "ask":
        if choose is not None:
            picked = choose(list(resolution.options))
            accel = picked if picked in ACCELS else None
        if accel is None:
            accel = resolution.options[0].accel
            log.info("two builds are possible and nobody chose; taking %s", accel)
    if accel is not None and resolution.source != "forced":
        remember(accel)
    log.info("accelerator: %s (%s)", accel, resolution.source)
    return accel


def forget_failed(network: bool = False) -> None:
    """A setup that was told to build one card has failed: do not hold the user to it.

    Without this a choice that cannot work is a trap. Pick Intel, have the compute check
    fail on an old driver, and the next start resolves "chosen" and builds Intel again,
    forever -- with a failure screen that only offers Close, and a Settings page that is
    not reachable until setup has finished. Forgotten, the next start asks again.

    Not when something is already installed (a failed update keeps what runs), not when
    the failure was the network (the same choice is right once it is back), and not when
    there was never a question to get wrong.
    """
    if network or forced() or state.get("accelerator") in ACCELS:
        return
    if len(choosable(options())) > 1 and state.get("accel_choice"):
        log.warning("setup failed on %s; forgetting the choice so the next start asks again",
                    state.get("accel_choice"))
        state.set("accel_choice", None)


def remember(accel: str) -> None:
    if accel in ACCELS and state.get("accel_choice") != accel:
        state.set("accel_choice", accel)


def describe() -> dict:
    """What the settings page needs to draw the switch."""
    resolution = current()
    installed = state.get("accelerator")
    shown = choosable(list(resolution.options))
    return {
        "installed": installed if installed in ACCELS else None,
        "choice": resolution.accel,
        "can_switch": len(shown) > 1,
        "options": [
            {
                "accel": o.accel,
                "label": o.label,
                "card": o.card,
                "legacy": o.legacy,
                "download_gb": DOWNLOAD_GB[o.accel],
            }
            for o in shown
        ],
    }
