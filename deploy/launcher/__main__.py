"""Tray application: first-run setup, then a window onto the existing WebUI.

Division of labour, matching what a desktop AI tool is expected to do: the WebUI owns
the work (training and inference settings), and the tray owns the environment (the
service, its port, optional components, updates).

Threading is not incidental here. pywebview must own the main thread on Windows, so
the tray icon runs on a worker thread and all of the first-run sequencing happens in
the callable passed to webview.start().
"""

from __future__ import annotations

import argparse
import contextlib
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from . import (
    accel,
    applog,
    autostart,
    brand,
    browser,
    comfyui,
    components,
    config,
    connectivity,
    env_file,
    environments,
    firewall,
    hardening,
    maintenance,
    preflight,
    progress,
    provision,
    remedy,
    service_manager,
    shortcuts,
    single_instance,
    starter_model,
    state,
    updater,
)

UI_DIR = config.resource_root() / "launcher" / "ui"

# Setup needs a small window: it shows one heading, one bar and a row of pips. The
# interface that follows needs a large one, and the shape depends on whether the chat
# panel is showing -- a column laid out for 480px in a 1320px frame is mostly empty.
SETUP_SIZE = (660, 580)

# Used only when the screen cannot be established; otherwise the interface is sized to
# it by interface_size below.
COMPACT_SIZE = (640, 880)
EXPANDED_SIZE = (1320, 880)

# The settings column is laid out at a fixed 480px and does not reflow, so the compact
# window has one correct width whatever the screen is -- widening it adds empty space,
# not content. Only the expanded shape, which is that column plus a chat panel that
# takes what is left, has anything to do with a bigger screen.
COMPACT_WIDTH = 640

# How much of the screen the window asks for, and the most it is allowed to take. The
# fraction is what leaves room for the desktop's own furniture, and that slack is doing
# real work: nothing here can measure a dock. Wayland does not tell a client where the
# struts are -- Gdk's get_workarea returns the whole screen, and so does the webview's
# screen.availWidth -- and it does not let a client place its own window either, so a
# window that comes out too wide cannot be measured or moved back afterwards. Leaving
# a fifth of the width unasked-for is what keeps it on screen wherever it is put.
#
# Caps only, deliberately no lower bound. A first version had one, and on a 1024x768
# display it pushed the width up to a figure the screen could not give, which then got
# clamped to 97% of it -- and the dock took the rest. A minimum wider than the screen
# is not a minimum, it is an overflow. MIN_WINDOW_SIZE below is the real floor.
MAX_WINDOW_SIZE = (1600, 1000)
SCREEN_FRACTION = (0.80, 0.85)

# Nothing smaller is usable, so the sizes above are never trimmed below this even on a
# screen that cannot fit it -- a window running off the edge is better than one with no
# room for its own controls.
MIN_WINDOW_SIZE = (520, 480)

# The floor above is the compact shape's: one 480px column and its own frame. The
# expanded shape is that column plus a chat panel, and the column does not reflow, so
# every pixel below this comes out of the chat panel -- which has no minimum of its
# own and simply gets narrower until its contents no longer fit in it.
#
# Not hypothetical. A window dragged narrow while expanded was remembered at 636, and
# every later "Show chat" restored it: 480 for the column, and a 150px strip for the
# chat panel, in which the message area had vanished and only the composer's
# background was still visible. 480 for the column plus 360 for a panel that can hold
# a line of conversation, plus the frame.
EXPANDED_MIN_WIDTH = 880

# Taken off the screen before a window is sized to it. A desktop keeps some of the
# screen for itself -- a top bar, a dock, the window's own title bar -- and a window
# sized to the full height opens with its lower edge under whatever is there. Width is
# less contended than height, hence the difference.
SCREEN_MARGIN = (32, 96)

# How long after asking for a size a resize still counts as ours rather than the user's.
# Not a size tolerance: the window manager does not grant what was asked for -- asking
# for 640x653 produced an event reporting 692x742, its own decorations -- and any
# tolerance wide enough to cover that is wide enough to swallow a real drag.
_OUR_RESIZE_WINDOW = 2.0

# How long the window must sit still before a drag is treated as finished. A drag
# delivers an event per frame: one measured drag produced thirty in two seconds, and
# each would otherwise rewrite the state file for a decision the user had not made yet.
_DRAG_SETTLE_SECONDS = 0.4


REPAIR_KEEPS = ("service_port", "lan_access", "api_key", "autostart", "starter_model")


def _restore_user_settings(kept: dict) -> None:
    """Put the user's own choices back after a repair cleared the launcher state.

    The port goes through set_port so the .env and the frontend's config.json agree
    with it again, not just the state file.
    """
    for key, value in kept.items():
        if key != "service_port" and value is not None:
            state.set(key, value)
    port = kept.get("service_port")
    if isinstance(port, int) and port != config.DEFAULT_SERVICE_PORT:
        service_manager.set_port(port)


def claim_desktop_identity() -> None:
    """Say which application this window belongs to, before one is created.

    A Linux desktop matches a window to its .desktop file -- and so to its icon and its
    place in the dock -- by the window's app_id, which GTK takes from the program name.
    pywebview's GTK backend sets no program name, no WM_CLASS and no application id:
    checked, there is not a line in it that does. So the window arrived anonymous, the
    shell could not pair it with ai-scaler-toolkit.desktop, and the dock showed a
    generic icon beside an entry whose Icon= was correct all along.

    Set here rather than anywhere nearer the window, because GTK reads the program name
    when the window is realised and ignores it afterwards.

    Windows does not work this way -- the taskbar follows the executable, which the
    installer already owns -- and there is nothing to do there.
    """
    if config.IS_WINDOWS:
        return
    try:
        import gi

        gi.require_version("Gtk", "3.0")
        from gi.repository import GLib

        GLib.set_prgname(config.APP_ID)
        GLib.set_application_name(config.APP_TITLE)
    except Exception as exc:  # noqa: BLE001 - an unnamed window is a cosmetic loss
        log.info("could not claim the desktop identity: %s", exc)
        return
    log.info("desktop identity: %s (%s)", config.APP_ID, config.APP_TITLE)


def screen_size() -> tuple[int, int] | None:
    """The screen a window will open on, or None when that cannot be established.

    pywebview answers this from its platform layer, which is up before the loop starts,
    so it can be asked while deciding the size to create a window at. A session that
    reports no screens at all -- headless, or an unusual compositor -- gets None, and
    the caller then uses the size it asked for, which is what this did before.

    The first screen, not the largest: that is the primary on every backend that orders
    them, and it is where a window opens unless something else places it.
    """
    try:
        import webview

        screens = webview.screens
    except Exception:  # noqa: BLE001 - any failure here means "cannot tell"
        return None
    for screen in screens or ():
        width, height = getattr(screen, "width", 0), getattr(screen, "height", 0)
        if width and height:
            return int(width), int(height)
    return None


def fit_to_screen(size: tuple[int, int]) -> tuple[int, int]:
    """Trim a wanted size to what the screen can actually show.

    The sizes above are written for a desktop monitor and were applied whatever the
    screen was. On a 1024x768 display -- a VM, a projector, an older laptop -- asking
    for the interface put a 1320x880 window past two edges at once, with the controls
    down the right-hand side of the page unreachable. Showing the chat panel is where
    that surfaced, because it is the only action that makes the window wider.
    """
    screen = screen_size()
    if screen is None:
        return size
    return (
        min(size[0], max(MIN_WINDOW_SIZE[0], screen[0] - SCREEN_MARGIN[0])),
        min(size[1], max(MIN_WINDOW_SIZE[1], screen[1] - SCREEN_MARGIN[1])),
    )


def size_key(compact: bool) -> str:
    return "compact_size" if compact else "expanded_size"


def minimum_size(compact: bool) -> tuple[int, int]:
    """The smallest this shape can be and still show what it is for.

    Per shape, like the remembered size: the compact window is one column, and 520 is
    enough for it. The expanded one is that column plus a chat panel, so its floor is
    wider -- see EXPANDED_MIN_WIDTH.
    """
    if compact:
        return MIN_WINDOW_SIZE
    return (max(MIN_WINDOW_SIZE[0], EXPANDED_MIN_WIDTH), MIN_WINDOW_SIZE[1])


def remembered_size(compact: bool) -> tuple[int, int] | None:
    """The size the user last dragged this shape to, if they ever did.

    Per shape, because the window has two and they are not interchangeable: the
    settings column alone, and that column with the chat panel beside it. Trimmed to
    the current screen on the way out, so a size chosen on a desktop monitor does not
    hang off the edge of the laptop it is next opened on.
    """
    stored = state.get(size_key(compact))
    try:
        width, height = int(stored[0]), int(stored[1])
    except (TypeError, ValueError, IndexError):
        return None
    floor = minimum_size(compact)
    if width < MIN_WINDOW_SIZE[0] or height < MIN_WINDOW_SIZE[1]:
        return None
    # Raised rather than rejected: a width this shape cannot survive is the one part
    # of their choice to overrule, and discarding the whole size would throw away a
    # height they meant. The stored value is left alone -- the next drag replaces it,
    # and a size we corrected is not a size they chose.
    return fit_to_screen((max(width, floor[0]), max(height, floor[1])))


def interface_size(compact: bool) -> tuple[int, int]:
    """How big to make the window for the interface, on this screen.

    Sized to the screen rather than fixed. The constants above were written on one
    monitor and applied everywhere: on a 1024x768 display the expanded window ran past
    two edges at once, and on a large one it stayed a small window in the middle of an
    empty desktop.

    Width only adapts when expanded -- see COMPACT_WIDTH. Height always does, since
    every part of the interface is a list that can usefully be longer.

    A size the user dragged this shape to wins, because they decided it. Toggling the
    chat panel still moves the window -- to the other shape's size -- so the control
    always does something visible, which is what one size for both shapes took away.
    """
    chosen = remembered_size(compact)
    if chosen is not None:
        return chosen

    screen = screen_size()
    if screen is None:
        return COMPACT_SIZE if compact else EXPANDED_SIZE

    width = COMPACT_WIDTH
    if not compact:
        width = min(MAX_WINDOW_SIZE[0], round(screen[0] * SCREEN_FRACTION[0]))
    height = min(MAX_WINDOW_SIZE[1], round(screen[1] * SCREEN_FRACTION[1]))
    # Through fit_to_screen, not instead of it: the bounds above are what the interface
    # wants, and the screen still has the last word on a display smaller than the lower
    # bound.
    return fit_to_screen((width, height))

# Long enough to read "Setup complete" and the time it took, short enough not to be a
# step. The button was removed: after a nine-minute wait, asking for a click before
# showing the thing that was being installed is friction, not ceremony.
DONE_PAUSE_SECONDS = 2.2

# Injected into every page the window loads, so the interface can tell the window to
# change shape, and open this application's settings, without knowing anything about
# how the window is implemented.
#
# The event goes last. These are installed on the window's loaded event, which is after
# the interface has rendered: a hook the page only ever calls can be looked up when it
# is called, but the settings button decides whether to be drawn at all, so it has to be
# told when the hook arrives. A browser never sends it, and never shows the button.
HOST_HOOK = """
window.__hostViewChange = function (compact) {
  if (window.pywebview && window.pywebview.api && window.pywebview.api.set_compact) {
    window.pywebview.api.set_compact(!!compact);
  }
};
window.__hostOpenSettings = function () {
  if (window.pywebview && window.pywebview.api && window.pywebview.api.open_settings) {
    window.pywebview.api.open_settings();
  }
};
window.dispatchEvent(new Event("hostready"));
"""

# F5 and Ctrl+R reload the page, as they do in a browser. Neither webview does it on its
# own: WebView2 has its browser shortcuts off unless pywebview runs in debug mode, and
# pywebview binds nothing to them under WebKitGTK -- so in the window the keys did
# nothing, while the same interface in a browser reloaded. Guarded so a page that gets
# this twice (every load re-injects it) still reloads once.
#
# Not on the setup screen. It is a local file the launcher writes progress into as it
# goes, and reloading it would wipe what it shows until the next update arrived.
RELOAD_KEYS = """
(function () {
  if (window.__hostReloadKeys) { return; }
  window.__hostReloadKeys = true;
  window.addEventListener("keydown", function (e) {
    var reload = e.key === "F5" ||
      ((e.ctrlKey || e.metaKey) && !e.altKey && (e.key === "r" || e.key === "R"));
    if (!reload) { return; }
    e.preventDefault();
    window.location.reload();
  }, true);
})();
"""

log = applog.get("main")


def _mark_data_uri() -> str:
    """The application mark for the setup window.

    Sent as data because the page is loaded from a file: a reference to the payload
    directory would not resolve, and would break again once the window navigates to the
    interface over http.
    """
    path = config.payload_dir() / layout_mark_name()
    if not path.is_file():
        log.info("no application mark at %s; the lettered tile stands in", path)
        return ""
    try:
        import base64

        data = base64.b64encode(path.read_bytes()).decode("ascii")
    except OSError:
        log.warning("could not read the application mark at %s", path)
        return ""
    log.info("application mark: %s (%d bytes)", path.name, path.stat().st_size)
    return "data:image/png;base64," + data


def layout_mark_name() -> str:
    """Kept in step with what packaging writes, without importing the packaging code
    into the shipped application."""
    return "app-mark.png"


def _has_appindicator_typelib() -> bool:
    """Whether the desktop can show a tray icon through AppIndicator.

    The same directories AppRun checks before offering to install the package, kept in
    step with it: this is the fallback for a machine where that install did not happen.
    """
    for directory in ("/usr/lib/x86_64-linux-gnu/girepository-1.0",
                      "/usr/lib/aarch64-linux-gnu/girepository-1.0",
                      "/usr/lib64/girepository-1.0",
                      "/usr/lib/girepository-1.0"):
        path = Path(directory)
        if not path.is_dir():
            continue
        for pattern in ("AyatanaAppIndicator3-*.typelib", "AppIndicator3-*.typelib"):
            if any(path.glob(pattern)):
                return True
    return False


def _icon_path() -> Path | None:
    """The icon packaging chose, under the fixed name it writes.

    Falling back to the frontend package keeps a source checkout looking right, but the
    packaged build must use app.ico: only one frontend package survives into a payload,
    and its icon is not necessarily the brand the application is meant to show.
    """
    packaged = config.payload_dir() / "app.ico"
    if packaged.is_file():
        return packaged
    for package in ("dist", "dist_client"):
        directory = config.payload_dir() / "frontend" / package
        if not directory.is_dir():
            continue
        for icon in sorted(directory.glob("*.ico")):
            return icon
    return None


class WindowApi:
    """Exposed to every page the main window loads."""

    def __init__(self, launcher: Launcher) -> None:
        self._launcher = launcher

    def open_app(self) -> None:
        self._launcher.reload_window()

    def close_unsupported(self) -> None:
        """Exit, for the screen that says this machine cannot run it -- or cannot
        finish setting it up."""
        self._launcher.quit()

    def open_log(self) -> None:
        """The setup log, in whatever this desktop opens a text file with.

        Off the bridge's thread, since a desktop's opener can take its time; and not
        through _open_url_async, whose fallback tells the user where the interface is
        running, which is not what they asked for here."""
        uri = (config.log_dir() / "provision.log").as_uri()
        threading.Thread(target=browser.open_url, args=(uri,), name="open-log",
                         daemon=True).start()

    def choose_accelerator(self, accel_id: str) -> None:
        """The answer to the question progress.html asks when there are two cards."""
        self._launcher.answer_accelerator(str(accel_id))

    def set_compact(self, compact: bool) -> None:
        """The interface hid or showed its chat panel; match the window to it."""
        self._launcher.set_compact(compact)

    def open_settings(self) -> None:
        """The interface's settings button: the same window as the tray's Settings.

        One window, not a second copy of it: open_settings raises the one already
        open rather than stacking another, whichever of the two asked.
        """
        self._launcher.open_settings()


# What a key may be made of. Sent as an HTTP header and pasted into a single-quoted
# shell argument on the other computer, so no spaces, no quotes, nothing a shell or a
# header would mangle -- the characters token_urlsafe uses, plus a few more people type.
_API_KEY_CHARS = re.compile(r"[A-Za-z0-9._~+/=-]+")
# Sixteen, with some variety: a short or repetitive key someone types is the one that can
# be guessed. The service also locks out an address after repeated wrong keys (see
# remote_access.py in the backend), which is what makes sixteen enough.
API_KEY_MIN_LENGTH = 16


def _api_key_problem(value: str) -> str:
    """Why a key the user typed cannot be used, or "" when it can."""
    if len(value) < API_KEY_MIN_LENGTH:
        return f"Use at least {API_KEY_MIN_LENGTH} characters."
    if not _API_KEY_CHARS.fullmatch(value):
        return "Use letters, digits and . _ ~ + / = - only, without spaces or quotes."
    if len(set(value)) < 6:
        return "Use a key with more variety than that -- a few repeated characters are easy to guess."
    return ""


class SettingsApi:
    """Bridge exposed to the settings page. Every method is called from JavaScript."""

    def __init__(self, launcher: Launcher) -> None:
        self._launcher = launcher
        self._update: updater.UpdateStatus | None = None
        self._install: dict[str, Any] = {}

    def get_state(self) -> dict[str, Any]:
        stored = state.load()
        return {
            "autostart": autostart.is_enabled(),
            "service_port": stored["service_port"],
            "installed_version": config.app_version(),
            "setup_estimate": config.SETUP_TIME_ESTIMATE,
            "updated_from": self._take_updated_from(),
            "accelerator": stored["accelerator"],
            "last_setup": stored["last_setup"],
            "package_count": stored["package_count"],
            # The address, not just the number. "Backend service: 8571" reads as one
            # of several services with several ports; the interface the reader is
            # looking at is served on this one, and showing the URL says so without
            # anyone having to read a paragraph.
            "service_url": config.service_url(stored["service_port"]),
            # Shown read-only. The launcher owns the application port and nothing else
            # -- this belongs to an inference configuration, and the load-model request
            # carries its own, so anything written here would be overwritten.
            "llama_port": config.LLAMA_SERVER_PORT,
            # Omitted where vLLM cannot run at all: on Windows the backend refuses the
            # engine up front, so a port for it is a number for something that will
            # never start.
            "vllm_port": None if sys.platform == "win32" else config.VLLM_PORT,
            "platform": sys.platform,
        }

    def set_autostart(self, enabled: bool) -> dict[str, Any]:
        try:
            autostart.set_enabled(bool(enabled))
            state.set("autostart", bool(enabled))
            return {"ok": True}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def set_port(self, port: int) -> dict[str, Any]:
        try:
            port = int(port)
        except (TypeError, ValueError):
            return {"ok": False, "error": "That is not a port number."}
        if not 1024 <= port <= 65535:
            return {"ok": False, "error": "Choose a port between 1024 and 65535."}

        current = state.service_port()
        if port != current and not service_manager.is_port_free(port):
            return {"ok": False, "error": f"Port {port} is already in use by something else."}

        service = self._launcher.service
        try:
            # Stopped while the old port is still the recorded one. A service this
            # launcher adopted has no process handle, so stop() finds it by port; after
            # set_port it would look at the new port and leave the old backend running.
            service.stop()
            service_manager.set_port(port)
            service.start()
            self._launcher.reload_window()
            return {"ok": True}
        except Exception as exc:
            with contextlib.suppress(Exception):
                if state.service_port() != current:
                    service_manager.set_port(current)
                service.start()
            return {"ok": False, "error": str(exc)}

    def accelerator_state(self) -> dict[str, Any]:
        """The Settings page's compute-device block: what is installed, what could be."""
        described = accel.describe()
        built = environments.installed_accels()
        active = config.active_accelerator()
        for option in described["options"]:
            option["installed"] = option["accel"] in built
            option["active"] = option["accel"] == active
        described["installed"] = active if active in built else described["installed"]
        return described

    def accelerator_sizes(self) -> dict[str, int]:
        """How much each built environment holds, at most. Walking one takes seconds, so the
        page asks for this after it has drawn, and says "counting" until it arrives."""
        sizes: dict[str, int] = {}
        for built in environments.installed_accels():
            path = environments.env_path(built)
            if path is not None:
                sizes[built] = environments.size_bytes(path)
        return sizes

    def switch_accelerator(self, accel_id: str) -> dict[str, Any]:
        """Move the service to another card: at once if it is built, else build it first.

        Nothing the other card has is removed, so going back is as quick as going there was
        slow. See Launcher._switch for what happens when a build does not finish.
        """
        accel_id = str(accel_id)
        offered = {o.accel for o in accel.choosable(list(accel.current().options))}
        if accel_id not in offered:
            return {"ok": False, "error": "That graphics card is not available on this computer."}
        if accel_id == config.active_accelerator():
            return {"ok": False, "error": "That is already the card in use."}
        try:
            self._launcher.begin_switch(accel_id)
            return {"ok": True}
        except Exception as exc:
            log.exception("could not start the switch")
            return {"ok": False, "error": str(exc)}

    def remove_accelerator(self, accel_id: str) -> dict[str, Any]:
        """Remove the environment of a card that is not in use, to get the space back."""
        try:
            freed = environments.remove(str(accel_id))
            return {"ok": True, "freed": freed}
        except environments.EnvironmentProblem as exc:
            return {"ok": False, "error": str(exc)}
        except OSError as exc:
            log.exception("could not remove the %s environment", accel_id)
            return {"ok": False, "error": f"Could not remove it: {exc}. Close anything using it "
                                          "and try again."}

    def repair_environment(self) -> dict[str, Any]:
        """Throw the installed environment away and build it again.

        The counterpart to this -- removing the application itself -- belongs to the
        uninstaller, not to a settings page. This one exists because the environment
        can be broken without the application being broken: a half-finished install, a
        virus scanner that ate a file, a torch build that no longer imports. Repairing
        it should not mean reinstalling everything.

        The model cache is kept. It is not part of what breaks and re-downloading tens
        of gigabytes to fix a virtual environment would be its own kind of failure.
        """
        try:
            self._launcher.begin_repair()
            return {"ok": True}
        except Exception as exc:
            log.exception("could not start the repair")
            return {"ok": False, "error": str(exc)}

    def check_update(self) -> dict[str, Any]:
        self._update = updater.check()
        log.info("update check: latest=%s available=%s reason=%s",
                 self._update.latest, self._update.available, self._update.reason)
        return {
            "current": self._update.current,
            "latest": self._update.latest,
            "available": self._update.available,
            "reason": self._update.reason,
        }

    def open_release_page(self) -> None:
        if self._update:
            updater.open_release_page(self._update)

    def install_update(self, ignore_driver: bool = False) -> dict[str, Any]:
        """Download the newer release, verify it, and restart into it. Runs in the background.

        An old graphics driver is said first, once: the page offers "Update anyway", which
        comes back here with ignore_driver set. Nothing is installed until then.

        The page polls update_progress. The application quits itself once the update
        is handed over; the helper that applies it reopens the new version.
        """
        status = self._update
        if not status or not status.available:
            return {"ok": False, "error": "no newer version to install; check again first"}
        if self._install.get("phase") in ("downloading", "verifying", "restarting"):
            return {"ok": True}
        if not ignore_driver:
            warning = updater.driver_warning()
            if warning:
                return {"ok": False, "driver": True, "error": warning}
        self._install = {"phase": "downloading", "done": 0, "total": 0, "error": None}

        def on_bytes(done: int, total: int) -> None:
            self._install.update(done=done, total=total)

        def work() -> None:
            try:
                downloaded = updater.download_verified(status, updater.install_dir(), on_bytes)
                self._install["phase"] = "verifying"
                updater.apply_and_relaunch(downloaded, os.getpid())
                self._install["phase"] = "restarting"
                state.set("updated_from", config.app_version())
                log.info("update to %s handed over; quitting so it can be applied", status.latest)
                time.sleep(1.5)  # long enough for the page to say so
                self._launcher.quit()
            except Exception as exc:
                log.exception("the update failed")
                self._install.update(phase="failed", error=str(exc))

        threading.Thread(target=work, name="update", daemon=True).start()
        return {"ok": True}

    def update_progress(self) -> dict[str, Any]:
        return dict(self._install)

    @staticmethod
    def _take_updated_from() -> str | None:
        """The version an update from this page replaced, said once after it finished.

        Recorded before quitting; cleared the first time the settings page shows it.
        Still the old version means the update did not take, so there is nothing to say.
        """
        before = state.get("updated_from")
        if not before:
            return None
        state.set("updated_from", None)
        return before if before != config.app_version() else None

    def open_url(self, url: str) -> None:
        # Through the launcher, which is where _open_url_async lives. Calling it on
        # self raised AttributeError, and pywebview swallows what a bridge method
        # raises -- so every "Vendor page" button did nothing at all, on both
        # platforms, with nothing in the log to say why.
        if str(url).startswith(("http://", "https://")):
            self._launcher._open_url_async(url)


    # ------------------------------------------------------------- components

    def list_components(self) -> list[dict[str, Any]]:
        return components.listing()

    def set_lan_access(self, enabled: bool) -> dict[str, Any]:
        """Let other machines on the network reach the service, or stop letting them.

        The service binds where .env says, so this rewrites that one key and restarts
        it -- a listening socket's address cannot be changed under it.

        Other machines get the inference API (/v1/) only, and only with the key: the service checks
        both (service/remote_access.py in the backend). The key is made here the first
        time the switch goes on, so there is never a moment the port is open without
        one.
        """
        enabled = bool(enabled)
        previous = bool(state.get("lan_access"))
        if enabled == previous:
            return {"ok": True, **self.network_details()}
        if enabled and not state.get("api_key"):
            state.set("api_key", config.new_api_key())

        # Written first because bind_host reads them, and put back if the restart does
        # not happen. A failure that leaves them written is not a failure: the page
        # reverts its switch and says so, while the state file still says the port is
        # open -- so the next repaint shows the switch back on, and the next start
        # binds to the network with nobody having agreed to it. Nothing is "on" until
        # a service is listening that way.
        state.set("lan_access", enabled)
        env_file.set_host(config.bind_host())
        try:
            self._launcher.service.restart()
        except Exception as exc:  # noqa: BLE001 - reported, not raised at the page
            log.exception("could not restart the service after changing the bind address")
            state.set("lan_access", previous)
            env_file.set_host(config.bind_host())
            with contextlib.suppress(Exception):
                # The old address is the one the user still believes is in force, so
                # the service is put back on it rather than left wherever it stopped.
                self._launcher.service.restart()
            return {"ok": False, "error": f"Could not restart the service: {exc}",
                    **self.network_details()}
        log.info("lan access %s; service bound to %s",
                 "enabled" if enabled else "disabled", config.bind_host())
        return {"ok": True, **self.network_details()}

    def regenerate_api_key(self) -> dict[str, Any]:
        """Replace the key with a new random one -- for a key that has been shared too
        widely. Every other computer set up with the old one has to be given the new."""
        return self._change_api_key(config.new_api_key())

    def set_api_key(self, value: str) -> dict[str, Any]:
        """Use a key the user chose, for one they already have on the other computers."""
        value = str(value or "").strip()
        problem = _api_key_problem(value)
        if problem:
            return {"ok": False, "error": problem, **self.network_details()}
        return self._change_api_key(value)

    def _change_api_key(self, value: str) -> dict[str, Any]:
        """Store the key, and restart the service if it is the one in force.

        The service reads it from its environment, which only a restart replaces. While
        the switch is off nothing is listening for it, so nothing is restarted.
        """
        previous = str(state.get("api_key") or "")
        if value == previous:
            return {"ok": True, **self.network_details()}
        state.set("api_key", value)
        if state.get("lan_access"):
            try:
                self._launcher.service.restart()
            except Exception as exc:  # noqa: BLE001 - reported, not raised at the page
                log.exception("could not restart the service after changing the API key")
                # Put back, for the same reason set_lan_access does: the old key is the
                # one still in force if the service did not come back with the new.
                state.set("api_key", previous)
                with contextlib.suppress(Exception):
                    self._launcher.service.restart()
                return {"ok": False, "error": f"Could not restart the service: {exc}",
                        **self.network_details()}
        log.info("API key for other computers changed")
        return {"ok": True, **self.network_details()}

    def network_details(self) -> dict[str, Any]:
        """What another machine would need, and whether it can be used yet.

        The commands are given as text to copy rather than a file to download: the
        other machine's Hermes owns its own configuration, and `hermes config set` is
        its supported way to change it. Handing over a fragment of YAML instead would
        mean someone pasting it into a two-thousand-line file that is not ours.
        """
        port = self._launcher.service.port
        address = config.lan_address()
        enabled = bool(state.get("lan_access"))
        base = f"http://{address}:{port}/v1" if address else None
        api_key = str(state.get("api_key") or "")
        return {
            "lan_access": enabled,
            # Shown on this machine's own settings page, which only this machine can
            # open: the service refuses the web interface to everyone else.
            "api_key": api_key if enabled else "",
            "address": address or "",
            "base_url": base or "",
            # What a component pointed here would be given. Reported so the card can
            # say it before the button is pressed rather than after: "it will use
            # qwen2.5-7b" and "there is no model loaded yet" are different enough that
            # finding out afterwards is a surprise, and disabling the button instead
            # would block the one moment someone most wants to connect a tool -- while
            # setting the machine up, before any model is chosen.
            "model": self._loaded_model_id(port) or "",
            # Built from the same definition the button writes, so the two cannot
            # describe different endpoints again -- see components.hermes_provider.
            "commands": components.hermes_commands(base, api_key) if base and enabled else [],
            # Only ever about the rule this application adds, never about whether the
            # port can be reached -- nothing on this side can establish that. See
            # launcher/firewall.py for the measurements behind that.
            #
            # Whether the rule exists is deliberately absent: asking costs three and a
            # half seconds, measured, and this runs every time the Components tab is
            # drawn. It made the tab arrive empty and fill in late. The page asks for
            # it through firewall_state, once, when somebody opens the section that
            # shows it.
            #
            # The commands themselves are not sent either. They were, back when the
            # card printed them beside the buttons for the reader to check before
            # agreeing to an administrator prompt; the section no longer does, and
            # what Windows names in the prompt is the command itself. Three strings
            # built on every draw that nothing read.
            "firewall": {
                "supported": firewall.supported(),
                "linux_hint": "" if firewall.supported() else firewall.linux_hint(port),
            },
        }

    def firewall_state(self) -> dict[str, Any]:
        """Whether the rule this application adds is in place. Slow, so asked on demand."""
        return {"has_rule": firewall.has_rule(self._launcher.service.port)}

    def firewall_allow(self, temporary: bool = False) -> dict[str, Any]:
        """Add the rule, through the system's own administrator prompt.

        The only place this application asks for an administrator. Opening a port with
        no password on it to the network is a privileged act the user asked for, and
        the system prompt is the right thing to ask it with; nothing else here has
        changed.
        """
        port = self._launcher.service.port
        temporary = bool(temporary)
        ok, error = firewall.run_elevated(
            firewall.add_command(port, temporary=temporary), keep_open=temporary)
        # The temporary one is not looked for: it is deliberately under another name
        # and the window it opened is what says it is there.
        if temporary:
            return {"ok": ok, "error": error, "has_rule": False}
        # Checked, not assumed -- and checked whether the launch called itself a
        # success or not, because it is wrong in both directions. Start-Process
        # reports whether it started a process, not whether that process did
        # anything, which is how a command that was being mangled on its way in
        # reported success for a rule it never created. And a prompt this side
        # stopped waiting on may still have been answered afterwards. The firewall is
        # the only thing that knows, so it is the only thing asked.
        if firewall.has_rule(port):
            # Returned so the page can repaint from it. Asking again on the other
            # side would be the same three and a half seconds for an answer in hand.
            return {"ok": True, "error": "", "has_rule": True}
        if not ok:
            return {"ok": False, "error": error, "has_rule": False}
        return {"ok": False, "has_rule": False,
                "error": "Windows ran the command without reporting a problem, but "
                         "the rule is not there."}

    def firewall_remove(self) -> dict[str, Any]:
        port = self._launcher.service.port
        ok, error = firewall.run_elevated(firewall.remove_command(port), keep_open=False)
        if not ok:
            # Removing something that was not there is not a failure, and is the one
            # way the record above corrects itself: somebody deleted the rule by hand,
            # and this is where we find out.
            if not firewall.has_rule(port):
                return {"ok": True, "error": "", "has_rule": False}
            return {"ok": False, "error": error, "has_rule": True}
        if firewall.has_rule(port):
            return {"ok": False, "error": "The rule is still there.", "has_rule": True}
        return {"ok": True, "error": "", "has_rule": False}

    def open_component(self, component_id: str) -> dict[str, Any]:
        started, error, kind = components.open_component(str(component_id))
        return {"ok": started, "error": error, "kind": kind}

    def point_component_here(self, component_id: str) -> dict[str, Any]:
        """Point a component at this machine's model service.

        Only Hermes for now, and only because it takes an OpenAI-compatible endpoint --
        which this backend exposes whatever engine is loaded.

        Refused until a model is loaded. Writing the address alone looked harmless and
        was not: Hermes keeps a default model beside the endpoint, so an endpoint
        pointed here while its default still read upstage/solar-pro4:free -- Hermes's
        own, which this service does not serve -- described a working setup that could
        not answer a single message. There is also nothing to be gained by allowing it,
        since the button's offer is this machine's model and there is not one yet.
        """
        if str(component_id) != "hermes":
            return {"ok": False, "error": "That component has nothing to point here.",
                    "kind": components.FAILED}
        port = self._launcher.service.port
        model = self._loaded_model_id(port)
        if not model:
            log.info("did not point Hermes here: no model is loaded")
            return {"ok": False, "error": "Load a model first; there is nothing to "
                                          "point Hermes at yet.",
                    "kind": components.BLOCKED}
        refusal = self._tool_calling_refusal(port)
        if refusal:
            log.warning("did not point Hermes here: the service refuses tools: %s", refusal)
            return {"ok": False, "error": f"Hermes sends tools with every request, and "
                                          f"this service will not take them. {refusal}",
                    "kind": components.BLOCKED}
        ok, message, kind = components.point_hermes_here(config.openai_base_url(port), model)
        if not ok:
            log.warning("did not point Hermes here: %s", message.splitlines()[0])
        return {"ok": ok, "error": "" if ok else message,
                "detail": message if ok else "", "kind": kind}

    def _tool_calling_refusal(self, port: int) -> str:
        """The service's own reason a request carrying tools would be refused, or "".

        Asked rather than worked out. Whether tool calling works depends on the loaded
        engine, and for vLLM on a parser having been configured as well -- conditions
        the service already evaluates, and that this side would otherwise keep a second
        copy of, to drift from the first. Hermes sends tools on every request, so a
        Hermes pointed at a service that refuses them fails on its first message with
        an error the user reads there rather than here.

        Cheap because the check runs before any generation: measured at two
        milliseconds when the answer is no. When it is yes the reply is one token.
        """
        import json
        import urllib.error
        import urllib.request

        probe = {
            "model": "probe",
            "messages": [{"role": "user", "content": "x"}],
            "max_tokens": 1,
            "tools": [{"type": "function",
                       "function": {"name": "probe",
                                    "parameters": {"type": "object", "properties": {}}}}],
        }
        request = urllib.request.Request(
            f"{config.openai_base_url(port)}/chat/completions",
            data=json.dumps(probe).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=20):
                return ""
        except urllib.error.HTTPError as exc:
            try:
                detail = str(json.loads(exc.read().decode("utf-8")).get("detail") or "")
            except Exception:  # noqa: BLE001 - the status is the answer; the text is a bonus
                detail = ""
            # Only the refusal this asked about. Any other error means the request did
            # not get far enough to answer the question: a dead inference server
            # answers 500, and reporting that as "this service will not take tools"
            # sends someone to change engines over an engine that has crashed.
            if exc.code == 400 and "tool" in detail.lower():
                return detail
            log.info("tool-calling probe got HTTP %d: %s", exc.code, detail[:200])
            return ""
        except Exception:  # noqa: BLE001 - unreachable is not a refusal; let the write proceed
            return ""

    def _loaded_model_id(self, port: int) -> str | None:
        """What /v1/models reports, or None. Never raises: this is a convenience."""
        import json
        import urllib.request
        try:
            with urllib.request.urlopen(
                    f"{config.openai_base_url(port)}/models", timeout=5) as response:
                data = json.loads(response.read().decode("utf-8"))
        except Exception:  # noqa: BLE001 - no model name is a fine answer
            return None
        entries = data.get("data") or []
        return str(entries[0].get("id")) if entries and entries[0].get("id") else None

    def install_component(self, component_id: str) -> dict[str, Any]:
        started, error = components.start(str(component_id))
        return {"ok": started, "error": error}

    def comfyui_state(self, refresh: bool = False) -> dict[str, Any]:
        """The ComfyUI card: devices found, which are installed, what is running.

        refresh re-reads the hardware rather than the minute-old answer, for the
        card's own Rescan.
        """
        if refresh:
            comfyui.devices(refresh=True)
        return comfyui.describe()

    def comfyui_select(self, device_id: str) -> dict[str, Any]:
        ok, message, kind = components.select_comfyui(str(device_id))
        return {"ok": ok, "installing": message == "installing",
                "error": "" if ok else message, "kind": kind}

    def comfyui_remove(self, device_id: str) -> dict[str, Any]:
        """Remove the environment behind a ComfyUI card that is not in use."""
        device = comfyui.find_device(str(device_id))
        if device is None or not device.backend:
            return {"ok": False, "error": "That device is no longer on this computer."}
        try:
            return {"ok": True, "freed": comfyui.remove_env(device.backend)}
        except comfyui.Refused as exc:
            return {"ok": False, "error": str(exc)}
        except OSError as exc:
            log.exception("could not remove the %s environment", device.backend)
            return {"ok": False, "error": f"Could not remove it: {exc}. Close anything using it "
                                          "and try again."}

    def comfyui_open(self) -> None:
        self._launcher._open_url_async(comfyui.url())

    def component_progress(self) -> dict[str, Any] | None:
        """Polled by the page while an install runs.

        Returning the whole log every second is wasteful in principle and free in
        practice -- it is a few hundred lines over a local bridge -- and it means a
        page reopened mid-install shows the history rather than starting blank.
        """
        return components.current_job()


class Launcher:
    def __init__(self) -> None:
        self.service = service_manager.ServiceManager()
        self.window: Any = None
        self.settings_window: Any = None
        self.tray: Any = None
        self._quitting = threading.Event()
        # The question setup asks when a machine has two cards: set by answer_accelerator
        # from the page, waited on by _choose_accelerator on the setup thread.
        self._accel_asked = threading.Event()
        self._accel_answer: str | None = None
        # Set when preflight found something this machine cannot be talked out
        # of -- no supported GPU, most of all. Closing the window then means
        # exiting rather than hiding to the tray: there is nothing left for a
        # tray icon to manage, and one that does nothing is worse than none.
        self._unsupported = False
        # What the window is currently sized to, so a page asking for the size it is
        # already at costs nothing.
        self._window_size: tuple[int, int] | None = None
        # Which shape the interface is in, so a drag is remembered against the right
        # one. The packaged config.json decides how it starts; the page changes it.
        self._compact = self._starts_compact()
        # When we last asked for a size, and how much bigger the frame came back than
        # the content area. The window manager does not grant what is asked for -- it
        # adds its decorations and reports the result -- so the offset is learnt from
        # our own resizes and every later event is read through it. Without that, one
        # toggle's reported size fed into the next toggle's request and the window grew
        # by the decorations each time: measured 744 -> 796 -> 848.
        self._resize_asked_at = time.monotonic()
        self._decoration = (0, 0)
        self._maximized = False
        # A drag delivers an event per frame -- around thirty in two seconds, measured.
        # Writing state on each one rewrites the whole file thirty times for one
        # decision, so the write waits until the drag stops.
        self._resize_timer: threading.Timer | None = None

    # ---------------------------------------------------------------- window

    def _js(self, script: str) -> None:
        """Push a UI update, tolerating a window that is mid-navigation or gone."""
        if self.window is None:
            return
        with contextlib.suppress(Exception):
            self.window.evaluate_js(script)


    def set_window_size(self, size: tuple[int, int]) -> None:
        if self.window is None:
            return
        width, height = fit_to_screen(size)
        # Every page reports the width it needs when it mounts, so the size it is
        # already at is reported constantly. Acting on those made the log read like a
        # window resizing itself in a loop -- which is what it looked like to me when
        # someone was simply switching between two pages that want different widths.
        if self._window_size == (width, height):
            return
        self._window_size = (width, height)
        # Stamped before the call, so the event this is about to cause is recognised as
        # ours rather than mistaken for the user dragging the frame.
        self._resize_asked_at = time.monotonic()
        log.info("resizing the window to %dx%d", width, height)
        with contextlib.suppress(Exception):
            self.window.resize(width, height)

    def set_compact(self, compact: bool) -> None:
        """The interface hid or showed its chat panel; match the window to it."""
        self._compact = compact
        self.set_window_size(interface_size(compact))

    def _on_maximized(self) -> None:
        self._maximized = True

    def _on_restored(self) -> None:
        self._maximized = False

    def _on_resized(self, width: int, height: int) -> None:
        """Remember a size the user chose for the shape the window is in.

        Every resize arrives here, ours included, and the two numbers are not in the
        same units: resize() sets the content area and the event reports the frame
        around it -- 52 by 89 pixels of difference on GNOME. So what arrives just after
        we asked is the answer to our own request and gives us that offset; anything
        else is the user, read back through it.

        Not written here. A drag delivers an event per frame, so the write is deferred
        until they stop, and only the size they stopped at is kept.
        """
        if time.monotonic() - self._resize_asked_at < _OUR_RESIZE_WINDOW:
            if self._window_size is not None:
                self._decoration = (width - self._window_size[0], height - self._window_size[1])
            return
        if self._maximized:
            # A maximised window is the desktop's size, not a size anyone chose, and
            # restoring would otherwise leave that recorded as a preference.
            return

        content = (width - self._decoration[0], height - self._decoration[1])
        if content[0] < MIN_WINDOW_SIZE[0] or content[1] < MIN_WINDOW_SIZE[1]:
            return
        self._window_size = content
        if self._resize_timer is not None:
            self._resize_timer.cancel()
        self._resize_timer = threading.Timer(_DRAG_SETTLE_SECONDS, self._remember_size, (content,))
        self._resize_timer.daemon = True
        self._resize_timer.start()

    def _remember_size(self, content: tuple[int, int]) -> None:
        key = size_key(self._compact)
        if state.get(key) == list(content):
            return
        log.info("remembering the %s window at %dx%d",
                 "compact" if self._compact else "expanded", content[0], content[1])
        state.set(key, list(content))

    def reload_window(self, marker: str = "") -> None:
        """Load the interface again.

        `marker` is added to the address, for a reload that has to be seen as one: pywebview
        never reports the page loaded again when asked for the address it already shows
        (WebView2), after which evaluate_js refuses to run at all.
        """
        if self.window is None:
            return
        compact = self._starts_compact()
        # Asked for in the URL, because the page cannot tell a window from a browser
        # tab any other way -- and config.json, being per-deployment, describes both.
        url = config.interface_url(self.service.port, compact=compact)
        # Sized before the page loads rather than after, so the interface does not
        # appear at the setup window's size and then jump.
        self.set_window_size(interface_size(compact))
        # Always unique, so every reload is a different address as far as pywebview can
        # tell (the tray's Restart and Repair reload the same one).
        marker = marker or f"reload={int(time.time() * 1000)}"
        url += ("&" if "?" in url else "?") + marker
        log.info("loading %s", url)
        self.window.load_url(url)

    def _starts_compact(self) -> bool:
        """What the packaged config.json asks for. The interface may be toggled away
        from it later, which is what set_compact is for."""
        try:
            import json

            data = json.loads(config.frontend_config().read_text(encoding="utf-8"))
            return data.get("hideChatPanel") is True
        except (OSError, ValueError):
            return False

    def _inject_host_hook(self) -> None:
        """Re-injected on every page load, because navigation clears it."""
        self._js(HOST_HOOK)
        # The interface only: the window starts on the setup screen, a file, and is
        # navigated to the service once it answers -- see RELOAD_KEYS.
        with contextlib.suppress(Exception):
            url = self.window.get_current_url() if self.window is not None else ""
            if str(url or "").startswith(("http://", "https://")):
                self._js(RELOAD_KEYS)

    def show_window(self) -> None:
        if self.window is None:
            return
        with contextlib.suppress(Exception):
            self.window.show()
        with contextlib.suppress(Exception):
            # Closing the window hides it and minimising leaves it minimised; a
            # request to come forward has to undo either.
            self.window.restore()

    def open_in_browser(self) -> None:
        """The full interface, in the system browser.

        No marker needed: only ?ui=compact collapses the view, and only the desktop
        window ever asks for that. A browser gets the full interface by default, which
        is the only thing that makes sense in a browser tab.
        """
        self._open_url_async(config.service_url(self.service.port))

    def _open_url_async(self, url: str) -> None:
        """Opening a URL can block for as long as the desktop's opener feels like
        taking, and every caller here is a thread that must not be held up: a tray
        menu item, or the page's own JavaScript bridge."""
        def work() -> None:
            if browser.open_url(url):
                return
            # Silently doing nothing is the failure this replaces. Even when no
            # browser can be reached the address is still useful: the service is
            # running and anything on the machine can talk to it.
            self._notify(
                "No browser could be opened",
                f"The interface is running at\n\n  {url}\n\n"
                "Open that address in a browser to use it.",
            )

        threading.Thread(target=work, name="open-url", daemon=True).start()

    def open_settings(self) -> None:
        """Open the settings window, or raise the one already open.

        The reference has to be cleared when the window closes. Calling show() on a
        closed pywebview window does not raise -- it quietly does nothing -- so
        relying on an exception to detect it meant settings could be opened exactly
        once per session.
        """
        import webview

        if self.settings_window is not None:
            log.info("settings window already open; raising it")
            with contextlib.suppress(Exception):
                self.settings_window.show()
                self.settings_window.restore()
            return

        log.info("opening the settings window")
        window = webview.create_window(
            f"{config.APP_TITLE} — Settings",
            str(UI_DIR / "settings.html"),
            js_api=SettingsApi(self),
            width=720,
            height=820,
            min_size=(600, 560),
        )
        self.settings_window = window

        def _forget() -> None:
            log.info("settings window closed")
            self.settings_window = None

        window.events.closed += _forget

        def _paint() -> None:
            with contextlib.suppress(Exception):
                window.evaluate_js(
                    f"window.setBrandBackground({_js_string(brand.page_background())})"
                )
            # The settings page rebuilds itself from the bridge on load, so reloading it
            # is safe -- and is how someone gets it to look again after a change made
            # elsewhere.
            with contextlib.suppress(Exception):
                window.evaluate_js(RELOAD_KEYS)

        window.events.loaded += _paint

    def _on_closing(self) -> bool:
        """Hide instead of exiting.

        A training run can last hours. Closing the window is how people put an
        application away, not how they abandon a job, so only Quit stops the service.
        """
        if self._quitting.is_set() or self._unsupported:
            return True
        if self.window is not None:
            self.window.hide()
        return False

    def _set_step(self, name: str, fraction: float | None, detail: str, elapsed: int) -> None:
        value = "null" if fraction is None else f"{fraction:.4f}"
        self._js(
            f"window.setProgress({_js_string(name)}, {value}, {_js_string(detail)}, {elapsed})"
        )

    def _show_progress_page(self, heading: str, detail: str = "") -> None:
        """Put the window in front showing the setup page, ready to be driven.

        The same surface first-run uses. A service action that takes a minute or two
        with nothing on screen is indistinguishable from one that did nothing, which is
        exactly how "Start backend" and "Restart backend" behaved: the work happened
        and no one could tell.
        """
        self.set_window_size(SETUP_SIZE)
        with contextlib.suppress(Exception):
            self.window.load_url(str(UI_DIR / "progress.html"))
        self.show_window()
        time.sleep(1.0)  # the page has to load before anything can be pushed into it
        self._js(f"window.setBrandBackground({_js_string(brand.page_background())})")
        self._js(f"window.setMark({_js_string(_mark_data_uri())})")
        self._set_step(heading, None, detail, 0)

    def open_window(self) -> None:
        """Show the window, and make sure there is something behind it.

        Opening used to only raise the window, which is fine while the backend happens
        to be up and shows an unreachable interface when it is not. Since nothing in
        the tray starts the backend any more, opening has to: all or nothing, and this
        is the "all".
        """
        self.show_window()
        if self.service.status() == "ours":
            return
        log.info("opening the window with no backend running; starting it")
        self.begin_service_action("start")

    def begin_service_action(self, kind: str) -> None:
        """Start, stop or restart the backend, with the window showing what happens."""
        threading.Thread(target=self._service_action, args=(kind,),
                         name=f"service-{kind}", daemon=True).start()

    def _service_action(self, kind: str) -> None:
        headings = {
            "start": ("Starting the service", "loading the GPU runtime"),
            "restart": ("Restarting the service", "loading the GPU runtime"),
            "stop": ("Stopping the service", ""),
        }
        heading, detail = headings[kind]
        log.info("tray: %s backend", kind)
        try:
            self._show_progress_page(heading, detail)
            if kind == "stop":
                self.service.unwatch()
                self.service.stop()
                self._set_step("The service is stopped", 1.0,
                               "Start it again from the tray when you need it", 0)
                return

            action = self.service.start if kind == "start" else self.service.restart
            action(on_wait=lambda seconds: self._set_step(heading, None, detail, seconds))
            self.service.watch(self._service_lost, on_restarted=self._service_restarted)
            self.reload_window()
        except Exception as exc:
            log.exception("tray: %s failed", kind)
            self._js(f"window.showError({_js_string(str(exc))})")

    def begin_switch(self, accel_id: str) -> None:
        """Move the service to the other card, in the window."""
        log.info("switch to %s requested", accel_id)
        if self.settings_window is not None:
            with contextlib.suppress(Exception):
                self.settings_window.destroy()
            self.settings_window = None
        threading.Thread(target=self._switch, args=(accel_id,), name="switch",
                         daemon=True).start()

    def _notify(self, title: str, message: str) -> None:
        """Say something that needs no answer. The platform's own dialog has only OK and Cancel,
        and either one dismisses it."""
        with contextlib.suppress(Exception):
            import webview

            webview.windows[0].create_confirmation_dialog(title, message)

    def _switch(self, target: str) -> None:
        """Switch to a card whose environment is built, or build it first, then start again.

        Nothing is removed. A card that is built takes seconds; one that is not is built beside
        the one in use, and if that does not finish the one in use is put back as it was and the
        service starts on it again -- the earlier version removed the working environment first
        and could leave a machine with none.
        """
        build = None
        label = accel.LABELS.get(target, target)
        try:
            self.service.unwatch()
            self.service.stop()

            self.set_window_size(SETUP_SIZE)
            self.window.load_url(str(UI_DIR / "progress.html"))
            self.show_window()
            time.sleep(1.0)
            self._js(f"window.setBrandBackground({_js_string(brand.page_background())})")
            self._js(f"window.setMark({_js_string(_mark_data_uri())})")

            if environments.is_installed(target):
                self._set_step(f"Switching to {label}", None, "already installed, nothing to download", 0)
                environments.activate(target)
                if provision.environment_is_stale():
                    # Built by an earlier version: bring it up to this one's packages, which
                    # setup_env does by installing only what differs.
                    reach = connectivity.check()
                    if reach.ok:
                        self._set_step("Updating the environment", None,
                                       "this version changed its packages", 0)
                        provision.run(
                            on_phase=lambda key, _l: self._js(f"window.setPhase({_js_string(key)})"),
                            on_progress=self._report_progress,
                            on_phases=self._publish_phases,
                        )
                    else:
                        log.warning("switch: cannot reach %s; keeping the packages as they are",
                                    ", ".join(host[0] for host in reach.unreachable))
            else:
                # Before anything is moved: a machine with no connection is told so, and what it
                # has stays as it is.
                self._set_step("Checking the internet connection", None, "", 0)
                reach = connectivity.check()
                if not reach.ok:
                    raise RuntimeError("\n".join(connectivity.explain(reach)[:2]))
                build = environments.begin_build(target)
                accel.remember(target)
                provision.run(
                    on_phase=lambda key, _l: self._js(f"window.setPhase({_js_string(key)})"),
                    on_progress=self._report_progress,
                    on_phases=self._publish_phases,
                )
                environments.drop_strata()
                build = None

            self.service.start(on_wait=lambda seconds: self._set_step(
                "Starting the service", None, "loading the GPU runtime", seconds))
            self.service.watch(self._service_lost, on_restarted=self._service_restarted)
            self.reload_window()
            log.info("switch to %s: finished", target)
        except Exception as exc:
            log.exception("switch to %s failed", target)
            if build is not None:
                environments.abort_build(build)
            # Back on what was working, if there was one.
            reason = str(exc).strip().splitlines()[0] if str(exc).strip() else "it did not finish"
            try:
                self.service.start()
                self.service.watch(self._service_lost, on_restarted=self._service_restarted)
                self.reload_window()
            except Exception:
                log.exception("switch: could not start the service again")
                self._present_failure(
                    f"Switching to {label} did not finish", reason, str(exc), can_open_log=True)
                return
            self._notify(f"Could not switch to {label}",
                         f"{reason}\n\nThe previous setup was put back and is running.")

    def begin_repair(self) -> None:
        """Stop the service, clear the environment, and set up again in the window."""
        log.info("repair requested")
        if self.settings_window is not None:
            with contextlib.suppress(Exception):
                self.settings_window.destroy()
            self.settings_window = None

        threading.Thread(target=self._repair, name="repair", daemon=True).start()

    def _repair(self) -> None:
        try:
            self.service.unwatch()
            self.service.stop()

            self.set_window_size(SETUP_SIZE)
            self.window.load_url(str(UI_DIR / "progress.html"))
            self.show_window()
            # The page has to finish loading before anything can be pushed into it.
            time.sleep(1.0)
            self._js(f"window.setBrandBackground({_js_string(brand.page_background())})")
            self._js(f"window.setMark({_js_string(_mark_data_uri())})")
            self._set_step("Removing the current environment", None, "", 0)

            # What the user chose, as opposed to what setup derived. Clearing the state
            # file resets it all, and a user on port 8572 came back to a UI that asked
            # the default port while the service ran there, with LAN access and the API
            # key gone too. Written back once the environment is rebuilt.
            kept = {key: state.get(key) for key in REPAIR_KEEPS}
            # The build too, and for a reason of its own: provisioning reads it, so it
            # has to be back in place before that runs rather than restored after, as
            # the rest are. Lost here, a machine with two cards would be asked again --
            # or, unattended, quietly handed the other one.
            kept_accel = accel.stored_choice()

            result = maintenance.provisioning_output()
            log.info("repair: %s", result.summary())
            if not result.ok:
                raise RuntimeError(
                    "Could not remove " + ", ".join(result.failed) +
                    ". Something is still using it -- choose Quit from the tray icon, open AI Scaler "
                    "Toolkit again and retry."
                )

            if kept_accel:
                accel.remember(kept_accel)
            provision.run(
                on_phase=lambda key, _label: self._js(f"window.setPhase({_js_string(key)})"),
                on_progress=self._report_progress,
                on_phases=self._publish_phases,
                choose_accel=self._choose_accelerator,
            )
            _restore_user_settings(kept)
            self.service.start(on_wait=lambda seconds: self._set_step(
                "Starting the service", None, "loading the GPU runtime", seconds))
            self.service.watch(self._service_lost, on_restarted=self._service_restarted)
            self.reload_window()
            log.info("repair: finished")
        except Exception as exc:
            log.exception("repair failed")
            self._present_bootstrap_failure(exc, setting_up=True)

    def _service_restarted(self, detail: str, attempt: int, limit: int) -> None:
        """The backend died and was started again; say so, because its state is gone."""
        message = (
            f"The backend service stopped ({detail}) and was started again "
            f"(automatic restart {attempt} of {limit}).\n\n"
            "A model that was loaded has to be loaded again. "
            f"What it printed before stopping is kept in {config.log_dir() / service_manager.CRASH_LOG}."
        )
        log.warning("service restarted: %s", message.replace("\n", " "))
        # A banner in the page, not alert(): on Linux WebKitGTK shows alert() as a modal
        # dialog, and with one open Quit never finished -- the launcher stayed alive and
        # kept the service.
        #
        # Pushed once the new page reports loaded: pywebview refuses to run a script while it
        # is loading, and one sent right after load_url would run in the page being replaced.
        script = (
            "var b=document.createElement('div');"
            "b.style.cssText='position:fixed;top:0;left:0;right:0;z-index:2147483647;"
            "padding:10px 14px;background:#fff3cd;color:#664d03;font:13px sans-serif;"
            "white-space:pre-wrap;cursor:pointer;border-bottom:1px solid #ffecb5';"
            f"b.textContent={_js_string(message + chr(10) + chr(10) + 'Click to dismiss.')};"
            "b.onclick=function(){b.remove()};document.body.appendChild(b);"
        )
        window = self.window
        if window is None:
            return
        self.reload_window(marker=f"restarted={attempt}")

        def show() -> None:
            try:
                if not window.events.loaded.wait(60):
                    log.warning("the page did not finish loading; no restart notice")
                    return
                window.evaluate_js(script + "true")
                log.info("shown the restart notice in the window")
            except Exception:
                log.exception("could not show the restart notice")

        threading.Thread(target=show, name="restart-notice", daemon=True).start()

    def _service_lost(self, detail: str) -> None:
        """The backend went away after it had started and could not be kept up.

        It was started again automatically up to service_manager.MAX_AUTO_RESTARTS
        times (see ServiceManager.watch); reaching here means that did not hold, so
        it is said plainly. The log keeps whatever it printed on the way out.
        """
        log.warning("service lost: %s", detail)
        message = (
            f"The backend service stopped ({detail}).\n\n"
            "Close this window, then choose Open window from the tray icon to start "
            "it again. "
            f"What it printed before stopping is in {config.log_dir() / 'service.log'}."
        )
        crashed = config.log_dir() / service_manager.CRASH_LOG
        if crashed.is_file():
            # service.log is rewritten by every start; the first crash's output is here.
            message += f"\n\nWhat the one before it printed is in {crashed}."
        # showError belongs to the launcher's own page. Called while the interface is
        # showing -- the usual case -- it is not defined there, and this said nothing:
        # the window just stopped working, which is what F-0092 reported.
        window = self.window
        if window is None:
            return
        with contextlib.suppress(Exception):
            window.load_url(str(UI_DIR / "progress.html"))
            window.events.loaded.wait(15)
        self._js(f"window.showStopped({_js_string(message)})")

    def _publish_phases(self, phases) -> None:
        """Send the step list once, with the steps this machine will skip left out.

        A phase that never runs would otherwise sit uncoloured in the middle of the
        row for the whole install, which reads as something broken rather than as a
        check that does not apply to this hardware.
        """
        items = [{"key": phase.key, "label": phase.label} for phase in phases]
        log.info("bootstrap: %d steps apply here (%s)", len(items),
                 ", ".join(item["key"] for item in items))
        self._js(f"window.setPhases({_js_json(items)})")
        self._js(f"window.setEstimate({_js_string(config.SETUP_TIME_ESTIMATE)})")

    def _report_progress(self, update: progress.Progress) -> None:
        self._set_step(update.label, update.fraction, update.detail, update.elapsed)

    # ------------------------------------------------------------- first run

    def _install_missing(self, report: preflight.Report) -> tuple[preflight.Report, list[str]]:
        """Install the prerequisites setup itself needs, then check again.

        These are ours to fix: without them setup cannot run at all, and telling
        someone to go and install a C++ runtime before they can use the thing they
        just downloaded is not an installation experience. Optional third-party tools
        are the opposite case and are only ever shown, never installed.
        """
        fixable = [c for c in report.blocking if remedy.can_fix(c.fixer)]
        unfixable = [c for c in report.blocking if not remedy.can_fix(c.fixer)]
        if not fixable:
            return report, []

        if unfixable:
            # No point spending minutes on downloads when something else will stop us
            # anyway.
            log.info("not attempting repairs: %s cannot be fixed from here",
                     ", ".join(c.label for c in unfixable))
            return report, []

        # Returned beside the report so a failure can say the install was tried and did
        # not work, instead of only naming what is missing.
        attempted: list[str] = []
        for check in fixable:
            log.info("installing missing prerequisite: %s", check.label)
            self._set_step(f"Installing {check.label}", None, "one-time, needed by setup", 0)
            attempted.append(check.label)
            if not remedy.apply(check.fixer):
                log.warning("could not install %s", check.label)

        log.info("re-running preflight after the repairs")
        return preflight.run(), attempted

    def _report_blocking(self, report: preflight.Report, attempted: list[str]) -> None:
        lines = []
        if attempted:
            # Said first: someone who sees only "WebView2 is missing" does not know the
            # installer already tried, and would try the same thing again.
            lines.append("Setup tried to install " + ", ".join(attempted) +
                         " and it did not work. Check the internet connection and open "
                         "AI Scaler Toolkit again, or install it yourself:")
        else:
            lines.append("Setup cannot go on until this is dealt with:")
        lines.append("")
        for check in report.blocking:
            lines.append(f"  - {check.label}: {check.detail}")
            if check.remedy:
                lines.append(f"      {check.remedy}")

        # Whatever is still blocking after the repairs is the end of the road, so the
        # window offers a way to close and closing exits. This used to depend on whether
        # a fixer existed, which left a failed WebView2 install with an error and no
        # button; the window vanishing by itself would be indistinguishable from a crash,
        # which is the failure this whole screen exists to avoid.
        self._present_failure("This machine is missing something setup needs",
                              "\n".join(lines), can_open_log=True)

    def _present_failure(self, title: str, message: str, log_text: str = "",
                         can_open_log: bool = False) -> None:
        """Say that this cannot go on, in words, and make closing the window exit.

        Exit, not hide: after a failed setup there is no service for the tray to keep,
        and a window that hides itself to the tray looks like one that is still at it.
        """
        self._unsupported = True
        self._js("window.showFailure(" + ", ".join((
            _js_string(title), _js_string(message), _js_string(log_text),
            "true" if can_open_log else "false")) + ")")

    def _present_bootstrap_failure(self, exc: Exception, setting_up: bool) -> None:
        """Route a failure to the words that fit it.

        The exception's text is the log's tail, which is the right thing to keep and
        the wrong thing to lead with: a lost connection read as a GitHub URL and
        "Request failed after 3 retries".
        """
        text = str(exc)
        first, _, rest = text.partition("\n")
        detail = rest.strip() or first
        if setting_up and provision.looks_like_network_failure(text):
            self._present_failure(
                "Setup could not download what it needs",
                "The internet connection dropped, or a firewall or proxy blocked a "
                "download. Nothing finished is lost: the next start carries on from "
                "where this one stopped. Check the connection, then open AI Scaler "
                "Toolkit again.",
                detail, can_open_log=True)
        elif setting_up:
            self._present_failure(
                "Setup did not finish",
                "What it printed last is below, and all of it is in the setup log. "
                "The next start carries on from where this one stopped.",
                detail, can_open_log=True)
        else:
            self._present_failure("AI Scaler Toolkit could not start", first,
                                  rest.strip())

    def _choose_accelerator(self, options: list[accel.Option]) -> str | None:
        """Ask which card to build for, and wait for the page to say.

        Only reached when two builds each have a real card and nothing was chosen before
        -- see accel.settle. Waits in short turns so quitting is never stuck behind it;
        None means nobody answered, and settle falls back to the first option.
        """
        self._accel_answer = None
        self._accel_asked.clear()
        self._set_step("Choosing a graphics card", None, "waiting for your choice", 0)
        items = [{"accel": o.accel, "label": o.label, "card": o.card,
                  "download_gb": accel.DOWNLOAD_GB[o.accel]} for o in options]
        log.info("asking which of %s to set up", ", ".join(i["accel"] for i in items))
        self._js(f"window.askAccelerator({_js_json(items)})")
        while not self._accel_asked.wait(0.5):
            if self._quitting.is_set():
                return None
        return self._accel_answer

    def answer_accelerator(self, accel_id: str) -> None:
        log.info("accelerator chosen: %s", accel_id)
        self._accel_answer = accel_id
        self._accel_asked.set()

    def _choose_port(self, requested: int, suggested: int) -> int:
        """Ask rather than move quietly.

        Silently taking a different port leaves someone with a working application on
        an address they never chose, and a stale one written into their configuration.

        The dialog is the platform's own, and on Windows that means OK and Cancel, not
        Yes and No. So the text names what OK does instead of asking a question the
        buttons cannot answer -- "Use 8572 instead?" above a Cancel button reads as a
        question with the wrong answers.
        """
        import webview

        accepted = webview.windows[0].create_confirmation_dialog(
            f"Port {requested} is in use",
            f"Another program is already using port {requested}.\n\n"
            f"OK: start on port {suggested} instead.\n"
            f"Cancel: stop, so you can free port {requested} first.",
        )
        if accepted:
            return suggested
        # Declining is a decision, not a failure to resolve. Returning the busy port
        # would surface as "port N is also in use", which reads as a contradiction of
        # what the user just chose.
        raise RuntimeError(
            f"Setup stopped because port {requested} is in use. Close whatever is "
            f"using it and start this application again, or accept port {suggested} "
            "when asked."
        )

    def bootstrap(self) -> None:
        """Everything between launch and a usable window. Runs off the main thread."""
        try:
            self._js(f"window.setBrandBackground({_js_string(brand.page_background())})")
            self._js(f"window.setMark({_js_string(_mark_data_uri())})")

            log.info("bootstrap: preflight")
            report = preflight.run()
            if not report.ok:
                report, attempted = self._install_missing(report)
            else:
                attempted = []
            if not report.ok:
                self._report_blocking(report, attempted)
                return

            provisioned = provision.is_provisioned()
            log.info("bootstrap: already provisioned = %s", provisioned)
            started_at = time.monotonic()

            if provisioned and provision.environment_is_stale():
                self._update_environment()

            if not provisioned:
                # Before anything is downloaded, and before setup counts as started:
                # a machine with no connection is told so in a sentence and closes,
                # rather than failing eight seconds in with uv's log on screen.
                self._set_step("Checking the internet connection", None, "", 0)
                reach = connectivity.check()
                if not reach.ok:
                    self._present_failure(*connectivity.explain(reach))
                    return

                # A previous attempt that started and never finished. Nothing is lost
                # -- setup_env installs only what is missing, so the finished parts go
                # past in seconds -- but silence about it is what makes a resumed run
                # look like the whole thing starting over on an application the user
                # thought was installed.
                resuming = state.get("setup_started")
                state.set("setup_started", True)
                if resuming:
                    log.info("bootstrap: the previous setup did not finish; resuming")
                    self._set_step("Resuming setup", None,
                                   "picking up where the last attempt stopped", 0)

                # The step list is published by provisioning itself, once it knows the
                # accelerator -- see _publish_phases.
                log.info("bootstrap: resolving the service port")
                port = service_manager.resolve_first_run_port(self._choose_port)
                state.set("service_port", port)
                env_file.ensure(port)
                if port != config.DEFAULT_SERVICE_PORT:
                    # The frontend's address is baked in at packaging time, so a
                    # non-default port has to be written there too or the UI loads and
                    # then cannot reach the backend.
                    log.info("bootstrap: rewriting the frontend config for port %s", port)
                    service_manager.set_port(port)

                log.info("bootstrap: handing over to provisioning")
                provision.run(
                    on_phase=lambda key, _label: self._js(f"window.setPhase({_js_string(key)})"),
                    on_progress=self._report_progress,
                    on_phases=self._publish_phases,
                    choose_accel=self._choose_accelerator,
                )

            if self._quitting.is_set():
                # Quit landed while setup was running. It has been cancelled; starting
                # a service now would leave one behind with nothing to manage it.
                log.info("bootstrap: quitting, so not starting the service")
                return

            # A service that outlived the launcher is normally adopted. Not after an
            # upgrade: the payload was replaced under it, which is the directory it
            # was started in and the code it is running. Its working directory no
            # longer exists, so every relative path it touches fails with
            #
            #   FileNotFoundError: [Errno 2] No such file or directory
            #
            # while /health goes on answering "healthy" -- a backend that reports
            # itself fine and cannot load a model. Replacing it is also simply
            # correct: an upgrade should leave the new backend running, not the old.
            # By version as well: the payload counts as refreshed only in the first
            # run after an upgrade, and a run that ends before getting here -- closed
            # during startup, or closed by the next installer -- left the following
            # one adopting the old backend. The version it was started by does not
            # forget.
            started_by = state.get("service_version")
            if ((config.payload_was_refreshed() or started_by != config.app_version())
                    and self.service.status() == "ours"):
                log.info("the running service was started by %s (this is %s)%s; "
                         "restarting it on the new one", started_by or "an older launcher",
                         config.app_version(),
                         ", and the payload was replaced under it"
                         if config.payload_was_refreshed() else "")
                self._set_step("Restarting the service", None,
                               "the update replaced it", 0)
                with contextlib.suppress(Exception):
                    self.service.stop()

            log.info("bootstrap: starting the service")
            self._js(f"window.setPhase({_js_string('done')})")
            self._set_step("Starting the service", None, "loading the GPU runtime", 0)
            self.service.start(
                on_wait=lambda seconds: self._set_step(
                    "Starting the service", None, "loading the GPU runtime", seconds
                )
            )

            self.service.watch(self._service_lost, on_restarted=self._service_restarted)

            # The starter model, before the interface, so the first time the window
            # opens there is something in the list to load. Once per machine, and it
            # never keeps the window closed -- see starter_model.py. Guarded anyway:
            # this is a convenience, and nothing about it is worth failing startup for.
            try:
                note = starter_model.fetch(
                    self.service.port,
                    lambda detail, fraction, elapsed: self._set_step(
                        "Downloading a starter model", fraction, detail, elapsed),
                    cancelled=self._quitting,
                )
            except Exception:
                log.exception("the starter model step failed; carrying on without it")
                note = None
            if self._quitting.is_set():
                # The windows are gone, so there is nothing left to load or announce.
                return
            if note:
                self._set_step("Starter model", None, note, 0)
                time.sleep(DONE_PAUSE_SECONDS * 2)

            if provisioned:
                # Not a first run: there is nothing to celebrate and nobody waiting,
                # so go straight to the interface.
                log.info("bootstrap: loading the interface")
                self.reload_window()
            else:
                # Say it finished, then go. Swapping the page silently after a
                # nine-minute wait reads as one more thing happening rather than as
                # done; making the user click reads as a chore.
                total = int(time.monotonic() - started_at)
                minutes, seconds = divmod(total, 60)
                spent = f"{minutes}m {seconds:02d}s" if minutes else f"{seconds}s"
                accelerator = state.get("accelerator") or "your CPU"
                state.set("last_setup", f"{spent} ({accelerator})")
                state.set("setup_started", False)
                log.info("bootstrap: setup finished in %s", spent)
                self._js("window.showDone(" + _js_string(f"Ready in {spent}, using {accelerator}.") + ")")
                time.sleep(DONE_PAUSE_SECONDS)
                self.reload_window()
            log.info("bootstrap: done")

        except provision.Cancelled:
            # Quit landed mid-setup. Nothing is wrong and there is nothing on screen
            # left to tell.
            log.info("bootstrap: setup was cancelled by quitting")
        except Exception as exc:
            log.exception("bootstrap failed")
            self._present_bootstrap_failure(exc, setting_up=not provision.is_provisioned())

    def _update_environment(self) -> None:
        """Bring an installed environment up to the dependencies this version ships.

        Offline, the update waits: the environment that is there still runs, and a
        machine that cannot reach PyPI must not lose an application it already had.
        The fingerprint is only recorded by a setup that finishes, so the next start
        with a connection tries again.
        """
        log.info("bootstrap: the environment was set up for other dependencies; updating it")
        self._set_step("Checking the internet connection", None, "", 0)
        reach = connectivity.check()
        if not reach.ok:
            log.warning("bootstrap: cannot reach %s; starting on the existing environment",
                        ", ".join(host[0] for host in reach.unreachable))
            return
        # The service runs from that environment. On Windows its files are open, and
        # uv cannot replace them under it.
        if self.service.status() == "ours":
            self._set_step("Stopping the service", None, "to update its packages", 0)
            with contextlib.suppress(Exception):
                self.service.stop()
        self._set_step("Updating the environment", None, "this version changed its packages", 0)
        provision.run(
            on_phase=lambda key, _label: self._js(f"window.setPhase({_js_string(key)})"),
            on_progress=self._report_progress,
            on_phases=self._publish_phases,
            choose_accel=self._choose_accelerator,
        )

    # ------------------------------------------------------------------ tray

    def build_tray(self) -> Any:
        # pystray tries appindicator, then gtk, then xorg, and takes the first that
        # imports. The last one is the problem: on a Wayland session -- the default on
        # Ubuntu since 22.04 -- it imports fine and then draws a window nobody sees, so
        # a missing typelib turns into a tray icon that is simply absent with nothing
        # in the log. Naming the backend when the typelib is there makes that case
        # raise instead, and the caller logs it. AppRun installs the typelib when it
        # can; this covers the machines where it could not.
        if not config.IS_WINDOWS and _has_appindicator_typelib():
            os.environ.setdefault("PYSTRAY_BACKEND", "appindicator")

        import pystray
        from PIL import Image

        icon_file = _icon_path()
        image = Image.open(icon_file) if icon_file else Image.new("RGB", (64, 64), (47, 111, 237))

        # Four items, and none of them mention the backend.
        #
        # This menu used to be a service console: a status line plus Start, Stop and
        # Restart. All of it exposed an implementation detail as something to manage,
        # and every one of those items cost a bug -- a status line that froze, a Start
        # offered while it was already running, a Stop that silently failed on a
        # service this launcher had adopted rather than spawned.
        #
        # The rule is now all or nothing: opening the window makes sure the backend is
        # up, and Quit takes everything down. There is no in-between state for anyone
        # to manage, so there is nothing to put in a menu.
        #
        # Checking for updates went to the settings page. It belongs where someone
        # goes to look for it, not behind a right-click.
        menu = pystray.Menu(
            pystray.MenuItem("Open window", self._menu_action(self.open_window, "open"),
                             default=True),
            pystray.MenuItem("Open full interface in browser",
                             self._menu_action(self.open_in_browser, "browser")),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Settings", self._menu_action(self.open_settings, "settings")),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Quit", self._menu_action(self.quit, "quit")),
        )
        return pystray.Icon(config.APP_ID, image, config.APP_TITLE, menu)

    def _menu_action(self, action: Any, name: str) -> Any:
        """Run a menu item on a worker, never on the thread that serves the UI.

        On Linux the tray is attached to the window's GTK main loop (see run_detached
        below), so a menu callback runs on the very thread pywebview needs in order to
        do anything -- and two of these items are nothing but pywebview calls.

        Both failures are silent. create_window does its work only when it is called
        from somewhere other than the main thread:

            if threading.current_thread().name != 'MainThread' and guilib:
                ...
                guilib.create_window(window)
            return window

        so Settings appended a window to a list, returned it, logged "opening the
        settings window", and showed nothing, forever. create_confirmation_dialog is
        the other shape of the same problem: it queues work on the main loop and waits
        for the answer, which on the main loop is a deadlock -- reached only by
        quitting with a model loaded, which is why it went unnoticed.

        Windows already ran these on pystray's own thread; a worker changes nothing
        there, and one rule for both platforms is easier to keep right than two.
        """
        def start() -> None:
            threading.Thread(target=self._run_menu_action, args=(action, name),
                             name=f"tray-{name}", daemon=True).start()
        return start

    def _run_menu_action(self, action: Any, name: str) -> None:
        try:
            action()
        except Exception:
            log.exception("tray: %s failed", name)

    def _guard(self, action: Any) -> None:
        try:
            action()
        except Exception as exc:
            self._js(f"window.showError({_js_string(str(exc))})")

    def _notify(self, title: str, message: str, wait: bool = False) -> None:
        """Say it in a dialog the reader has to dismiss.

        `wait` holds the caller until the dialog is dismissed, for a process that is
        about to exit: a daemon thread's message box dies with it, unseen.

        This was a tray balloon, and a balloon is not an answer: Windows suppresses
        them under focus assist, per-application notification settings, and during
        full-screen use, so "Check for updates" was reported as doing nothing at all.
        A message box cannot be silently swallowed, and an update check is a thing
        someone asked for and is waiting on -- interrupting them is the point.
        """
        log.info("notification: %s -- %s", title, message)
        if sys.platform != "win32":
            # Not tray.notify(). pystray's AppIndicator backend -- the one build_tray
            # now asks for by name -- implements no _notify, so the base class raises
            # NotImplementedError and the suppress around it threw the message away.
            # Every call here was silently doing nothing, which is the fault the
            # caller of this exists to report.
            #
            # The same cascade AppRun uses before Python is available, for the same
            # reason: what a desktop has to show a message with varies, and stderr
            # reaches nobody when the application was started from an icon.
            body = f"{title}\n\n{message}"
            for command in (["zenity", "--info", "--no-wrap", f"--title={config.APP_TITLE}",
                             f"--text={body}"],
                            ["kdialog", "--title", config.APP_TITLE, "--msgbox", body],
                            ["notify-send", title, message]):
                if shutil.which(command[0]) is None:
                    continue
                with contextlib.suppress(OSError):
                    # Detached: zenity and kdialog stay up until dismissed, and this is
                    # called from a worker that has other things to do.
                    subprocess.Popen(command, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL, start_new_session=True)
                    return
            log.warning("no way to show a notification on this desktop")
            return

        import ctypes

        MB_OK, MB_ICONINFORMATION, MB_SETFOREGROUND, MB_TOPMOST = 0x0, 0x40, 0x10000, 0x40000

        def show() -> None:
            with contextlib.suppress(Exception):
                ctypes.windll.user32.MessageBoxW(
                    None, message, f"{config.APP_TITLE} — {title}",
                    MB_OK | MB_ICONINFORMATION | MB_SETFOREGROUND | MB_TOPMOST,
                )

        # On its own thread. A message box blocks the thread that raised it, and these
        # are raised from menu callbacks, which pystray runs on the thread that also
        # serves the tray icon -- so a dialog left on screen made the whole tray
        # unresponsive, with no menu until someone found the dialog and dismissed it.
        if wait:
            show()
            return
        threading.Thread(target=show, name="notify", daemon=True).start()

    # ------------------------------------------------------------------ exit

    def quit(self) -> None:
        """The only path that stops the service. Quit means quit.

        There used to be a second question here, asked whenever a model was loaded or
        a training run was going, on the grounds that the service serves other
        applications too. It is gone. A model is loaded almost all of the time this is
        running, so the dialog was not the rare warning it was designed as -- it stood
        between the user and the one button whose meaning is not in doubt.

        The install below still asks, and it is a different thing: not "are you sure",
        but a warning that stopping now leaves something broken on disk. An install
        interrupted partway left a third-party tool with a virtual environment and no
        packages in it, reporting itself as present. Its installer is a child of this
        process reading from a pipe we own, so this process going away is enough to
        abort it mid-write.

        Closing the settings window is safe; the install runs here, not there. Quitting
        is what takes it down, so quitting is what asks.
        """
        job = components.current_job()
        if job and job["running"] and not self._confirm_quit_during_install(job["id"]):
            log.info("quit cancelled: %s is still installing", job["id"])
            return
        self._quitting.set()
        # From here on a launch must not be told "already running, I will come
        # forward": this copy is on its way out and will not come forward, so the
        # click did nothing and the user had to click a second time.
        with contextlib.suppress(Exception):
            single_instance.begin_quitting()

        # Everything visible goes now, and the service is stopped afterwards in
        # shutdown(), once the window loop has ended. Stopping first meant up to
        # fifteen seconds of a window that would not close while the backend was
        # terminated and its port waited on -- the application looked hung at exactly
        # the moment the user had finished with it.
        if self.tray is not None:
            with contextlib.suppress(Exception):
                self.tray.stop()
        # Every window, not just the main one. pywebview's loop runs until the last
        # window closes, so leaving the settings window open meant Quit removed the
        # tray icon and the main window while the process kept running -- an
        # application with no way left to reach it and no way to quit it.
        for window in (self.settings_window, self.window):
            if window is not None:
                with contextlib.suppress(Exception):
                    window.destroy()
        self.settings_window = None

    def shutdown(self) -> None:
        """Stop the service. Runs after the window loop ends, on the way out.

        Deliberately not part of quit(): the user should not watch a dead window while
        a subprocess is terminated and a port is waited on. By the time this runs there
        is nothing on screen to keep waiting.
        """
        log.info("shutting down the service")
        # Provisioning first, because it is what starts the service. Closing the
        # window ends the window loop but leaves bootstrap running in its thread:
        # setup ran to completion in a process with no interface and then started a
        # backend, while the next launch -- seeing the guard gone -- provisioned and
        # started its own on the same port. Setup is resumable, so stopping it costs
        # the user nothing.
        with contextlib.suppress(Exception):
            if provision.cancel():
                log.info("cancelled the setup that was still running")
        with contextlib.suppress(Exception):
            self.service.unwatch()
        with contextlib.suppress(Exception):
            self.service.stop()

    def _confirm_quit_during_install(self, component_id: str) -> bool:
        """Ask before abandoning an install. Defaults to quitting if we cannot ask."""
        name = components.BY_ID[component_id].name if component_id in components.BY_ID \
            else component_id
        target = self.settings_window or self.window
        if target is None:
            return True
        try:
            return bool(target.create_confirmation_dialog(
                f"{name} is still installing",
                f"Quitting now interrupts the {name} installer, which can leave it "
                "half-installed.\n\nOK: quit anyway.\nCancel: leave it running.",
            ))
        except Exception:
            log.exception("could not ask about quitting mid-install")
            return True


def _js_string(value: str) -> str:
    import json

    return json.dumps(value)


def _js_json(value: Any) -> str:
    import json

    return json.dumps(value)


def diagnose() -> int:
    """Walk the startup sequence without opening a window, and say what it found.

    A windowed build has no console and a hang leaves nothing behind, so this exists to
    answer "where did it stop" from a terminal -- and to be runnable on a user's machine
    when the application itself will not start.

    It stops short of actually provisioning: it reports the command it would run.
    """
    applog.banner()
    print(f"log file: {applog.log_path()}\n")

    print("-- preflight " + "-" * 55)
    report = preflight.run()
    print(preflight.describe(report.checks))
    print("verdict:", "ready" if report.ok else
          "BLOCKED by " + ", ".join(c.label for c in report.blocking))

    print("\n-- state " + "-" * 59)
    for key, value in sorted(state.load().items()):
        print(f"  {key:<18} {value}")
    print(f"  {'is_provisioned()':<18} {provision.is_provisioned()}")

    print("\n-- ports " + "-" * 59)
    port = state.service_port()
    print(f"  configured         {port}")
    print(f"  status             {service_manager.probe(port)}")
    print(f"  venv python        {service_manager.venv_python()} "
          f"({'present' if service_manager.venv_python().is_file() else 'absent'})")

    print("\n-- .env " + "-" * 60)
    env_path = env_file.env_path()
    print(f"  path               {env_path} ({'exists' if env_path.is_file() else 'missing'})")
    existing = env_file.read_keys(env_path)
    for key, value in sorted(env_file.desired(port).items()):
        mark = "set" if key in existing else "WOULD ADD"
        print(f"  {key:<18} {mark:<10} {existing.get(key, value)}")

    print("\n-- provisioning " + "-" * 52)
    try:
        # What setup would be told, not just what it would run: "which card?" is the
        # first thing anyone asks about a machine with two.
        resolution = accel.current()
        print(f"  accelerator        {resolution.accel or 'to be asked'} ({resolution.source}; "
              f"offered: {', '.join(o.accel for o in resolution.options) or 'none'})")
        command = provision.build_command(resolution.accel)
        print(f"  command            {' '.join(command)}")
        print(f"  cwd                {config.backend_dir()}")
        environment = provision.build_env(resolution.accel)
        for key in ("UV_PROJECT_ENVIRONMENT", "HF_HOME", "TRUSTA_ACCEL", "TRUSTA_LLAMA_BACKEND"):
            print(f"  {key:<18} {environment.get(key)}")
        root = config.components_root()
        print(f"  components root    {root}")
        print(f"  disk free          {provision.disk_free_gb(root):.1f} GB")
    except Exception as exc:
        print(f"  WOULD FAIL: {exc}")

    print("\n-- window resources " + "-" * 48)
    for name in ("progress.html", "settings.html"):
        path = UI_DIR / name
        print(f"  {name:<18} {'ok' if path.is_file() else 'MISSING'}  {path}")
    icon = _icon_path()
    print(f"  {'icon':<18} {icon or 'none found'}")

    print("\nnothing was installed or started.")
    return 0 if report.ok else 1


# The window's own runtime. Headless has no window, so missing it blocks nothing.
WINDOW_ONLY_CHECKS = {"webview2", "webkitgtk"}


def _stop_on_termination_signals() -> None:
    """Make SIGTERM and SIGHUP stop the service the way Ctrl+C does.

    The service runs in a session of its own, so a launcher killed by the default
    SIGTERM (`systemctl stop`, `kill`, a logout or shutdown) leaves it behind, still
    holding its port and the GPU. Only the main thread may install handlers; anywhere
    else this is a no-op.
    """
    def interrupt(_signal_number: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    for name in ("SIGTERM", "SIGHUP"):
        number = getattr(signal, name, None)  # SIGHUP does not exist on Windows
        if number is not None:
            with contextlib.suppress(ValueError, OSError):
                signal.signal(number, interrupt)


def headless() -> int:
    """First-run setup and the service, with no window: what a person gets from the first
    launch, minus the UI. For the release pipeline's acceptance run, which installs the
    application on a build host with nobody at the screen, and for machines with no
    desktop at all.

    Runs the same steps as Launcher.bootstrap -- preflight, provisioning, starting the
    service -- and then stays, managing the service like the windowed launcher does,
    until it is stopped. Questions the window would ask get their safe answer instead:
    a taken port moves to the suggested free one, and the starter model is skipped.
    Progress goes to the launcher log and provision.log, as always; a frozen launcher
    has no console to print to.

    Exit codes: 0 stopped normally, 1 the service stopped by itself, 2 a check failed
    before anything was installed, 3 setup failed.
    """
    # The windowed path would relaunch through Explorer here, and that relaunch loses
    # this argument. A headless start is never the installer's child, so needing it
    # means something unexpected started this; say so rather than run setup that fails.
    if hardening.enforces_redirection_trust():
        log.error("headless: started with the redirection-trust mitigation, under which "
                  "uv cannot use its Python; start it directly, not from an installer")
        return 2

    try:
        log.info("payload: %s", config.ensure_writable_payload())
    except OSError:
        log.exception("could not prepare a writable payload at %s", config.working_payload_dir())

    quit_requested = threading.Event()

    def ask_to_quit() -> None:
        # What `--quit` (the uninstaller, the release pipeline) runs. Setup that is
        # still running is stopped with it, since the loop below is only reached once
        # the service is up; setup is resumable, so that costs nothing.
        log.info("headless: asked to quit")
        quit_requested.set()
        with contextlib.suppress(Exception):
            provision.cancel()

    if not single_instance.acquire(lambda: None, on_quit=ask_to_quit, windowless=True):
        log.error("headless: another copy is already running")
        return 2
    maintenance.old_window_environment()

    report = preflight.run()
    blocking = [c for c in report.blocking if c.key not in WINDOW_ONLY_CHECKS]
    if blocking:
        for check in blocking:
            log.error("headless: %s: %s %s", check.label, check.detail, check.remedy)
        return 2

    try:
        if not provision.is_provisioned():
            reach = connectivity.check()
            if not reach.ok:
                log.error("headless: %s -- %s", *connectivity.explain(reach))
                return 2
            state.set("setup_started", True)

            def take_suggested(requested: int, suggested: int) -> int:
                log.warning("headless: port %s is taken; using %s", requested, suggested)
                return suggested

            port = service_manager.resolve_first_run_port(take_suggested)
            state.set("service_port", port)
            env_file.ensure(port)
            if port != config.DEFAULT_SERVICE_PORT:
                service_manager.set_port(port)

            log.info("headless: provisioning")
            accelerator = provision.run(on_phase=lambda _key, label: log.info("headless: %s", label))
            state.set("setup_started", False)
            log.info("headless: provisioned (%s)", accelerator or "no accelerator")
        elif provision.environment_is_stale():
            # As the windowed launcher does (see _update_environment): offline, run on
            # what is there; otherwise stop the service using it and bring it up to date.
            reach = connectivity.check()
            if reach.ok:
                log.info("headless: updating the environment to this version's dependencies")
                stale_service = service_manager.ServiceManager()
                if stale_service.status() == "ours":
                    stale_service.stop()
                provision.run(on_phase=lambda _key, label: log.info("headless: %s", label))
            else:
                log.warning("headless: cannot reach %s; starting on the existing environment",
                            ", ".join(host[0] for host in reach.unreachable))

        service = service_manager.ServiceManager()
        if service.status() == "ours" and state.get("service_version") != config.app_version():
            log.info("headless: replacing a service started by another version")
            service.stop()
        service.start()
        log.info("headless: service up on port %s", service.port)
    except Exception:
        log.exception("headless: setup failed")
        return 3

    # The menu entry and icon, as the windowed start writes them. A machine with a
    # desktop but installed through --headless would otherwise have neither until the
    # first windowed launch. ensure() skips the desktop shortcut where there is no
    # Desktop directory, and a failure here must not stop the service.
    with contextlib.suppress(Exception):
        shortcuts.ensure()

    _stop_on_termination_signals()
    try:
        unanswered_since: float | None = None
        while True:
            if quit_requested.wait(5):
                raise KeyboardInterrupt
            if service.is_running():
                unanswered_since = None
                continue
            if unanswered_since is None:
                unanswered_since = time.monotonic()
            if service.has_stopped(unanswered_since):
                break
        log.error("headless: the service stopped by itself")
        return 1
    except KeyboardInterrupt:
        log.info("headless: stopping")
        service.stop()
        single_instance.release()
        return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="launcher", description=__doc__)
    parser.add_argument("--diagnose", action="store_true",
                        help="report what startup would do, without a window and without installing")
    parser.add_argument(autostart.LOGIN_FLAG, dest="autostart", action="store_true",
                        help="this launch came from the autostart entry, not from a person")
    parser.add_argument("--headless", action="store_true",
                        help="set up and run the service with no window (release acceptance, "
                             "machines without a desktop)")
    parser.add_argument("--quit", action="store_true",
                        help="ask the copy that is running to quit, which stops the service it "
                             "started, and wait until it has (what the uninstaller runs first)")
    parser.add_argument("--uninstall", action="store_true",
                        help="remove the environment, components, shortcuts and settings this "
                             "application installed (Linux; Windows has an uninstaller)")
    parser.add_argument("--yes", action="store_true",
                        help="with --uninstall, ask nothing: keep the data Strata prepared and "
                             "the model cache")
    args = parser.parse_args(argv)

    if args.diagnose:
        return diagnose()

    # Before everything else that starts something: this only talks to the copy that is
    # running, and the uninstaller calls it with the program about to be deleted.
    if args.quit:
        result = single_instance.request_quit()
        print(f"quit: {result}")
        # "none" is success: the aim is that nothing is running. Only a copy that was
        # asked and did not go, or one that did not understand, is a failure.
        return 0 if result in ("none", "quit") else 1

    # Before the banner: the log file lives in the directory this removes.
    if args.uninstall:
        from . import uninstall

        return uninstall.run(assume_yes=args.yes)

    applog.banner()

    if args.headless:
        return headless()

    # Before anything reads a path. An installer's child inherits a mitigation that
    # makes uv's managed Python unreachable, and a first run under it installs nothing
    # at all -- see hardening.py.
    if hardening.step_out_of_the_way():
        log.info("handed over to a copy without the mitigation; exiting")
        return 0

    # Before the payload is touched, and before anything else is created. A second
    # launch should raise the window that is already open, not add a tray icon and a
    # second manager for one service -- where "Quit" on either would stop the service
    # under the other. Taking the slot first also keeps a second AppImage start from
    # replacing the payload the running backend is executing from.
    import webview

    launcher = Launcher()
    if not single_instance.acquire(launcher.show_window, on_quit=launcher.quit):
        log.info("another copy is already running; exiting")
        if single_instance.existing_instance == "windowless":
            # A --headless copy has no window to raise, so without this the launch
            # ends with nothing on screen and reads as a click that did nothing.
            launcher._notify(
                "Already running",
                f"{config.APP_TITLE} is already running in the background without a "
                "window (started with --headless).\n\n"
                "Stop that copy first (end its \"launcher --headless\" process, or "
                "press Ctrl+C in the terminal that started it), then open the "
                "application again to get the window.",
                wait=True,
            )
        return 0

    # Also before anything reads a path. Inside an AppImage the payload is mounted
    # read-only, and both the backend's .env and the llama build land inside it.
    try:
        working = config.ensure_writable_payload()
        log.info("payload: %s", working)
    except OSError:
        # Not "continuing with the shipped one": where this can fail at all the shipped
        # payload is a read-only mount, so what follows runs against whatever state the
        # working copy was left in. Anything preserved from it is in payload.keep and
        # comes back on the next attempt, so the honest thing is to say so and let the
        # next step fail where the user can see it.
        log.exception("could not prepare a writable payload at %s; what follows may "
                      "not work, and a restart will try again", config.working_payload_dir())

    # Logging in is not a request to install anything. Setup takes eight minutes, opens
    # a window and downloads gigabytes, and doing that because someone turned their
    # computer on is a surprise -- particularly since autostart is on by default, so
    # nobody chose it. Whoever launches it deliberately gets the first-run flow; a
    # login gets nothing until then.
    if args.autostart and not provision.is_provisioned():
        log.info("started by the autostart entry with setup not yet done; "
                 "leaving it for a deliberate launch")
        return 0

    claim_desktop_identity()

    maintenance.old_window_environment()

    # Sized before it is created, not after. Every launch used to open at the setup
    # size and then jump to the interface size once the service answered -- which on
    # an already-installed machine is a small window sitting there for a minute or
    # more and then resizing, for no reason the user can see.
    # Trimmed to the screen here as well as on every later resize: a window created
    # larger than the display opens past its edges, and the first thing the user sees
    # is the one thing they cannot drag back.
    if provision.is_provisioned():
        width, height = interface_size(launcher._starts_compact())
        log.info("already provisioned; opening at the interface size %dx%d", width, height)
    else:
        width, height = fit_to_screen(SETUP_SIZE)
        log.info("setup is needed; opening at the setup size %dx%d", width, height)
    log.info("screen: %s", screen_size() or "unknown")

    launcher.window = webview.create_window(
        config.APP_TITLE,
        str(UI_DIR / "progress.html"),
        js_api=WindowApi(launcher),
        width=width,
        height=height,
        min_size=MIN_WINDOW_SIZE,
    )
    # What it was created at, before any event can arrive. Without this the first
    # resized event -- the window simply being drawn -- is measured against nothing.
    launcher._window_size = (width, height)
    launcher.window.events.closing += launcher._on_closing
    launcher.window.events.resized += launcher._on_resized
    launcher.window.events.maximized += launcher._on_maximized
    launcher.window.events.restored += launcher._on_restored
    # Navigation clears injected globals, so the hook is put back after every load.
    launcher.window.events.loaded += launcher._inject_host_hook

    # The tray is a convenience; the window is the product. Building it used to be
    # unguarded, so a desktop where the tray backend cannot start took the whole
    # application with it -- observed on Linux, where pystray picks its Xorg backend
    # at import time and raises DisplayNameError if it cannot reach an X server. The
    # user's machine is then one that shows nothing at all rather than one without a
    # tray icon.
    try:
        launcher.tray = launcher.build_tray()
    except Exception:
        launcher.tray = None
        log.exception("could not create the tray icon; carrying on without one")
    else:
        if config.IS_WINDOWS:
            # pywebview needs the main thread on Windows, so the tray goes to a
            # worker. It is a daemon: if the window loop ends unexpectedly the
            # process must still exit.
            threading.Thread(target=launcher.tray.run, name="tray", daemon=True).start()
            log.info("tray started")
        else:
            # Not a thread on Linux. Both halves are GTK here -- pystray's
            # AppIndicator backend and pywebview's GTK backend -- and GTK has one
            # default main context, which whichever starts first takes. Running the
            # tray in a worker took it, and pywebview then said
            #
            #   GLib-GIO-CRITICAL: g_application_run() cannot acquire the default
            #   main context because it is already acquired by another thread!
            #
            # and the window loop ended immediately, leaving a process with a tray
            # icon and no window.
            #
            # run_detached is pystray's answer for exactly this: it attaches the icon
            # to the main loop the host is about to run instead of starting one.
            launcher.tray.run_detached()
            log.info("tray attached to the main loop")

    # The menu entry and the desktop icon, which Linux had neither of: the AppImage
    # was the only way in, so between logins the user had to go and find the file.
    # Rewritten whenever it disagrees with this copy, for the same reason autostart is
    # refreshed below -- the recorded path goes stale when the AppImage moves.
    with contextlib.suppress(Exception):
        shortcuts.ensure()

    if state.get("autostart") and not autostart.is_enabled():
        # Default-on has to be applied once, on the first run that owns the setting.
        with contextlib.suppress(Exception):
            autostart.enable()
    else:
        # An existing entry records an absolute path, and this executable moves --
        # a reinstall to a different directory, an upgrade, a developer build
        # replaced by a real one. Checked on every start because the entry going
        # stale produces no error at all: nothing launches at login, silently.
        with contextlib.suppress(Exception):
            if autostart.refresh():
                log.info("autostart pointed at another copy; repointed it here")

    # Not private on Linux. pywebview's private mode turns WebKitGTK's localStorage
    # off altogether, and the WebUI keeps its chat session id there: every message
    # threw before its request was sent, so the answer never came and Stop did
    # nothing. WebView2's private mode keeps localStorage, so Windows is left as is.
    storage = {} if config.IS_WINDOWS else {
        "private_mode": False, "storage_path": str(config.data_dir() / "webview")}
    # The interface exports configurations as downloads (inference and training
    # settings, as JSON). pywebview refuses every download unless this is set -- on
    # Windows it cancels them, under WebKitGTK it never attaches a handler -- so
    # Export did nothing in the window and worked in a browser. With it, pywebview asks
    # where to save with the system's own dialog, starting in Downloads.
    webview.settings["ALLOW_DOWNLOADS"] = True
    log.info("entering the window loop")
    try:
        webview.start(launcher.bootstrap, debug=False, **storage)
    finally:
        # After the windows are gone, so nobody is looking at a frozen one while the
        # backend is terminated. The loop only ends on Quit, and if it ever ends for
        # another reason the service should stop then too.
        launcher.shutdown()
        single_instance.release()
    log.info("window loop ended; exiting")

    # Ended deliberately rather than by returning, because returning was not enough.
    # WebKitGTK and the GTK tray leave native threads behind -- llvmpipe, VBlankMonitor,
    # PressureMonitor, several unnamed ones -- and with them running the interpreter's
    # own shutdown does not finish. Observed on Linux: this line was logged, main
    # returned, and the process was still there afterwards with its tray icon still in
    # the system bar. Someone who pressed Close then had an application that had said
    # goodbye and not gone.
    #
    # Everything that must happen has happened by now: the service is stopped, the
    # single-instance socket is released, and the log is flushed below. os._exit is the
    # right tool once there is nothing left to unwind.
    applog.flush()
    if not config.IS_WINDOWS:
        os._exit(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
