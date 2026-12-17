"""Let one copy of the application run, and let later launches raise it.

A tray application that also starts at login is launched twice as a matter of course:
once by Windows, once by whoever clicks the desktop shortcut. Without this, that gives
two tray icons, two windows, and two managers of one service -- and "Quit" on either
stops the service under the other, leaving a window that can no longer reach a backend.

The mechanism is a loopback socket, which is what most desktop toolkits use for this:
binding it is the lock, and connecting to it is how a second launch says "you are
already running, show yourself". A mutex would only do the first half.

The same socket also takes "quit". The build host is someone's desktop, and the copy
open there holds this port and the service's: the release pipeline's test could not
start its own. The pipeline runs as another account, which cannot stop this one's
processes, so it asks -- and the copy quits the way the tray's Quit does.
"""

from __future__ import annotations

import contextlib
import socket
import threading
import time
from collections.abc import Callable

from . import applog, config

log = applog.get("instance")

# Loopback only -- this listens for nothing but our own launches.
HOST = "127.0.0.1"
PORT = 48571

# Exchanged so that a port held by something else is not mistaken for another copy of
# this application. Being wrong in that direction would mean refusing to start at all.
HELLO = b"ai-scaler-toolkit/1 activate\n"
QUIT = b"ai-scaler-toolkit/1 quit\n"
ACK = b"ai-scaler-toolkit/1 ok\n"
# Answered by a copy that has no window to bring forward (--headless). A launch told
# ACK believes a window came to the front; told this, it knows nothing will appear and
# can say so, instead of the second click looking like it did nothing at all.
ACK_WINDOWLESS = b"ai-scaler-toolkit/1 ok windowless\n"
# Answered while this copy is on its way out. A launch that arrives then must not be
# told "already running, I will come forward" -- the copy answering is closing and will
# not come forward, so the click did nothing and the user had to click again.
BYE = b"ai-scaler-toolkit/1 closing\n"

_TIMEOUT = 2.0
# How long a launch waits for a closing copy to let go of the port before giving up on
# it. Shutting down stops a service and waits for its port, which is seconds, not
# minutes.
_HANDOVER = 20.0


class _Listener(threading.Thread):
    def __init__(self, server: socket.socket, on_activate: Callable[[], None],
                 on_quit: Callable[[], None] | None, windowless: bool = False) -> None:
        super().__init__(name="single-instance", daemon=True)
        self._server = server
        self._windowless = windowless
        self._on_activate = on_activate
        self._on_quit = on_quit
        self._stop = threading.Event()
        self._quitting = threading.Event()

    def run(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._server.accept()
            except OSError:
                return
            with conn:
                try:
                    conn.settimeout(_TIMEOUT)
                    message = conn.recv(len(HELLO))
                    if message != HELLO and not (message == QUIT and self._on_quit):
                        continue
                    if self._quitting.is_set():
                        conn.sendall(BYE)
                        log.info("a launch arrived while closing; told it to wait")
                        continue
                    conn.sendall(ACK_WINDOWLESS if self._windowless else ACK)
                except OSError:
                    continue
            if message == QUIT and self._on_quit:
                log.info("asked to quit over the single-instance port")
                try:
                    self._on_quit()
                except Exception:
                    log.exception("could not quit when asked")
                continue
            log.info("another launch asked us to come forward")
            try:
                self._on_activate()
            except Exception:
                log.exception("could not bring the window forward")

    def begin_quitting(self) -> None:
        self._quitting.set()

    def close(self) -> None:
        self._stop.set()
        with contextlib.suppress(OSError):
            self._server.close()


_listener: _Listener | None = None


def begin_quitting() -> None:
    """Stop claiming to be a copy that can be raised.

    Called when shutdown starts, which takes a few seconds: it stops a service and
    waits for its port. A launch during that window used to be answered with "already
    running", exit quietly, and appear to do nothing at all -- the user pressed Quit,
    clicked the shortcut, and had to click a second time.
    """
    if _listener is not None:
        _listener.begin_quitting()


def _ask_running_instance() -> str:
    """"raised" if a copy took over, "windowless" if one is running with no window to
    show, "closing" if one is on its way out, else "none"."""
    try:
        with socket.create_connection((HOST, PORT), timeout=_TIMEOUT) as client:
            client.sendall(HELLO)
            answer = client.recv(max(len(ACK), len(ACK_WINDOWLESS), len(BYE)))
    except OSError:
        return "none"
    if answer == ACK:
        return "raised"
    if answer == ACK_WINDOWLESS:
        return "windowless"
    if answer == BYE:
        return "closing"
    return "none"


# What the running copy said when acquire() last returned False: "raised" (a window came
# forward) or "windowless" (a --headless copy, nothing to show). Read by the launch that
# is about to exit, to decide whether it owes the user a message.
existing_instance: str | None = None


def acquire(on_activate: Callable[[], None],
            on_quit: Callable[[], None] | None = None,
            windowless: bool = False) -> bool:
    """Claim the single-instance slot.

    True means this process owns it and should carry on starting. False means another
    copy is already running and this process should exit; `existing_instance` says
    whether that copy raised its window or has none to raise, in which case the caller
    should say so. `on_quit` is what a "quit" request runs; without one it is ignored.
    `windowless` marks this copy as one with no window to bring forward.
    """
    global _listener, existing_instance
    existing_instance = None

    deadline = time.monotonic() + _HANDOVER
    while True:
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        # The point here is that the second bind fails, and on Windows SO_REUSEADDR
        # would let it succeed -- so never there. On Linux it does not: a port with a
        # listener stays refused, and what it admits is a port whose last owner left
        # connections in TIME_WAIT. Without it, a launch made while a copy was quitting
        # waited for the handover, could not bind the port that copy had just freed,
        # took it for a stranger's and started unguarded -- and a second click did the
        # same, so two copies ran, each with its own service.
        if not config.IS_WINDOWS:
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            server.bind((HOST, PORT))
            break
        except OSError:
            server.close()

        answer = _ask_running_instance()
        if answer == "raised":
            log.info("already running; asked the existing window to come forward")
            existing_instance = "raised"
            return False
        if answer == "windowless":
            log.info("already running without a window (--headless); nothing to bring forward")
            existing_instance = "windowless"
            return False
        if answer == "closing" and time.monotonic() < deadline:
            # It is going away. Waiting for it is what the person who just clicked
            # expects; exiting quietly would look like the click did nothing.
            time.sleep(0.5)
            continue
        if answer == "closing":
            log.warning("the closing copy still holds port %d after %.0fs; starting "
                        "without the single-instance guard", PORT, _HANDOVER)
            return True
        # The port is held by something that is not us. Refusing to start over a port
        # clash would be a worse outcome than running twice, so carry on and say so.
        log.warning("port %d is in use by something else; starting without the "
                    "single-instance guard", PORT)
        return True

    server.listen(4)
    _listener = _Listener(server, on_activate, on_quit, windowless)
    _listener.start()
    log.info("single-instance guard held on %s:%d", HOST, PORT)
    return True


# How long request_quit waits for the copy to finish: it stops the service first, which
# unloads a model and waits for the port (STOP_SECONDS in service_manager), so it is
# longer than a tray Quit looks like from the outside.
QUIT_WAIT = 150.0


def request_quit(wait: float = QUIT_WAIT) -> str:
    """Ask the running copy to quit, and wait until it has.

    Returns "none" when no copy is running, "quit" when one was asked and let go of the
    port, "ignored" when something answered that does not do what "quit" asks (a copy
    older than 0.1.3, or a program that is not ours), and "timeout" when it was asked
    and was still there after `wait` seconds.

    The port is the copy's last act: the tray's Quit stops the service first
    (Launcher.shutdown) and only then releases it, so "the port is free" also means the
    service it started is gone. What this cannot see is a service the copy had adopted
    from an earlier launcher -- Quit leaves that one alone by design.

    The uninstaller uses it before deleting files. Without it, removing the program
    while it ran left the launcher and the service running from a half-deleted folder,
    still holding port 8571.
    """
    try:
        with socket.create_connection((HOST, PORT), timeout=_TIMEOUT) as client:
            client.sendall(QUIT)
            answer = client.recv(max(len(ACK), len(ACK_WINDOWLESS), len(BYE)))
    except OSError:
        return "none"
    if answer not in (ACK, ACK_WINDOWLESS, BYE):
        return "ignored"
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        try:
            socket.create_connection((HOST, PORT), timeout=0.5).close()
        except OSError:
            return "quit"
        time.sleep(0.5)
    return "timeout"


def release() -> None:
    global _listener
    if _listener is not None:
        _listener.close()
        _listener = None
