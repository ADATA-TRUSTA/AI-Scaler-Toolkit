# deploy/

Packaging and desktop wrapper. Nothing in here reimplements backend behaviour.

```
deploy/
  launcher/          the tray application
  package/           payload assembly and its post-build checks
  windows/           Inno Setup script
  linux/             AppImage recipe
  dev_reset.py       clean slate / re-provision / launch (also used by CI acceptance)
```

## Running from a source checkout

```
cd deploy
uv sync
uv run python -m launcher
```

`config.payload_dir()` walks up to the repository root when `deploy/backend` does not
exist, so a checkout with the assembled layout beside it works without configuration.

## What the launcher does and does not own

| owned here | owned elsewhere |
|---|---|
| service lifecycle, port, adoption of a leftover process | training and inference settings (the WebUI) |
| `.env` keys the launcher writes (host, port, `HF_HOME`, `LOG_DIR`) | `LLAMA_SERVER_BINARY` — `setup_env` resolves and records it |
| prerequisites (WebView2, VC++, git) | the Intel GPU check — `setup_env` proves it by computing |
| autostart, updates, optional-component display | accelerator choice, `uv sync` extras, llama install |

`provision.py` calls `backend/scripts/{windows,linux}/setup_env.{ps1,sh}` and streams
its output. It does not run `uv sync` or install llama itself: a second copy of that
sequence would drift from the backend's within a release or two.

## Two details that look wrong until you hit them

**The virtual environment is not in the backend project, and where it is depends on
the platform.** `UV_PROJECT_ENVIRONMENT` moves it to `config.venv_dir()`. On an
installed Windows build that is `service\.venv` in the program directory, so it lands
on the drive the person installing chose -- the program is 0.3 GB, the environment and
ComfyUI are 7.6, and they used to fill the system drive whatever the installer was
told. Everywhere else (an AppImage, a source checkout) it is the per-user data
directory, and an install from before it moved keeps the one it has: see
`config.components_root`. The side effect is that the backend's own `run_service`
scripts, which look for `.venv` in the project root, do not work in an installed build
-- they fail loudly with "environment not found", which is the right way for that to
go wrong. Use the tray, or `dev_reset.py --gui`.

**On Windows a machine can hold one environment per card.** The cuda and xpu builds of
torch cannot share one, and rebuilding to switch back and forth cost ten minutes each way, so
Settings > Graphics card keeps both: the first built is `service\.venv`, as it always was, and
a second is `service\.venv-<card>`. Which card a directory is for is read from the directory
(`.trusta-env.json`, else its torch's build), never from its name, because an environment
cannot be renamed. The llama runtime of the card not in use is kept beside the one in use
(`llama-bin.cuda` / `llama-bin.vulkan`) and swapped by rename; a llama runtime holds no absolute
paths, so it can move, and the backend still finds it at `llama-bin`. Strata is not kept: it has
a virtual environment of its own and is installed again from the payload. `environments.py` has
the switching, adding and removing; a build for a second card that does not finish is undone, so
the card in use is never left without an environment. `maintenance.provisioning_output`
removes the environment in use for a repair and every environment for a reset.

**That environment holds paths longer than Windows allows.** torch ships licence texts
at `...\torch-*.dist-info\licenses\third_party\...`: 254 characters plus the length of
the account's name, under the default install location. That was measured at 258 for
an account called `test` and is 267 for the release runner's, so every name of six
characters or more is past the 260 that anything using the ordinary form of a path
stops at -- and a longer install directory gets there with any name. uv writes them
without trouble; Inno's `DelTree`, `shutil.rmtree` and
`Remove-Item` all fail to delete them, and each leaves the tree half there. An
uninstall used to end that way: the interpreter gone, the deepest files still in
place, and the next install stopped by uv at "not a valid Python environment" --
uninstalling and installing again was the one sequence that could not work. Three
places know about it now, and a fourth checks them:

- `installer.iss` empties what `DelTree` leaves with robocopy (`EmptyOut`), for the
  program directory and for the data directory alike;
- `maintenance.remove_tree` removes through the `\\?\` form of the path, which is what
  the settings window's repair and `dev_reset.py --purge` go through;
- `provision.discard_broken_environment` clears an environment directory that has no
  interpreter before setup runs, for the ones older uninstallers already left behind;
- the release pipeline's post-test uninstalls and installs again, and fails if the
  program directory survives the uninstall.

**A `.env` that does not exist is worse than an empty one.** The service falls back to
`.env.example`, which ships with the payload — so a missing `.env` does not mean code
defaults, it means the example's values: port 8000, and an `HF_HOME` relative to the
project, which puts tens of gigabytes of models under the install directory. The
launcher writes its keys on first run and only ever fills in ones that are absent,
because `setup_env` appends to the same file and the user may have edited it.

## The AppImage carries its own interpreter

The Linux launcher is not frozen: pywebview draws through PyGObject, and a frozen build
would have to carry GTK and WebKitGTK, which conflicts with the system's often enough
to be worse than depending on it. So the AppImage ships the launcher as sources, and
`linux/build_appimage.sh` ships the interpreter to run them at
`usr/lib/ai-scaler-toolkit/python`: uv's own Python, the launcher's packages installed
into it from `deploy/uv.lock`, and a PyGObject built for it. `AppRun` checks the
system for WebKitGTK and starts it. Nothing is downloaded or built to open the window.

It used to be built on the user's machine. The first start asked uv for a Python, made
a virtual environment in the data directory and installed the packages, and only then
could draw anything -- so it needed a network before it could show the window that says
setup needs a network, showed nothing while it worked, and did not start at all
offline. Keeping that environment right across updates went wrong three separate ways
(a stamp that never matched, a path file naming a mount that no longer existed, an
environment deleted before its replacement was built), each one a window that did not
open on a machine where it had opened the day before.

The interpreter sits beside the payload rather than in it, because the launcher copies
the payload to the data directory on first run (`config.ensure_writable_payload`) and
there is no reason to copy an interpreter along. `maintenance.old_window_environment`
removes the environment an earlier version built, once this copy holds the
single-instance lock -- not from `AppRun`, where an older copy might still be running
on it.

## The tray menu, and why it stopped being a service console

Four items: open the window, open the interface in a browser, Settings, Quit. There is
no backend status line and no Start, Stop or Restart. The specification asked for
those; they were built, and then removed.

Each one was a way to leave the application in a state nobody wants. Worse, each was
wrong in a way only visible by clicking it with a mouse:

- the status line froze, because pystray re-reads a callable menu item only when
  `update_menu()` is called, so it went on saying "Backend: running" after the service
  had stopped;
- "Start backend" was offered while it was already running, where it adopts the
  running service and does nothing;
- "Stop backend" silently failed whenever the launcher had adopted a service rather
  than spawned it, because stopping worked by process handle and there was none.

The rule now is all or nothing. Opening the window makes sure the backend is up.
Quit takes everything down. Nothing sits between those, so nothing needs managing.

Closing the window still hides to the tray rather than quitting, and that is
deliberate: the service holds loaded models and serves them to *other applications*
over its API, not only to this window. Closing a window here is not the same as
finishing with the service.

That makes Quit consequential, and three guards were tried around it. Two are gone.

Quitting asked first whenever `/health` reported a model loaded or a training run
active. A model is loaded almost all of the time this is running, so the question was
not the rare warning it was designed as -- it stood between the user and the one
button whose meaning is not in doubt. Quit means quit.

Closing the window announced where it had gone, and Settings carried a Quit button,
both as insurance against a tray icon the user might not find -- on Windows 11 a new
one starts in the overflow behind the chevron with no supported way to promote it.
Both were the wrong answer: hiding to the tray is what every application with a tray
icon does without explaining itself, and a second way to quit does not fix a first one
being unreliable.

What remains is one question, and it is not "are you sure": quitting while a component
is installing warns that stopping now leaves something broken on disk. That installer
is a child of this process reading from a pipe we own, so this process going away
aborts it mid-write. Closing the settings window is safe -- the install runs here, not
there -- so quitting is what asks.

Checking for updates moved to Settings. It belongs where someone goes to look for it.

## A login is not a request to install

The autostart entry passes `--autostart`, and a launch carrying it exits immediately if
setup has not been completed.

Without that flag nothing separated a login from a person opening the application, and
bootstrap begins setup whenever it finds itself unprovisioned -- so turning the
computer on could start an eight-minute install with a window appearing and gigabytes
downloading, for a decision nobody made. Autostart is on by default, which is what
makes this worse rather than better: the user did not choose the thing that chose to
install.

Once setup has been done, a login starts the service as before. That is what autostart
is for; installing is not.

`state["setup_started"]` is written when setup begins and cleared when it ends. Finding
it still set on a later start means the last attempt was interrupted, and the window
says "Resuming setup" instead of looking like a fresh install of something the user
believed they already had. Nothing resumes a download -- `setup_env` installs only what
is missing, so finished work goes past in seconds and the llama archive starts over.
The flag exists to be honest about that, not to hide it.

## One copy at a time, and a way to ask it to quit

`launcher/single_instance.py` binds `127.0.0.1:48571`. Binding is the lock; connecting
is how a second launch asks the running copy to bring its window forward
(`ai-scaler-toolkit/1 activate`). A copy that is shutting down answers `closing`, and
the new launch waits for it rather than appearing to do nothing.

The same port takes `ai-scaler-toolkit/1 quit`, and the copy quits the way the tray's
Quit does. The release pipeline uses it (`ci/scripts/free_app_ports.ps1` in
trusta-ast-release): the build host is also someone's desktop, the copy open there
holds this port and the service's, and the pipeline runs as another account that
cannot stop it. Only `0.1.3` and later understand it.

On Linux the port is bound with `SO_REUSEADDR`. Without it a launch made right after
a copy quit could not bind the port that copy had just freed (its connections were
still in TIME_WAIT), took it for someone else's and started unguarded, so two copies
ran. On Linux the option still refuses a port with a listener; on Windows it would
not, so it is not set there.

## One brand in the interface, another on the icon

`BRAND_BY_PLATFORM` gives the Windows payload the ADATA frontend; `layout.ICON_BRAND`
is `trusta` and is not per-platform. So a Windows installation reads ADATA in the
interface and wears the TRUSTA mark on its executable, its tray icon, its shortcuts
and its setup screen -- all four come from the same source, so they agree with each
other and disagree with the frontend.

Left as it is deliberately, and not because the build would stop us -- it would not.
`SOURCES["adata"]` falls back to the 348x348 `adata-icon.png` in the root `assets`
directory, which is large enough that every entry down to 16 is a downscale: the icon
builds with all nine sizes, without the upscale warning, and the payload assertion
passes. What is missing is not a file but a drawing. That image serves README headers,
and nobody has decided what it should look like at 16 pixels, which is where the
taskbar and the tray draw it.

If ADATA icons arrive, put `adata-icon-1024.png` in `deploy/assets` and make
`ICON_BRAND` follow the platform the way the frontend package already does.

## Optional third-party components

The Components tab in settings installs Hermes, its image and video skills, and ComfyUI. `launcher/components.py`
owns the catalogue, the detection and the install; the page polls a single in-flight
job for its log.

This has been decided twice, in opposite directions, and both are worth knowing about.

The original specification said to *show* the install command and never run it. That
bought three real things: no output panel, no elevation to handle, and nothing to
break when a vendor changed their installer. Then the section was removed outright,
on the argument that nothing here integrates with either tool. Neither version
installed anything, which is the only outcome a user was ever after — "here is a
command, go and paste it somewhere" is a to-do item dressed as a feature.

So they are installed, and the three costs are paid deliberately:

- Output is streamed to the page, because an install that takes minutes and says
  nothing is indistinguishable from one that has hung.
- Both are per-user by design — Hermes into `%LOCALAPPDATA%\hermes`, ComfyUI into this
  application's own data directory — so neither raises a UAC prompt. That matters:
  this application installs without elevation and would look broken if a component
  demanded it.
- Hermes's installer is not ours. On failure the page shows the installer's own output
  and keeps the vendor's page one click away. `_explain_failure` translates the two
  failures we know the shape of; everything else is reported as what it is.

### ComfyUI: no desktop shell, and the user picks the card

ComfyUI used to arrive as Comfy Desktop. It no longer does, for two reasons:

- **Desktop owns the process.** It is started from Desktop's own window with Desktop's
  arguments, and the image and video skills that sit beside this application need to
  start it themselves: the guarantee they rely on, `--reserve-vram` sized at launch to
  whatever the hosted LLM holds, only exists if they are the ones launching it. With
  Desktop already on port 8188 they connected to it and inherited no protection.
- **Desktop picks the PyTorch build by a fixed vendor order** — NVIDIA, then AMD, then
  Intel — so a machine with an NVIDIA card and an Intel GPU had no say in which ran it.

`launcher/comfyui.py` keeps ComfyUI itself and nothing around it, under
`<data dir>/components/comfyui/`:

- `ComfyUI/` — the source of the latest release, from its archive. Not a git clone:
  nothing else here needs git, and one optional component should not make it a
  prerequisite. Models, custom nodes and outputs live here, shared by every build.
- `envs/cuda`, `envs/xpu`, `envs/cpu` — one environment per PyTorch build, created the
  first time a device of that kind is started rather than all up front: each is
  gigabytes, and most machines only ever use one. They pin the backend's own torch
  versions, so uv's cache can serve what the backend already downloaded.
- `ComfyUI/custom_nodes/ComfyUI-GGUF` — the one custom node the image and video skills
  cannot run without (their 14B video, qwen and flux workflows load GGUF models with
  it). Pinned to a commit in `comfyui.py` and fetched as an archive like ComfyUI; its
  requirements go into each environment, recorded in `.trusta-nodes.json`. A copy
  already there is left alone, and a node that fails to install is reported without
  failing ComfyUI: picking the card again retries.

An environment is marked usable only after it has multiplied two matrices on its
device, under a timeout. torch reporting the device as available is not evidence —
an Intel runtime that does not match its driver passes that and fails, or hangs, on
the first kernel.

The card lists every card the machine has — NVIDIA from `nvidia-smi`, so its index is
the `--cuda-device` ComfyUI is given (launches set `CUDA_DEVICE_ORDER=PCI_BUS_ID` to
make that true), everything else from the system's adapter list — and the CPU last,
marked as not recommended: it is the way out when no card works, not an option anyone
should pick for real work. AMD is listed and disabled; there is no ROCm build here.

The card chooses; it does not start ComfyUI. "Use this card" installs that card's
build if it is missing and writes `selected.json` beside the install -- the Python, the
arguments and environment that put ComfyUI on the card (`--cuda-device N`,
`ONEAPI_DEVICE_SELECTOR`, `--cpu`), and the card's vendor and index. The image and
video skills read it, start ComfyUI themselves on `127.0.0.1:8188`, and move an idle
server over when the choice changes. An earlier version had a Start button here, and
that was the problem: the skills size `--reserve-vram` at launch from what the hosted
LLM holds, so a ComfyUI started from this card had none, and the skills then used it.
The card still shows which device the running server is on, and says so when it was
not started protected.

Detection is looser than the install path on purpose: it finds copies this application
never installed, because telling someone to install what they already have is its own
kind of wrong.

### The Hermes image and video skills: carried, and installed into Hermes

The skills that drive ComfyUI (the `comfyui-skill` repository: imggen, vidgen, recast,
dramagen, motion) are a fourth source. They are assembled into `hermes-skills/` like the
others, ride in the payload, and the third card installs them with the pack's own
`install.py`, run by Hermes's Python, into Hermes's home. Nothing is cloned or
downloaded but motion's own packages.

- **Their card sits under Hermes, not ComfyUI.** Hermes loads them and they live in its
  home; ComfyUI is only what four of the five render with, and they start it themselves.
  The card says "Install Hermes Agent first" until Hermes is there.
- **ComfyUI is pointed to, not asked for.** motion needs no ComfyUI, so the skills
  install without it, and the card offers a way to the ComfyUI card while it is
  missing. When ComfyUI is installed later the skills are installed again in the same
  job, which puts their ComfyUI node in `custom_nodes` and renders ComfyUI's paths into
  their documents.
- **Success is what is on disk.** `install.py` exits with its doctor's verdict, which
  fails on any machine without the model weights; only its own codes 2 and 3 mean it
  did nothing. `.ast-skills-version` beside the installed engine records which release
  installed them, so the card can say when this release carries a newer one.
- **The models are not included** — 11 GB for the smallest set, 170 GB for all of them.
  The card says so and points at MODELS.md.

### Hermes on Linux: the desktop application, and Chromium's sandbox

The windowed Hermes is opt-in upstream on both platforms. Windows asked for it with
`-IncludeDesktop`; Linux did not, so it got the command line tool and nothing to open.
Linux now passes the same switch, `--include-desktop`, and success is judged by what
is on disk, as on Windows.

Open runs `hermes desktop --skip-build` rather than the built binary, because the
binary alone cannot be started safely. Ubuntu 23.10 and later restrict unprivileged
user namespaces, so Electron needs either a setuid-root `chrome-sandbox` or
`--no-sandbox`, and aborts with neither. Hermes's own launcher decides: the namespace
sandbox where the system allows it, the setuid helper through sudo where it can ask,
`--no-sandbox` where it cannot. That is the vendor's call. Launching the binary
ourselves would take it over and get it wrong on exactly the machines that matter.

From this application sudo can never ask — there is no terminal — so on a restricted
host the window opens without Chromium's sandbox, and the card says so and how to turn
it on: run `hermes desktop` once in a terminal, with the user's own password. We do not
ask for that password on their behalf. Doing it for them (a pkexec prompt installing
an AppArmor profile, as some AI desktop installers do) was considered and declined: it
would be a second place this application elevates, for someone else's program, leaving
a root-owned file that uninstalling cannot remove. Comfy Desktop, which this used to
install, ships `--no-sandbox` unconditionally, so what this does is at worst that and
usually better.

Two consequences look wrong until you know them:

- **The install prints an error and still succeeds.** The installer's last Linux step
  is that sudo, and it fails the desktop stage when sudo cannot ask — after the build
  is already on disk. The page adds a note beside the error saying so.
- **The card needs the launcher's output to know.** Open writes it to
  `logs/hermes-desktop.log`, with `PYTHONUNBUFFERED=1`: `hermes desktop` waits on
  Electron, and a buffered launcher writes nothing until the window is closed.

Hermes writes its own `hermes.desktop` the first time it is opened, so this
application writes no menu entry for it once the desktop build exists — two "Hermes"
entries that do different things would be worse than one.

`remedy.py` is a different thing and stays narrow. It installs WebView2 — the one
prerequisite *setup itself* cannot proceed without. The line is whose problem it is,
not whether we are able to install it. (It once installed the Visual C++ runtime and
git as well; both went, the first because the payload now carries it and the second
because nothing needs git any more, and each was a UAC prompt.)
