"""llama-server engine: manages a llama.cpp OpenAI-compatible server subprocess."""

import functools
import glob
import json
import os
import re
import subprocess
import threading
import time
from collections import deque
from multiprocessing import Queue
from multiprocessing.synchronize import Event as EventClass
from pathlib import Path
from typing import IO, Any
from urllib import error as urllib_error
from urllib import request as urllib_request

from openai import APIError, OpenAI

from ...config_models import InferenceConfig
from ...server_args import local_service_origins
from ...settings import (
    HF_HOME,
    LLAMA_SERVER_API_KEY,
    LLAMA_SERVER_TIMEOUT,
    LLAMA_SERVER_URL,
    configure_logging,
    effective_llama_binary,
)
from ...utils.process_identity import process_identity
from ..generate.llama_server_runner import (
    handle_server_log_line,
)
from .base_engine import BaseEngine

logger = configure_logging(__name__)


# Numeric fields llama-server publishes under ``data[].meta``. This is the complete
# list the server builds -- notably it does NOT include ``n_ctx``, so the window a
# load actually serves has to come from ``/props`` instead (see _refresh_served_props).
# ``n_ctx_train`` is the model's own ceiling, i.e. the GGUF's training window.
LLAMA_META_INT_FIELDS = ("n_ctx_train", "n_params", "n_embd", "n_vocab", "size")


def normalize_llama_model_meta(meta: dict[str, Any]) -> dict[str, int]:
    """Keep the positive integer fields of a llama-server ``meta`` block, coerced to int."""
    normalized: dict[str, int] = {}
    for field in LLAMA_META_INT_FIELDS:
        value = meta.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if value > 0:
            normalized[field] = int(value)
    return normalized


# llama.cpp v1.0 replaced --no-mmap and --mlock with --load-mode, and b12977 refuses the old
# spellings ("error: invalid argument: --no-mmap"), so the server exits before it loads.
# Saved configs, the frontend's example arguments and older guides still carry them, so they
# are rewritten for a binary that has --load-mode. A binary without it (LLAMA_SERVER_BINARY
# pointing at an older build) still takes the old flags and gets them unchanged.
_LEGACY_LOAD_FLAGS = ("--no-mmap", "--mlock")


@functools.lru_cache(maxsize=8)
def _binary_has_load_mode(binary: str, _mtime: float) -> bool:
    """Whether this llama-server lists --load-mode in its help (cached per binary and mtime)."""
    # A unified `llama` lists only its subcommands under --help; the server's options are
    # under `serve --help`.
    unified = "server" not in os.path.basename(binary).lower()
    probe = [binary, "serve", "--help"] if unified else [binary, "--help"]
    try:
        result = subprocess.run(probe, capture_output=True, text=True, timeout=30)
    except Exception as exc:  # noqa: BLE001 - an unreadable help means "treat it as an older build"
        logger.warning(
            f"[LlamaServer] Could not read {binary} --help, keeping the flags as given: {exc}"
        )
        return False
    return "--load-mode" in (result.stdout or "") + (result.stderr or "")


def binary_has_load_mode(binary: str) -> bool:
    """Whether ``binary`` takes --load-mode (llama.cpp v1.0+) instead of --no-mmap / --mlock."""
    try:
        mtime = os.path.getmtime(binary)
    except OSError:
        return False
    return _binary_has_load_mode(binary, mtime)


def translate_legacy_load_flags(args: list[str], has_load_mode: bool) -> list[str]:
    """
    Rewrite --no-mmap / --mlock as the --load-mode a v1.0+ llama-server takes.

    Old default mmap plus --mlock is ``mmap+mlock``; --no-mmap alone is ``none``; both are
    ``mlock``. An explicit --load-mode in ``args`` wins and the old flags are only dropped.
    """
    if not has_load_mode or not any(arg in _LEGACY_LOAD_FLAGS for arg in args):
        return args
    kept = [arg for arg in args if arg not in _LEGACY_LOAD_FLAGS]
    explicit = any(arg in ("--load-mode", "-lm") or arg.startswith("--load-mode=") for arg in kept)
    no_mmap, mlock = "--no-mmap" in args, "--mlock" in args
    if explicit:
        logger.warning(
            "[LlamaServer] Dropped --no-mmap/--mlock: this llama-server takes --load-mode, "
            "which the arguments already set"
        )
        return kept
    mode = "mlock" if no_mmap and mlock else "none" if no_mmap else "mmap+mlock"
    logger.warning(
        f"[LlamaServer] This llama-server has no --no-mmap/--mlock; passing --load-mode {mode} "
        "instead"
    )
    return [*kept, "--load-mode", mode]


def resolve_local_model_path(raw_path: str | None, *, prefer_hf_home: bool = True) -> str:
    """
    Resolve a local file path, supporting relative paths and the HF_HOME directory.

    Module-level so callers that only need the path (such as the GGUF memory pre-flight
    check) resolve it exactly the way the engine will at launch time.
    """
    path_text = str(raw_path or "").strip()
    if not path_text:
        return ""

    normalized_text = os.path.normpath(os.path.expanduser(path_text))
    candidate_path = Path(normalized_text)
    candidates: list[Path] = [candidate_path]

    if prefer_hf_home and HF_HOME and not candidate_path.is_absolute():
        hf_home_path = Path(HF_HOME).expanduser()
        hf_parts = [part.lower() for part in candidate_path.parts]

        candidates.append(hf_home_path / candidate_path)
        if hf_parts[:1] == ["hub"]:
            trimmed_parts = candidate_path.parts[1:]
            if trimmed_parts:
                candidates.append(hf_home_path / Path(*trimmed_parts))
        else:
            candidates.append(hf_home_path / "hub" / candidate_path)

    seen: set[str] = set()
    for candidate in candidates:
        candidate_key = str(candidate)
        if candidate_key in seen:
            continue
        seen.add(candidate_key)

        if candidate.exists():
            # Use os.path.abspath rather than Path.resolve(): resolve() follows
            # symlinks and flattens the GGUF shard symlinks in the HuggingFace hub
            # cache into blobs/<hash>, so the filename loses the
            # "*-00001-of-000NN.gguf" shard pattern and llama.cpp reports
            # "invalid split file name", failing to load a multi-shard model.
            # abspath only makes the path absolute and normalizes it (normpath),
            # preserving the symlink filename; it works on both Linux and Windows.
            return os.path.abspath(str(candidate))

    return normalized_text


class LlamaServerEngine(BaseEngine):
    """Llama Server inference engine (OpenAI-compatible API)."""

    def __init__(
        self,
        status_queue: Queue,
        data_queue: Queue,
        stop_event: EventClass,
        stop_generation_flag: EventClass,
    ) -> None:
        super().__init__(status_queue, data_queue, stop_event, stop_generation_flag)
        self.base_url: str = LLAMA_SERVER_URL
        self.api_key: str | None = LLAMA_SERVER_API_KEY
        self.timeout_sec: int = LLAMA_SERVER_TIMEOUT
        self.client: OpenAI | None = None
        self.served_model_name: str | None = None
        self.server_process: subprocess.Popen | None = None
        self.managed_process: bool = False
        self.last_start_error: str | None = None
        self._stdout_pump_thread: threading.Thread | None = None
        self._stderr_pump_thread: threading.Thread | None = None
        self._stderr_buffer_lock = threading.Lock()
        # Wide enough to hold one whole start, not just its tail. The buffer is cleared
        # at launch and _collect_layer_allocation_from_logs reads it once the server
        # answers, so everything printed in between has to survive. Measured at -lv 4 on
        # two models (25 and 37 layers): about 205 lines per start either way -- the
        # verbose output enumerates backends, not tensors -- with the load_tensors summary
        # some 64 lines before the server listens. 120 did hold both, with roughly 56 lines
        # to spare, which slot restore eats into and a multimodal load, with its second
        # model to report, could plausibly exhaust. Not measured there, so this is margin
        # rather than a fix: cheap, against a panel that is right only on the models it was
        # tried on. The other readers want a recent tail and do not mind a longer one.
        self._stderr_recent_lines = deque(maxlen=400)
        self._timing_lock = threading.Lock()
        self._active_timing_slot: int | None = None
        self._slot_timings: dict[int, dict[str, Any]] = {}
        self._trace_lock = threading.Lock()
        self._pending_request_ids = deque()
        self._request_trace: dict[str, dict[str, Any]] = {}
        self._task_to_request: dict[int, str] = {}
        self._last_runtime_error_signature: str | None = None
        self._served_model_capabilities: list[str] = []
        self._served_model_meta: dict[str, int] = {}
        self._served_context_length: int | None = None
        self._prefill_strategy: str = "cache_prompt"
        self._detected_mmproj_path: str | None = None

    def _pump_server_logs(self, stream: "IO[str] | None", is_stderr: bool = False) -> None:
        """Forward llama-server subprocess output to the current service logger."""
        if stream is None:
            return
        try:
            for line in iter(stream.readline, ""):
                txt = (line or "").rstrip()
                if not txt:
                    continue

                # Forward the raw line as-is so the main/service log sees llama-server's timing and slot messages
                if is_stderr:
                    with self._stderr_buffer_lock:
                        self._stderr_recent_lines.append(txt)
                    handle_server_log_line(self, txt)
                    logger.warning(f"[LlamaServer][stderr] {txt}")
                else:
                    logger.info(f"[LlamaServer][stdout] {txt}")
        except Exception as e:
            logger.debug(f"[LlamaServer] log pump stopped: {e}")
        finally:
            try:
                stream.close()
            except Exception:
                pass

    def _build_startup_error_summary(self, rc: int) -> str:
        """Extract the most user-helpful startup failure reason from recent stderr content."""
        with self._stderr_buffer_lock:
            lines = list(self._stderr_recent_lines)

        if not lines:
            return f"process exited with code {rc}"

        # Prefer lines matching explicit error keywords
        keywords = [
            "out of memory",
            "cudamalloc failed",
            "unable to allocate",
            "error loading model",
            "failed to load model",
            "failed to load",
            "main: exiting",
            "error",
            "failed",
        ]

        picked: list[str] = []
        for line in reversed(lines):
            low = line.lower()
            if any(k in low for k in keywords):
                picked.append(line)
            if len(picked) >= 6:
                break

        if not picked:
            picked = lines[-4:]

        picked.reverse()
        compact = " | ".join(picked)
        if len(compact) > 1800:
            compact = compact[-1800:]
        return f"process exited with code {rc}; stderr={compact}"

    def _recent_stderr_excerpt(self, max_lines: int = 12, max_chars: int = 2000) -> str:
        """Return a summary of recent stderr for runtime error diagnosis."""
        with self._stderr_buffer_lock:
            lines = list(self._stderr_recent_lines)

        if not lines:
            return ""

        excerpt = " | ".join(lines[-max(1, max_lines) :])
        if len(excerpt) > max_chars:
            excerpt = excerpt[-max_chars:]
        return excerpt

    def _is_runtime_oom_text(self, text: str | None) -> bool:
        low = (text or "").lower()
        keywords = [
            "out of memory",
            "cuda error: out of memory",
            "cudamalloc failed",
            "unable to allocate",
            "failed to allocate",
            "cuMemCreate",
            "ggml_abort",
            "cuda error",
        ]
        return any(k.lower() in low for k in keywords)

    def _build_openai_base_url(self) -> str:
        return f"{self.base_url}/v1"

    def _offload_target_is_intel_igpu(self) -> bool:
        """
        True when the GPU llama-server will offload to is an Intel integrated GPU.

        A pinned ``llama_server_device`` must resolve to exactly one adapter. Unpinned,
        llama.cpp picks for itself, so only a machine whose every GPU is an integrated
        Intel one counts; with a discrete card present the answer is False.
        """
        try:
            from ...utils.system_monitor import system_monitor
            from ..gguf_estimator import GgufMemoryEstimator

            resource = system_monitor.get_gpu_resource("usage")
            gpus = (
                list(resource.gpus)
                if getattr(resource, "available", False) and resource.gpus
                else []
            )
            readable = [
                (
                    g.name,
                    g.free_gb or 0.0,
                    bool(getattr(g, "is_integrated", False)),
                    getattr(g, "vendor", None),
                )
                for g in gpus
            ]
            if not readable:
                return False
            device = self.config.llama_server_device if self.config else None
            if device:
                binary = self.config.llama_server_binary if self.config else None
                target = GgufMemoryEstimator._pick_pinned_device(
                    device,
                    readable,
                    GgufMemoryEstimator._listing_for(device, binary),
                )
                return bool(target and target[2] and target[3] == "intel")
            return all(r[2] and r[3] == "intel" for r in readable)
        except Exception as e:
            logger.warning(
                f"[LlamaServer] Could not tell whether the offload target is an Intel iGPU: {e}"
            )
            return False

    def _discover_mmproj_file(self, model_file: str, extra_args: list[str]) -> str:
        """Auto-discover the matching multimodal projector file."""
        if self.config is None:
            return ""

        mmproj_path = self._resolve_local_path(self.config.llama_server_mmproj, prefer_hf_home=True)
        has_mmproj_arg = any(arg == "--mmproj" for arg in extra_args)
        if mmproj_path or has_mmproj_arg:
            return mmproj_path

        candidate_paths: list[str] = []

        def _push_candidate(path_value: str | None) -> None:
            path_text = str(path_value or "").strip()
            if not path_text:
                return
            norm_path = os.path.normpath(path_text)
            if norm_path not in candidate_paths:
                candidate_paths.append(norm_path)

        def _push_mmproj_files_from_dir(dir_path: str | None) -> None:
            dir_text = str(dir_path or "").strip()
            if not dir_text or not os.path.isdir(dir_text):
                return

            try:
                candidates = [
                    os.path.join(dir_text, fname)
                    for fname in os.listdir(dir_text)
                    if "mmproj" in fname.lower() and fname.lower().endswith(".gguf")
                ]
            except OSError as exc:
                logger.debug(f"[LlamaServer] Failed to scan mmproj candidates in {dir_text}: {exc}")
                return

            def _rank_candidate(path_value: str) -> tuple[int, int, str]:
                name = os.path.basename(path_value).lower()
                return (
                    0 if "bf16" in name else 1,
                    0 if "f16" in name else 1,
                    name,
                )

            for candidate in sorted(candidates, key=_rank_candidate):
                _push_candidate(candidate)

        model_path = Path(model_file)
        search_dirs = [model_path.parent]
        if model_path.parent != model_path.parent.parent:
            search_dirs.append(model_path.parent.parent)

        for search_dir in search_dirs:
            _push_mmproj_files_from_dir(str(search_dir))

        model_name = (self.config.model_name or "").strip()
        if "/" in model_name:
            repo_cache_dir_name = f"models--{model_name.replace('/', '--')}"
            hub_roots: list[Path] = [
                parent for parent in model_path.parents if parent.name == "hub"
            ]

            hf_home = os.getenv("HF_HOME", "").strip()
            if hf_home:
                hub_candidate = Path(hf_home) / "hub"
                if hub_candidate not in hub_roots:
                    hub_roots.append(hub_candidate)

            for hub_root in hub_roots:
                snapshot_glob = hub_root / repo_cache_dir_name / "snapshots" / "*"
                for snapshot_dir in sorted(glob.glob(str(snapshot_glob))):
                    _push_mmproj_files_from_dir(snapshot_dir)

        for candidate in candidate_paths:
            if os.path.isfile(candidate):
                logger.info(f"[LlamaServer] Auto-discovered mmproj file: {candidate}")
                return candidate

        return ""

    def _recreate_client(self) -> None:
        self.client = OpenAI(
            base_url=self._build_openai_base_url(),
            api_key=self.api_key or "EMPTY",
        )

    def _list_models(self, timeout_sec: float = 5.0) -> list[str]:
        if self.client is None:
            self._recreate_client()
        if self.client is None:
            raise RuntimeError("OpenAI client not initialized")

        response = self.client.models.list(timeout=max(0.2, float(timeout_sec)))
        return [str(item.id) for item in getattr(response, "data", []) if getattr(item, "id", None)]

    def _probe_server_alive(self, timeout_sec: float = 1.0) -> bool:
        try:
            self._list_models(timeout_sec=timeout_sec)
            return True
        except (APIError, OSError, RuntimeError, ValueError, TypeError):
            pass

        return False

    def build_runtime_error_payload(self, exc: Exception) -> dict[str, Any]:
        """Convert a llama-server runtime exception into a structured, cross-process error."""
        raw_error = str(exc).strip() or exc.__class__.__name__
        stderr_excerpt = self._recent_stderr_excerpt()
        combined_text = f"{raw_error}\n{stderr_excerpt}" if stderr_excerpt else raw_error
        combined_low = combined_text.lower()

        exit_code: int | None = None
        if self.managed_process and self.server_process is not None:
            try:
                exit_code = self.server_process.poll()
            except Exception:
                exit_code = None

        disconnected = any(
            marker in combined_low
            for marker in [
                "server disconnected without sending a response",
                "remoteprotocolerror",
                "connection reset",
                "broken pipe",
                "connection aborted",
            ]
        )
        is_oom = self._is_runtime_oom_text(combined_text)
        server_alive = self._probe_server_alive(timeout_sec=0.6)
        fatal = bool(exit_code is not None or is_oom or (disconnected and not server_alive))

        if is_oom:
            error_type = "LlamaServerOOM"
        elif exit_code is not None:
            error_type = "LlamaServerProcessExited"
        elif disconnected and not server_alive:
            error_type = "LlamaServerDisconnected"
        else:
            error_type = exc.__class__.__name__ or "LlamaServerRuntimeError"

        parts: list[str] = []
        if exit_code is not None:
            parts.append(f"llama-server process exited with code {exit_code}")
        parts.append(raw_error)
        if stderr_excerpt and (fatal or is_oom or disconnected):
            parts.append(f"recent_stderr={stderr_excerpt}")

        error_message = "; ".join([p for p in parts if p]) or raw_error

        return {
            "error": error_message,
            "error_type": error_type,
            "error_traceback": stderr_excerpt or None,
            "is_oom": is_oom,
            "recoverable": False,
            "fatal": fatal,
            "process_alive": server_alive,
        }

    def report_runtime_error(self, error_payload: dict[str, Any]) -> None:
        """Publish a fatal runtime error to status_queue so /inference/error_details can read it."""
        if not isinstance(error_payload, dict) or not error_payload.get("fatal"):
            return

        signature = "|".join(
            [
                str(error_payload.get("error_type") or ""),
                str(error_payload.get("error") or ""),
            ]
        )
        if signature and signature == self._last_runtime_error_signature:
            return
        self._last_runtime_error_signature = signature or None

        try:
            self.status_queue.put(
                {
                    "status": "error",
                    "error": error_payload.get("error"),
                    "error_type": error_payload.get("error_type"),
                    "error_traceback": error_payload.get("error_traceback"),
                    "is_oom": error_payload.get("is_oom", False),
                }
            )
        except Exception as e:
            logger.debug(f"[LlamaServer] failed to publish runtime error status: {e}")

    def _normalize_base_url(self, raw_url: str | None) -> str:
        url = (raw_url or "").strip() or LLAMA_SERVER_URL
        normalized = url.rstrip("/")
        if normalized.endswith("/v1"):
            normalized = normalized[:-3].rstrip("/")
        return normalized

    def _resolve_model_name(self) -> str:
        if self.served_model_name:
            return self.served_model_name
        if self.config is None:
            return ""
        return (self.config.llama_server_model or self.config.model_name or "").strip()

    def _resolve_served_model_name(self, timeout_sec: float = 5.0) -> str:
        preferred = self._resolve_model_name()
        model_ids = self._list_models(timeout_sec=timeout_sec)

        if preferred and preferred in model_ids:
            return preferred
        if model_ids:
            return model_ids[0]
        return preferred

    def _resolve_local_path(self, raw_path: str | None, *, prefer_hf_home: bool = True) -> str:
        """Resolve a local file path, supporting relative paths and the HF_HOME directory."""
        return resolve_local_model_path(raw_path, prefer_hf_home=prefer_hf_home)

    def _resolve_model_file(self) -> str:
        if self.config is None:
            return ""
        candidate = (self.config.model_path or self.config.model_name or "").strip()
        if not candidate:
            return ""
        resolved = self._resolve_local_path(candidate, prefer_hf_home=True)
        # If the resolved path is a directory (e.g. the frontend passes the
        # "UD-Q2_K_XL" shard folder under a snapshot), auto-select the GGUF
        # entry-point file to feed to llama-server -m.
        if resolved and os.path.isdir(resolved):
            resolved = self._select_gguf_from_dir(resolved)
        return resolved

    def _select_gguf_from_dir(self, dir_path: str) -> str:
        """
        Select the GGUF entry-point file for llama-server from a directory.

        - Multi-shard model: return the "first shard" (``*-00001-of-000NN.gguf``);
          llama.cpp auto-loads the remaining shards from this filename pattern.
        - Single-file model: return the sole ``*.gguf``.
        - When it cannot be determined unambiguously: return the directory as-is
          so the upstream llama-server surfaces a clear load error.

        Paths are built with os.listdir + os.path.join and extension matching is
        case-insensitive, so it works on both Linux (case-sensitive) and Windows
        (case-insensitive).
        """
        try:
            gguf_files = [name for name in os.listdir(dir_path) if name.lower().endswith(".gguf")]
        except OSError as exc:
            logger.debug(f"[LlamaServer] Failed to scan gguf files in {dir_path}: {exc}")
            return dir_path

        if not gguf_files:
            return dir_path

        # Multi-shard: pick the first shard (-00001-of-000NN.gguf); only shard #1 matches this pattern
        first_shard_re = re.compile(r"-0*1-of-\d+\.gguf$", re.IGNORECASE)
        first_shards = sorted(name for name in gguf_files if first_shard_re.search(name))
        if first_shards:
            chosen = os.path.join(dir_path, first_shards[0])
            logger.info(f"[LlamaServer] Directory model path -> first shard: {chosen}")
            return chosen

        # Single-file GGUF
        if len(gguf_files) == 1:
            chosen = os.path.join(dir_path, gguf_files[0])
            logger.info(f"[LlamaServer] Directory model path -> single gguf: {chosen}")
            return chosen

        # Multiple .gguf files but no shard pattern; cannot decide safely -> fall back to the directory and let llama-server report a clear error
        logger.warning(
            f"[LlamaServer] Multiple non-sharded gguf files in {dir_path}; "
            "cannot pick unambiguously, leaving directory as-is"
        )
        return dir_path

    def _resolve_slot_save_path(self, model_file: str) -> str:
        """Return the llama-server slot persistence directory, defaulting to the model's directory."""
        model_dir = os.path.dirname(model_file or "")
        if model_dir and os.path.isdir(model_dir):
            return model_dir
        return ""

    def _build_server_url(self, path: str) -> str:
        return f"{self.base_url.rstrip('/')}{path}"

    def _request_server_json(
        self, method: str, path: str, payload: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        data = None
        req = urllib_request.Request(  # noqa: S310 - URL is the local llama server started by this service, not arbitrary input
            self._build_server_url(path), method=method.upper()
        )
        req.add_header("Content-Type", "application/json")
        if self.api_key:
            req.add_header("Authorization", f"Bearer {self.api_key}")

        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        try:
            with urllib_request.urlopen(  # noqa: S310 - same as above, a controlled local server URL
                req, data=data, timeout=max(1.0, float(self.timeout_sec))
            ) as resp:
                body = resp.read().decode("utf-8", errors="ignore").strip()
        except urllib_error.HTTPError as e:
            body = e.read().decode("utf-8", errors="ignore").strip()
            detail = body or str(e)
            raise RuntimeError(f"HTTP {e.code}: {detail}") from e

        if not body:
            return {}
        try:
            return json.loads(body)
        except json.JSONDecodeError:
            return {"raw": body}

    def _matching_model_entries(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        """
        Return every entry describing the served model in a `/v1/models` payload.

        llama-server answers with two parallel blocks for the SAME model: ``data[]``
        (OpenAI shape) carries ``meta``, ``models[]`` (Ollama shape) carries
        ``capabilities``. Neither is a superset, so stopping at the first name match
        drops whatever the other block held.

        Returns the matching entries, or every entry when the name matches none.
        """
        candidates: list[dict[str, Any]] = []
        for key in ("data", "models"):
            values = payload.get(key)
            if isinstance(values, list):
                candidates.extend(item for item in values if isinstance(item, dict))

        preferred_names = {
            str(self.served_model_name or "").strip(),
            str(self._resolve_model_name() or "").strip(),
        }
        preferred_names.discard("")

        matched = [
            item
            for item in candidates
            if preferred_names.intersection(
                name
                for name in (
                    str(item.get("id") or "").strip(),
                    str(item.get("name") or "").strip(),
                    str(item.get("model") or "").strip(),
                )
                if name
            )
        ]

        # Falling back to every candidate is safe here: llama-server serves exactly
        # one model, so the blocks can only ever describe that same model under a
        # name we failed to match (e.g. an alias the server rewrote).
        return matched or candidates

    def _refresh_served_model_capabilities(self) -> list[str]:
        """Read the served model's capabilities and file metadata from `/v1/models`."""
        try:
            payload = self._request_server_json("GET", "/v1/models")
        except Exception as e:
            logger.warning(f"[LlamaServer] failed to fetch model capabilities: {e}")
            self._served_model_capabilities = []
            self._served_model_meta = {}
            return self._served_model_capabilities

        capabilities: list[str] = []
        meta: dict[str, Any] = {}

        for entry in self._matching_model_entries(payload):
            entry_meta = entry.get("meta") if isinstance(entry.get("meta"), dict) else None
            if entry_meta:
                meta.update(entry_meta)

            raw_caps = entry.get("capabilities")
            if not isinstance(raw_caps, list) and entry_meta:
                raw_caps = entry_meta.get("capabilities")
            if isinstance(raw_caps, list):
                for value in raw_caps:
                    tag = str(value).strip().lower()
                    if tag and tag not in capabilities:
                        capabilities.append(tag)

        self._served_model_capabilities = capabilities
        self._served_model_meta = normalize_llama_model_meta(meta)
        logger.info(
            f"[LlamaServer] served model capabilities={capabilities} meta={self._served_model_meta}"
        )
        return capabilities

    def _refresh_served_props(self) -> None:
        """
        Read the window this load actually serves, and its modalities, from `/props`.

        `/v1/models` cannot answer either question: its ``meta`` block carries only the
        model's own properties (``n_ctx_train`` and friends), never the runtime window.
        ``/props`` does, and reports the number already in the form callers need:
        ``default_generation_settings.n_ctx`` is llama.cpp's *per-slot* context, i.e.
        already divided by ``-np`` and already capped to ``n_ctx_train``. Deriving it
        instead from the requested ``-c`` gets all three of those wrong -- a ``-c`` in
        ``llama_server_extra_args`` overrides ours, ``-c 0`` means "use n_ctx_train",
        and an oversized ``-c`` is silently capped.

        Best-effort: a server too old to serve ``/props``, or one running in router
        mode (which answers with a placeholder ``n_ctx`` of 0), simply leaves the
        window unknown, and the caller falls back to reporting nothing.
        """
        self._served_context_length = None
        try:
            payload = self._request_server_json("GET", "/props")
        except Exception as e:
            logger.warning(f"[LlamaServer] failed to fetch /props: {e}")
            return

        settings = payload.get("default_generation_settings")
        raw_n_ctx = settings.get("n_ctx") if isinstance(settings, dict) else None
        if isinstance(raw_n_ctx, int) and not isinstance(raw_n_ctx, bool) and raw_n_ctx > 0:
            self._served_context_length = raw_n_ctx

        # Modalities are the authoritative multimodal signal; capabilities only ever
        # say "multimodal", never which kind. Additive, so mmproj detection still works.
        modalities = payload.get("modalities")
        if isinstance(modalities, dict):
            for tag in ("vision", "audio"):
                if modalities.get(tag) and tag not in self._served_model_capabilities:
                    self._served_model_capabilities.append(tag)

        logger.info(
            "[LlamaServer] served window n_ctx=%s total_slots=%s modalities=%s",
            self._served_context_length,
            payload.get("total_slots"),
            modalities if isinstance(modalities, dict) else "unreported",
        )

    def _is_multimodal_model(self) -> bool:
        if any(cap == "multimodal" for cap in self._served_model_capabilities):
            return True
        if self._detected_mmproj_path:
            return True
        if self.config is not None and (self.config.llama_server_mmproj or "").strip():
            return True

        with self._stderr_buffer_lock:
            lines = list(self._stderr_recent_lines)

        for raw in reversed(lines):
            line = (raw or "").lower()
            if (
                "loaded multimodal model" in line
                or "projector:" in line
                or "vision hparams" in line
            ):
                return True

        return False

    def _build_slot_cache_filename(self, slot_id: int) -> str:
        model_file = self._resolve_model_file()
        model_name = os.path.splitext(os.path.basename(model_file or "model"))[0] or "model"
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", model_name).strip("._") or "model"
        return f"{safe_name}.slot-{slot_id}.bin"

    def _save_slot_cache(self, slot_id: int) -> bool:
        filename = self._build_slot_cache_filename(slot_id)
        try:
            payload = self._request_server_json(
                "POST", f"/slots/{slot_id}?action=save", {"filename": filename}
            )
            logger.info(
                f"[LlamaServer] saved slot cache: slot={slot_id}, filename={filename}, result={payload}"
            )
            return True
        except Exception as e:
            logger.warning(
                f"[LlamaServer] save slot cache failed: slot={slot_id}, filename={filename}, error={e}"
            )
            return False

    def _restore_slot_cache(self, slot_id: int) -> bool:
        filename = self._build_slot_cache_filename(slot_id)
        try:
            payload = self._request_server_json(
                "POST", f"/slots/{slot_id}?action=restore", {"filename": filename}
            )
            logger.info(
                f"[LlamaServer] restored slot cache: slot={slot_id}, filename={filename}, result={payload}"
            )
            return True
        except Exception as e:
            logger.warning(
                f"[LlamaServer] restore slot cache failed: slot={slot_id}, filename={filename}, error={e}"
            )
            return False

    def _restore_slot_caches(self) -> dict[str, Any]:
        total_slots = (
            max(1, int(self.config.llama_server_np or 1)) if self.config is not None else 1
        )
        restored_slots: list[int] = [
            slot_id for slot_id in range(total_slots) if self._restore_slot_cache(slot_id)
        ]
        return {
            "restored": len(restored_slots),
            "total": total_slots,
            "slots": restored_slots,
        }

    def _save_slot_caches(self) -> dict[str, Any]:
        total_slots = (
            max(1, int(self.config.llama_server_np or 1)) if self.config is not None else 1
        )
        saved_slots: list[int] = [
            slot_id for slot_id in range(total_slots) if self._save_slot_cache(slot_id)
        ]
        return {
            "saved": len(saved_slots),
            "total": total_slots,
            "slots": saved_slots,
        }

    def _wait_server_ready(self, timeout_sec: int) -> bool:
        deadline = time.time() + max(1, timeout_sec)
        while time.time() < deadline:
            # If it's a managed subprocess, first check whether it exited early
            if self.managed_process and self.server_process is not None:
                rc = self.server_process.poll()
                if rc is not None:
                    self.last_start_error = self._build_startup_error_summary(rc)
                    logger.error(
                        f"[LlamaServer] managed subprocess exited early with code {rc}. {self.last_start_error}"
                    )
                    return False

            try:
                self._list_models(timeout_sec=2.0)
                return True
            except (APIError, OSError, RuntimeError, ValueError, TypeError):
                pass

            time.sleep(0.5)

        return False

    def _collect_layer_allocation_from_logs(self) -> dict[str, Any]:
        """
        Derive layer allocation from the llama-server `load_tensors` logs.

        The goal is to match the output format of the old local GGUF engine:
        - `device_map_summary`: `GPU: x layers, CPU: y layers`
        - `total_modules`: total number of layers
        - `layer_lines`: `Layers a-b -> GPU/CPU`
        """
        with self._stderr_buffer_lock:
            lines = list(self._stderr_recent_lines)

        total_layers: int | None = None
        gpu_layers: int | None = None
        repeating_gpu_layers: int | None = None
        output_layer_on_gpu = False
        memory_usage: dict[str, Any] = {}

        for raw in lines:
            line = (raw or "").strip()
            low = line.lower()

            # e.g. load_tensors: offloaded 5/37 layers to GPU
            m_offloaded = re.search(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers\s+to\s+gpu", low)
            if m_offloaded:
                try:
                    gpu_layers = int(m_offloaded.group(1))
                    total_layers = int(m_offloaded.group(2))
                except Exception:
                    pass

            # e.g. load_tensors: offloading 4 repeating layers to GPU
            m_repeating = re.search(r"offloading\s+(\d+)\s+repeating\s+layers\s+to\s+gpu", low)
            if m_repeating:
                try:
                    repeating_gpu_layers = int(m_repeating.group(1))
                except Exception:
                    pass

            # e.g. load_tensors: offloading output layer to GPU
            if "offloading output layer to gpu" in low:
                output_layer_on_gpu = True

            # e.g.
            # load_tensors:   CPU_Mapped model buffer size = 62328.33 MiB
            # load_tensors:        CUDA0 model buffer size =  7784.52 MiB
            m_buf = re.search(
                r"load_tensors:\s*([A-Za-z0-9_]+)\s+model\s+buffer\s+size\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*MiB",
                line,
            )
            if m_buf:
                dev_name = m_buf.group(1)
                mib_val = float(m_buf.group(2))
                memory_usage[dev_name] = {
                    "mib": mib_val,
                    "gb": round(mib_val / 1024.0, 2),
                }

        # When parsing fails, fall back to the original info
        if total_layers is None or gpu_layers is None:
            return {
                "device": "llama-server",
                "device_map_summary": "remote: llama-server",
                "total_modules": None,
                "layer_lines": [],
                "memory_usage": memory_usage or None,
            }

        total_layers = max(0, total_layers)
        gpu_layers = max(0, min(gpu_layers, total_layers))

        # Summary format consistent with the old local GGUF engine
        if total_layers == 0:
            device_label = "llama-server"
            device_summary = "remote: llama-server"
            layer_lines: list[str] = []
        elif gpu_layers >= total_layers:
            device_label = "GPU (Full)"
            device_summary = f"GPU: {total_layers}/{total_layers} layers (100%)"
            layer_lines = [f"Layers 0-{total_layers - 1} -> GPU"]
        elif gpu_layers == 0:
            device_label = "CPU"
            device_summary = f"CPU: {total_layers}/{total_layers} layers (100%)"
            layer_lines = [f"Layers 0-{total_layers - 1} -> CPU"]
        else:
            cpu_layers = total_layers - gpu_layers
            device_label = "Mixed"
            device_summary = f"GPU: {gpu_layers} layers, CPU: {cpu_layers} layers"

            # If the logs show a "repeating + output" distribution, prefer reflecting the more accurate allocation
            if (
                isinstance(repeating_gpu_layers, int)
                and repeating_gpu_layers >= 0
                and output_layer_on_gpu
                and total_layers >= 2
                and repeating_gpu_layers + 1 == gpu_layers
            ):
                rep = min(repeating_gpu_layers, total_layers - 1)
                layer_lines = []
                if rep > 0:
                    layer_lines.append(f"Layers 0-{rep - 1} -> GPU")
                if rep <= total_layers - 2:
                    layer_lines.append(f"Layers {rep}-{total_layers - 2} -> CPU")
                layer_lines.append(f"Layers {total_layers - 1}-{total_layers - 1} -> GPU")
            else:
                # Fallback: use the same contiguous-split representation
                layer_lines = [
                    f"Layers 0-{gpu_layers - 1} -> GPU",
                    f"Layers {gpu_layers}-{total_layers - 1} -> CPU",
                ]

        return {
            "device": device_label,
            "device_map_summary": device_summary,
            "total_modules": total_layers,
            "layer_lines": layer_lines,
            "memory_usage": memory_usage or None,
        }

    @staticmethod
    def _torch_lib_dir() -> str | None:
        """
        Locate torch's lib directory, which is where the CUDA runtime DLLs live on Windows.

        Resolved from the imported torch rather than from a guessed venv layout, so it stays
        correct under UV_PROJECT_ENVIRONMENT or any other interpreter the service runs under.
        Returns None when torch is absent or ships no such directory - a CPU-only or Vulkan
        llama does not need it, so that is not an error.
        """
        try:
            import torch
        except ImportError:
            return None
        lib = os.path.join(os.path.dirname(os.path.abspath(torch.__file__)), "lib")
        return lib if os.path.isdir(lib) else None

    def _start_managed_server(self) -> None:
        if self.config is None:
            raise RuntimeError("Engine config not initialized")

        model_file = self._resolve_model_file()
        if not model_file:
            raise RuntimeError(
                "llama-server auto-start requires model_path (or model_name as local gguf path)"
            )

        if not os.path.exists(model_file):
            raise RuntimeError(f"llama model file not found: {model_file}")

        binary = effective_llama_binary(self.config.llama_server_binary).strip()

        if not os.path.isfile(binary):
            raise RuntimeError(f"llama-server binary not found: {binary}")
        if not os.access(binary, os.X_OK):
            raise RuntimeError(f"llama-server binary is not executable: {binary}")

        binary_dir = os.path.dirname(binary) or "."

        # In some environments the subprocess cannot find the sibling/adjacent lib dir; adding LD_LIBRARY_PATH improves stability
        env = os.environ.copy()
        ld_paths: list[str] = []
        if os.path.isdir(binary_dir):
            ld_paths.append(binary_dir)
            maybe_lib_dir = os.path.abspath(os.path.join(binary_dir, "..", "lib"))
            if os.path.isdir(maybe_lib_dir):
                ld_paths.append(maybe_lib_dir)

        old_ld = env.get("LD_LIBRARY_PATH", "")
        if ld_paths:
            prefix = ":".join(ld_paths)
            env["LD_LIBRARY_PATH"] = f"{prefix}:{old_ld}" if old_ld else prefix

        # Windows: ggml-cuda.dll imports cublas64_<major>.dll, which in turn needs
        # cublasLt64_<major>.dll. Both ship inside torch's +cuXXX wheels, which this project
        # already installs, so pointing at torch/lib lets the CUDA backend resolve without the
        # CUDA Toolkit and without the 372MB cudart archive from llama.cpp's releases. Verified
        # on the real offload workload, not just the device probe. LD_LIBRARY_PATH above already
        # covers Linux, where the build links against the system CUDA anyway.
        if os.name == "nt":
            torch_lib = self._torch_lib_dir()
            if torch_lib:
                env["PATH"] = f"{torch_lib}{os.pathsep}{env.get('PATH', '')}"

        host = self.config.llama_server_host
        port = self.config.llama_server_port

        # The official prebuilt binary (ggml-org/llama-install.sh) is a unified
        # `llama` that needs a `serve` subcommand; the source-built `llama-server`
        # takes its args directly. Detect by filename (all its args are identical).
        is_unified = "server" not in os.path.basename(binary).lower()

        cmd: list[str] = [binary]
        if is_unified:
            cmd.append("serve")
        cmd += [
            "-m",
            model_file,
            "--host",
            str(host),
            "--port",
            str(port),
            "-np",
            str(self.config.llama_server_np),
            "-c",
            str(self.config.n_ctx),
            "-b",
            str(self.config.n_batch),
            "--alias",
            "trusta-ast-default",
            # llama.cpp prints load_tensors' offload summary and per-device buffer sizes
            # at verbosity 4; its default is 3. _derive_layer_allocation below reads
            # exactly those lines to build the layer split this service reports, so at the
            # default it matched nothing and every load fell back to "remote:
            # llama-server", with no layer count and no memory figures -- a display that
            # had quietly stopped working rather than one that was never written.
            # Measured on both pins: b11701 and b11960 each accept the flag and each
            # withhold the lines without it. llama_server_extra_args come last, so a
            # request that wants a quieter server can still lower this.
            "-lv",
            "4",
        ]

        # Kept to this service. Bound to loopback, llama-server is still reachable from
        # every web page open in a browser here: it allows any origin by default, and
        # reads a body as JSON whatever its content type, so a page can drive it without
        # being allowed to read the answer. The key -- one this service made up, see
        # settings.LLAMA_SERVER_API_KEY -- turns those requests away; the origin list
        # keeps pages from reading anything that does not need one. Both are refused in
        # llama_server_extra_args, which come last and would otherwise win.
        if self.api_key:
            cmd.extend(["--api-key", self.api_key])
        # One origin: llama-server sends the value back as it is rather than matching
        # the request against a list -- checked, it answered every origin with the whole
        # comma-separated string, a header no browser accepts.
        cmd.extend(["--cors-origins", local_service_origins()[0]])

        if self.config.n_gpu_layers is not None:
            cmd.extend(["-ngl", str(self.config.n_gpu_layers)])

        # MoE expert offload. Emitted before extra_args so an explicit -ncmoe in
        # llama_server_extra_args still wins, matching how llama-server treats
        # repeated flags (last one applies).
        n_cpu_moe = getattr(self.config, "n_cpu_moe", 0) or 0
        if n_cpu_moe > 0:
            cmd.extend(["-ncmoe", str(n_cpu_moe)])

        # Pin the offload device when configured (e.g. Vulkan1 for the Intel GPU
        # on a machine that also has an NVIDIA card, which Vulkan would otherwise
        # pick first). Source-built single-backend binaries can ignore this.
        if self.config.llama_server_device:
            cmd.extend(["--device", self.config.llama_server_device])

        extra_args = [str(x) for x in (self.config.llama_server_extra_args or []) if str(x).strip()]
        extra_args = translate_legacy_load_flags(extra_args, binary_has_load_mode(binary))
        has_slot_save_path_arg = any(arg == "--slot-save-path" for arg in extra_args)

        if not has_slot_save_path_arg:
            slot_save_path = self._resolve_slot_save_path(model_file)
            if slot_save_path:
                extra_args.extend(["--slot-save-path", slot_save_path])
                logger.info(f"[LlamaServer] Auto-enabled slot save path: {slot_save_path}")

        mmproj_path = self._discover_mmproj_file(model_file, extra_args)
        has_mmproj_arg = any(arg == "--mmproj" for arg in extra_args)

        if mmproj_path and not has_mmproj_arg:
            if not os.path.isfile(mmproj_path):
                raise RuntimeError(f"llama mmproj file not found: {mmproj_path}")
            self._detected_mmproj_path = mmproj_path
            cmd.extend(["--mmproj", mmproj_path])

        # Pin jinja templating: thinking control (chat_template_kwargs.
        # enable_thinking) and reasoning_content extraction need the GGUF's
        # jinja chat template. Recent llama-server builds default to --jinja
        # but older ones do not; pass it explicitly unless the user overrides
        # via extra_args (a later --no-jinja would win anyway).
        if not any(arg in ("--jinja", "--no-jinja") for arg in extra_args):
            cmd.append("--jinja")

        # F-0095: on an Intel integrated GPU, llama.cpp puts the experts kept on the
        # CPU (-ncmoe) into its Vulkan_Host buffer, which on shared memory is GPU
        # memory too, so -ncmoe saved nothing (GPUActive 23.4 GB against 13.2 GB
        # estimated). --no-host keeps them in ordinary memory and --no-repack avoids a
        # second copy. Added only when the offload target is known to be an Intel iGPU
        # and the user has not written the flag themselves.
        if n_cpu_moe > 0 and self._offload_target_is_intel_igpu():
            added = [f for f in ("--no-host", "--no-repack") if f not in extra_args]
            if added:
                cmd.extend(added)
                logger.info(
                    f"[LlamaServer] Intel iGPU with -ncmoe {n_cpu_moe}: added {' '.join(added)}"
                )

        if extra_args:
            cmd.extend(extra_args)

        logger.info(f"[LlamaServer] Starting managed subprocess: {' '.join(cmd)}")
        self.last_start_error = None
        with self._stderr_buffer_lock:
            self._stderr_recent_lines.clear()
        self.server_process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            # llama-server writes UTF-8: the model path, general.name, the chat template.
            # Read in the Windows codepage, the first such line raised in the log pump,
            # which then closed the pipe -- every later line was lost without a word.
            encoding="utf-8",
            errors="replace",
            cwd=binary_dir if os.path.isdir(binary_dir) else None,
            env=env,
        )
        self.managed_process = True
        self._report_server_started()

        # Start log-forwarding threads to avoid PIPE blocking and surface llama-server logs in the service log
        self._stdout_pump_thread = threading.Thread(
            target=self._pump_server_logs,
            args=(self.server_process.stdout, False),
            daemon=True,
        )
        self._stderr_pump_thread = threading.Thread(
            target=self._pump_server_logs,
            args=(self.server_process.stderr, True),
            daemon=True,
        )
        self._stdout_pump_thread.start()
        self._stderr_pump_thread.start()

    def _report_server_started(self) -> None:
        """
        Tell the API process which llama-server this worker started.

        The server is a child of the worker, not part of it: a worker that is terminated
        (force_cleanup_gpu, a crash, a kill) never runs unload(), and the server stays
        behind with its port and the model in memory. The API process stops whatever is
        left once the worker is gone, and needs the PID and start time to know it is still
        this server. The server shares the worker's session, so only the process tree is
        stopped (own_session False).
        """
        try:
            pid = self.server_process.pid  # type: ignore[union-attr]
            create_time = process_identity(pid)
        except (AttributeError, TypeError):
            return  # already gone: nothing to leave behind
        if create_time is None:
            return
        self.status_queue.put(
            {
                "status": "server_started",
                "pid": pid,
                "create_time": create_time,
                "own_session": False,
            }
        )

    def _drain_log_pump_threads(self, timeout: float = 2.0) -> None:
        for attr_name in ("_stdout_pump_thread", "_stderr_pump_thread"):
            thread = getattr(self, attr_name, None)
            if thread is None:
                continue
            if thread.is_alive():
                thread.join(timeout=timeout)
                if thread.is_alive():
                    logger.warning(
                        f"[LlamaServer] log pump thread still alive after join: {attr_name}"
                    )
            setattr(self, attr_name, None)

    def _wait_for_server_shutdown(
        self, timeout_sec: float = 5.0, poll_interval: float = 0.2
    ) -> bool:
        deadline = time.time() + max(0.0, timeout_sec)
        while time.time() < deadline:
            if not self._probe_server_alive(timeout_sec=0.5):
                return True
            time.sleep(poll_interval)
        return not self._probe_server_alive(timeout_sec=0.5)

    def _stop_managed_server(self) -> None:
        if not self.managed_process or self.server_process is None:
            return

        proc = self.server_process
        self.server_process = None
        self.managed_process = False

        if proc.poll() is not None:
            self._drain_log_pump_threads()
            return

        try:
            proc.terminate()
            proc.wait(timeout=5)
            logger.info("[LlamaServer] managed subprocess terminated")
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=3)
                logger.info("[LlamaServer] managed subprocess killed")
            except Exception as e:
                logger.warning(f"[LlamaServer] failed to stop managed subprocess: {e}")

        self._drain_log_pump_threads()

        if not self._wait_for_server_shutdown(timeout_sec=5.0):
            logger.warning(
                f"[LlamaServer] server endpoint still reachable after managed subprocess stop: {self.base_url}"
            )
        else:
            logger.info("[LlamaServer] server endpoint is down after managed subprocess stop")

    def load_model(self, config: InferenceConfig) -> None:
        """Connect to (or auto-start) the llama-server and await readiness."""
        self.config = config
        if config.llama_server_url and config.llama_server_url.strip():
            self.base_url = self._normalize_base_url(config.llama_server_url)
        else:
            self.base_url = self._normalize_base_url(
                f"http://{config.llama_server_host}:{config.llama_server_port}"
            )
        self.api_key = config.llama_server_api_key or LLAMA_SERVER_API_KEY
        self.timeout_sec = config.llama_server_timeout or LLAMA_SERVER_TIMEOUT
        self.served_model_name = None
        self._recreate_client()

        logger.info(f"[Worker] Initializing llama-server engine: {self.base_url}")

        # On each load, first ensure there is no leftover subprocess
        self._stop_managed_server()

        # Dynamic mode: the engine starts/manages the subprocess
        if config.llama_server_auto_start:
            self._start_managed_server()

        # Wait for the service to become available (whether self-started or an external existing service)
        if not self._wait_server_ready(timeout_sec=config.llama_server_health_timeout):
            self._stop_managed_server()
            detail = f"; startup_error={self.last_start_error}" if self.last_start_error else ""
            raise RuntimeError(
                f"Failed to connect llama-server at {self.base_url} within {config.llama_server_health_timeout}s{detail}"
            )

        self.served_model_name = self._resolve_served_model_name(timeout_sec=5.0)
        self._refresh_served_model_capabilities()
        # Must follow the /v1/models probe: it folds the reported modalities into the
        # capability list that probe just rebuilt.
        self._refresh_served_props()
        capabilities = list(self._served_model_capabilities)
        slot_restore_summary = {"restored": 0, "total": 0, "slots": []}

        if self._is_multimodal_model():
            self._prefill_strategy = "cache_prompt"
            logger.info("[LlamaServer] multimodal model detected, using cache_prompt route")
        else:
            self._prefill_strategy = "slot"
            slot_restore_summary = self._restore_slot_caches()
            logger.info(
                f"[LlamaServer] text model detected, using slot route; restore summary={slot_restore_summary}"
            )

        allocation = self._collect_layer_allocation_from_logs()

        self.status_queue.put(
            {
                "status": "ready",
                "config": config.model_dump(),
                "device": allocation.get("device"),
                "device_map_summary": allocation.get("device_map_summary"),
                "total_modules": allocation.get("total_modules"),
                "layer_lines": allocation.get("layer_lines"),
                "memory_usage": allocation.get("memory_usage"),
                "llama_capabilities": capabilities,
                "llama_model_meta": self._served_model_meta,
                "served_context_length": self._served_context_length,
                "prefill_strategy": self._prefill_strategy,
                "slot_restore_summary": slot_restore_summary,
            }
        )

    # NOTE: generate() / generate_stream() intentionally removed — llama-server
    # is served directly over async HTTP from the main process (see
    # service/inference/async_server_client.py), never through the worker.
    # The BaseEngine defaults emit a clear error if this is ever misrouted.

    def unload(self) -> None:
        """Persist slot caches, stop the managed server, and reset state."""
        if not self._is_multimodal_model():
            slot_save_summary = self._save_slot_caches()
            logger.info(f"[LlamaServer] slot save summary before unload: {slot_save_summary}")

        # If in self-start mode, this stops the subprocess
        self._stop_managed_server()
        self.client = None
        self.served_model_name = None
        self._served_model_capabilities = []
        self._served_model_meta = {}
        self._served_context_length = None
        self._prefill_strategy = "cache_prompt"
        self._detected_mmproj_path = None
        self.config = None
        self.stop_generation_flag.clear()
        self.status_queue.put(
            {
                "status": "unloaded",
                "message": "llama-server engine unloaded",
            }
        )
        logger.info("[LlamaServer] engine unload completed after managed server shutdown")

    def apply_chat_template(self, request: dict[str, Any]) -> None:
        """Pass messages through unchanged (llama-server templates them itself)."""
        # llama-server receives messages directly; no local tokenizer template needed
        request_id = request.get("request_id")
        messages = request.get("messages", [])
        try:
            self.data_queue.put(
                {
                    "type": "result",
                    "request_id": request_id,
                    "result": messages,
                }
            )
        except Exception as e:
            self.data_queue.put(
                {
                    "type": "error",
                    "request_id": request_id,
                    "error": str(e),
                }
            )

    def cleanup_generation_memory(self, request: dict[str, Any] | None = None) -> dict[str, Any]:
        """Report cleanup as a no-op (llama-server manages KV cache by slot)."""
        try:
            slot = None
            if isinstance(request, dict):
                slot_val = request.get("slot")
                if isinstance(slot_val, int):
                    slot = slot_val
                elif isinstance(slot_val, str) and slot_val.isdigit():
                    slot = int(slot_val)

            summary = {
                "cleared": 0,
                "total": 1 if slot is not None else 0,
                "slots": [slot] if slot is not None else [],
                "message": (
                    "cleanup skipped: llama-server handles KV cache automatically by slot/prefix matching"
                ),
            }
            logger.info(
                "[LlamaServer] cleanup_generation_memory skipped (auto slot/prefix cache management)"
            )

            return summary
        except Exception as e:
            return {
                "cleared": 0,
                "total": 0,
                "slots": [],
                "message": f"cleanup failed: {e}",
            }
