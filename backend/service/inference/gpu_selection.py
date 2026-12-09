"""
Which GPUs a load may use: one request field (``gpu_indexes``), mapped to what each engine reads.

The indexes are the ones ``GET /system/resources`` gives each GPU (``gpus[].index``), because that
is the list a person picks from. Those numbers are this service's own: NVIDIA cards first in NVML
order (nvidia-smi's, which is PCI bus order), then Intel cards in torch.xpu order, then adapters
only the OS reports. No engine numbers its devices that way, so each needs a translation:

- transformers and vLLM run on one torch build, so on one vendor. The worker (and the vLLM server
  it starts) gets ``CUDA_VISIBLE_DEVICES`` (with ``CUDA_DEVICE_ORDER=PCI_BUS_ID``, so the numbers
  are NVML's) or ``ONEAPI_DEVICE_SELECTOR=level_zero:...`` (whose numbers are torch.xpu's). Inside
  the worker the selected GPUs are then 0..n-1, which is what ``max_memory`` and ``device_map``
  are rewritten to.
- llama-server takes ``--device`` ids from its own list (``CUDA0``, ``SYCL0``, ``Vulkan1``). A
  Vulkan build numbers every adapter, NVIDIA's included, in the loader's order, so the ids are
  matched to the GPUs by vendor and name, never by number.
- Strata's run config names its card in nvidia-smi numbering (``gpu``); its Intel build reads
  ``ONEAPI_DEVICE_SELECTOR``. A multi-card Strata layout is made by Strata's own setup.
- Fine-tuning takes the same field and the same environment variables. A multi-GPU run hands
  the cards to ``deepspeed --include``, which sets each rank's ``CUDA_VISIBLE_DEVICES`` itself.

Every engine takes only the cards of the environment the backend is deployed with (TRUSTA_ACCEL:
NVIDIA for cuda, Intel for xpu). llama.cpp's Vulkan build could reach the other vendor's card,
and an engine build installed for the other environment could too, but one rule for all
engines is what a person can predict; the other environment's cards wait for that environment.

A selection an engine cannot honour is refused here, before the load starts, with what it can
do instead. Nothing in this module starts a process or imports torch.
"""

import importlib.metadata
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from ..config_models import GPUInfo, InferenceConfig, InferenceEngine
from .llama_devices import LlamaDevice

EMPTY_SELECTION_MESSAGE = (
    "gpu_indexes is empty. Select at least one GPU, or leave gpu_indexes out to let the "
    "engine choose as before. To run on the CPU only, say so to the engine: device_map "
    "'cpu' (transformers) or n_gpu_layers 0 (llama_server); vLLM and Strata need a GPU."
)

# The backend llama.cpp has for a vendor's own cards, preferred over Vulkan when a build has
# both (a CUDA+Vulkan build lists one RTX twice: CUDA0 and Vulkan0).
_NATIVE_LLAMA_BACKEND = {"nvidia": ("CUDA",), "intel": ("SYCL",), "amd": ("ROCm", "HIP")}

# Words that say who made a card rather than which card it is. "Intel(R) Arc(TM) Pro B70
# Graphics" (Vulkan) and "Intel Corporation Battlemage G31 [Arc Pro B70]" (lspci) share
# {arc, pro, b70} once these are gone.
_GENERIC_NAME_WORDS = frozenset(
    {
        "intel",
        "corporation",
        "graphics",
        "nvidia",
        "geforce",
        "amd",
        "ati",
        "radeon",
        "inc",
        "advanced",
        "micro",
        "devices",
        "r",
        "tm",
        "gpu",
    }
)

_GPU_KEY = re.compile(r"^(?:(cuda|xpu):)?(\d+)$")


class GpuSelectionError(ValueError):
    """A ``gpu_indexes`` the load cannot honour. The API answers it with ``status_code``."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        """Keep the HTTP status with the message: a probe that failed is not the caller's fault."""
        super().__init__(message)
        self.status_code = status_code


@dataclass
class GpuPlan:
    """What a selection becomes for one load: settings for the API, the worker and the engine."""

    indexes: list[int]
    # For /inference/status: one entry per GPU the load runs on.
    devices: list[dict[str, Any]]
    # Set in the worker process before torch or an engine server starts.
    worker_env: dict[str, str] = field(default_factory=dict)
    # /system/resources index -> the index the worker's torch sees (transformers).
    index_map: dict[int, int] = field(default_factory=dict)
    # InferenceConfig fields the existing engine code already reads (llama_server_device,
    # vllm_tensor_parallel_size), so the selection reaches it without a second code path.
    config_updates: dict[str, Any] = field(default_factory=dict)
    # Strata: the run config's "gpu" and extra "env" entries.
    strata_gpu: int | None = None
    strata_env: dict[str, str] = field(default_factory=dict)

    def for_worker(self) -> dict[str, Any]:
        """The part the worker process needs, as plain data for the multiprocessing queue."""
        return {
            "env": dict(self.worker_env),
            "index_map": dict(self.index_map),
            "strata_gpu": self.strata_gpu,
            "strata_env": dict(self.strata_env),
        }


def torch_accel(trusta_accel: str) -> str | None:
    """
    The accelerator this install's torch was built for: "cuda", "xpu" or None when unknown.

    TRUSTA_ACCEL is the installer's word. Without it, torch's own version says (``+xpu``,
    ``+cu128``), read from its metadata so torch is not imported into the API process.
    """
    if trusta_accel in ("cuda", "xpu"):
        return trusta_accel
    try:
        version = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        return None
    if "+xpu" in version:
        return "xpu"
    if "+cu" in version:
        return "cuda"
    return None


def _describe(gpu: GPUInfo) -> str:
    return f"GPU {gpu.index} ({gpu.name})"


# The environment (torch build, and the llama-server and Strata builds set up with it) whose
# native backend drives a vendor's cards.
_NATIVE_ACCEL = {"nvidia": "cuda", "intel": "xpu"}


def native_accel(gpu: GPUInfo) -> str | None:
    """The environment this card's vendor needs: "cuda" (NVIDIA), "xpu" (Intel), else None."""
    return _NATIVE_ACCEL.get(gpu.vendor or "")


def _environment_hint(gpu: GPUInfo, accel: str | None) -> str:
    """Say so when the card belongs to the other environment, which only the deployment sets."""
    native = native_accel(gpu)
    if native and accel and native != accel:
        return (
            f" It needs the {native.upper()} environment; this backend is deployed with "
            f"{accel.upper()} (TRUSTA_ACCEL)."
        )
    return ""


def pick_gpus(indexes: list[int] | None, gpus: list[GPUInfo]) -> list[GPUInfo]:
    """The ``/system/resources`` entries ``indexes`` names, in index order; refused when unclear."""
    if indexes is None:
        return []
    if not indexes:
        raise GpuSelectionError(EMPTY_SELECTION_MESSAGE)
    dupes = sorted({i for i in indexes if indexes.count(i) > 1})
    if dupes:
        raise GpuSelectionError(f"gpu_indexes names GPU {dupes[0]} more than once.")
    by_index = {g.index: g for g in gpus}
    missing = [i for i in indexes if i not in by_index]
    if missing:
        listed = ", ".join(f"{g.index} ({g.name})" for g in gpus) or "none"
        raise GpuSelectionError(
            f"gpu_indexes {missing} not found. The GPUs GET /system/resources lists here: {listed}."
        )
    return [by_index[i] for i in sorted(indexes)]


# ---------------------------------------------------------------------- CUDA / XPU visibility


def _visible_physical(parent: str, uuid_to_index: Callable[[], dict[str, int]]) -> list[int]:
    """
    The NVML indexes an inherited ``CUDA_VISIBLE_DEVICES`` lets through.

    Integer tokens are taken as NVML's numbers, as the system monitor takes them; a token CUDA
    would stop at (a negative number) ends the list, as it does for CUDA. UUIDs are looked up.
    A MIG instance or anything else unresolved makes the whole value unreadable: guessing which
    card it means could hand the worker one the service was kept away from.
    """
    visible: list[int] = []
    uuids: dict[str, int] | None = None
    for raw in parent.split(","):
        token = raw.strip()
        if not token:
            continue
        if re.fullmatch(r"-?\d+", token):
            if int(token) < 0:
                break
            visible.append(int(token))
            continue
        if token.lower().startswith("gpu-"):
            if uuids is None:
                uuids = {k.lower(): v for k, v in uuid_to_index().items()}
            match = [v for k, v in uuids.items() if k.startswith(token.lower())]
            if len(match) == 1:
                visible.append(match[0])
                continue
        raise GpuSelectionError(
            f"This service runs with CUDA_VISIBLE_DEVICES={parent}, and {token!r} in it cannot "
            "be matched to a GPU of GET /system/resources, so gpu_indexes cannot tell which "
            "NVIDIA GPUs it may hand out. Leave gpu_indexes out, or run the service with "
            "numeric CUDA_VISIBLE_DEVICES."
        )
    return visible


def cuda_env(
    selected: list[GPUInfo],
    parent: str | None,
    uuid_to_index: Callable[[], dict[str, int]] = dict,
) -> dict[str, str]:
    """
    ``CUDA_VISIBLE_DEVICES`` for NVIDIA GPUs given by their ``/system/resources`` entries.

    The value is NVML's numbers with ``CUDA_DEVICE_ORDER=PCI_BUS_ID``: CUDA's default order
    (fastest first) can number two different cards the other way round. An inherited
    ``CUDA_VISIBLE_DEVICES`` is the service's limit, so a GPU outside it is refused rather than
    quietly handed to the worker; an empty one hides every NVIDIA GPU.
    """
    if parent is not None:
        allowed = _visible_physical(parent, uuid_to_index)
        hidden = [g for g in selected if g.backend_index not in allowed]
        if hidden:
            raise GpuSelectionError(
                f"{_describe(hidden[0])} is hidden from this service by "
                f"CUDA_VISIBLE_DEVICES={parent!r}; it can only use NVML GPU(s) "
                f"{allowed or 'none'}."
            )
    return {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": ",".join(str(g.backend_index) for g in selected),
    }


def xpu_env(selected: list[GPUInfo], env: dict[str, str]) -> dict[str, str]:
    """
    ``ONEAPI_DEVICE_SELECTOR`` for Intel GPUs given by their ``/system/resources`` entries.

    The selector, not ZE_AFFINITY_MASK: its ``level_zero:N`` numbers are SYCL's Level Zero GPUs,
    which is torch.xpu's numbering, the one the system monitor reports. ZE_AFFINITY_MASK
    counts Level Zero root devices, which differ on a multi-tile card. An inherited
    ZE_AFFINITY_MASK is left alone (it applies first, and torch.xpu's numbers already follow
    it); an inherited selector is not, because it would be replaced and its numbers are not
    ones this could translate.
    """
    parent = env.get("ONEAPI_DEVICE_SELECTOR")
    if parent:
        raise GpuSelectionError(
            f"This service runs with ONEAPI_DEVICE_SELECTOR={parent!r}, which already picks "
            "its Intel devices; gpu_indexes cannot be combined with it. Leave gpu_indexes out, "
            "or start the service without ONEAPI_DEVICE_SELECTOR."
        )
    return {
        "ONEAPI_DEVICE_SELECTOR": "level_zero:" + ",".join(str(g.backend_index) for g in selected)
    }


def _torch_backend(selected: list[GPUInfo], accel: str | None, engine: str) -> str:
    """The one torch backend ("cuda"/"xpu") the selection runs on, or why it cannot."""
    unusable = [g for g in selected if g.backend not in ("cuda", "xpu") or g.backend_index is None]
    if unusable:
        raise GpuSelectionError(
            f"{_describe(unusable[0])} is not visible to this install's PyTorch, so "
            f"engine={engine} cannot run on it." + _environment_hint(unusable[0], accel)
        )
    backends = sorted({str(g.backend) for g in selected})
    if len(backends) > 1:
        raise GpuSelectionError(
            f"engine={engine} runs on one GPU vendor at a time, and gpu_indexes mixes "
            f"NVIDIA and Intel ({', '.join(_describe(g) for g in selected)}). Select cards of "
            "one vendor."
        )
    backend = backends[0]
    if accel and accel != backend:
        raise GpuSelectionError(
            f"{_describe(selected[0])} is a {backend.upper()} device, but this environment is "
            f"set up for {accel.upper()} (TRUSTA_ACCEL), so engine={engine} cannot use it. "
            f"It needs the {backend.upper()} environment, which is chosen where the backend "
            "is deployed."
        )
    return backend


def _visibility_env(
    selected: list[GPUInfo],
    backend: str,
    env: dict[str, str],
    uuid_to_index: Callable[[], dict[str, int]],
) -> dict[str, str]:
    if backend == "cuda":
        return cuda_env(selected, env.get("CUDA_VISIBLE_DEVICES"), uuid_to_index)
    return xpu_env(selected, env)


# ------------------------------------------------------------- max_memory / device_map numbers


def _translate(value: Any, index_map: dict[int, int], field_name: str) -> Any:  # noqa: ANN401 - a max_memory key or device_map value, any of int / str
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        return value
    if isinstance(value, int):
        prefix, number = None, value
    else:
        match = _GPU_KEY.fullmatch(value.strip())
        if not match:
            return value  # "cpu", "disk", "auto", a strategy: not a GPU number
        prefix, number = match.group(1), int(match.group(2))
    if number not in index_map:
        raise GpuSelectionError(
            f"{field_name} names GPU {number}, which is not in gpu_indexes "
            f"{sorted(index_map)}. With gpu_indexes set, GPU numbers in max_memory and "
            "device_map are GET /system/resources indexes too."
        )
    local = index_map[number]
    if isinstance(value, int):
        return local
    return f"{prefix}:{local}" if prefix else str(local)


def remap_device_fields(
    max_memory: dict[int | str, str] | None,
    device_map: str | dict | None,
    index_map: dict[int, int],
) -> tuple[dict[int | str, str] | None, str | dict | None]:
    """
    ``max_memory`` and ``device_map`` with GPU numbers moved to the worker's own numbering.

    With gpu_indexes set, a GPU number in either field is a ``/system/resources`` index, the
    same as in gpu_indexes: one numbering per request. The worker sees only the selected GPUs,
    as 0..n-1 in index order, so ``{2: "10GiB"}`` with gpu_indexes [2] becomes ``{0: "10GiB"}``
    there. A number outside the selection is refused. Without a selection nothing changes.
    """
    if not index_map:
        return max_memory, device_map
    new_memory = (
        {_translate(k, index_map, "max_memory"): v for k, v in max_memory.items()}
        if max_memory
        else max_memory
    )
    if isinstance(device_map, dict):
        new_map: str | dict | None = {
            k: _translate(v, index_map, "device_map") for k, v in device_map.items()
        }
    else:
        new_map = _translate(device_map, index_map, "device_map")
    return new_memory, new_map


# ------------------------------------------------------------------------------- llama.cpp


def _name_words(name: str) -> set[str]:
    cleaned = re.sub(r"\((?:r|tm)\)", " ", name.lower())
    return {w for w in re.split(r"[^a-z0-9]+", cleaned) if w and w not in _GENERIC_NAME_WORDS}


def _names_match(a: str, b: str) -> bool:
    wa, wb = _name_words(a), _name_words(b)
    if not wa or not wb:
        return False
    return wa <= wb or wb <= wa


def _llama_candidates(vendor: str, devices: list[LlamaDevice]) -> list[LlamaDevice]:
    own = [d for d in devices if d.vendor == vendor]
    native = [d for d in own if d.backend in _NATIVE_LLAMA_BACKEND.get(vendor, ())]
    if native:
        return native
    vulkan = [d for d in own if d.backend == "Vulkan"]
    return vulkan or own


def cuda_visible_indexes(
    env: dict[str, str], uuid_to_index: Callable[[], dict[str, int]] = dict
) -> set[int] | None:
    """
    The NVML indexes the service's ``CUDA_VISIBLE_DEVICES`` lets through, or None for no limit.

    An unreadable value also gives None here: this only narrows llama-server device matching,
    and a load with ``gpu_indexes`` still refuses it with the reason (``cuda_env``).
    """
    parent = env.get("CUDA_VISIBLE_DEVICES")
    if parent is None:
        return None
    try:
        return set(_visible_physical(parent, uuid_to_index))
    except GpuSelectionError:
        return None


def match_llama_devices(
    gpus: list[GPUInfo],
    devices: list[LlamaDevice],
    cuda_visible: set[int] | None = None,
) -> dict[int, LlamaDevice]:
    """
    ``/system/resources`` index -> the llama-server device that is the same card, where certain.

    Per vendor, among the build's devices for it (its native backend when listed, else
    Vulkan). A name both sides agree on pairs a card with its device; several identical cards
    pair in order, which assumes the build enumerates them in PCI order as NVML does. What
    is left pairs only one to one. Anything less certain stays unmatched: a guess here loads the
    model on the wrong card.

    ``cuda_visible`` is the service's ``CUDA_VISIBLE_DEVICES`` (``cuda_visible_indexes``). NVML
    lists every card whatever it says, but a CUDA build lists only the visible ones, so the
    hidden cards are left out before pairing against CUDA devices. Without that, two identical
    cards with one hidden pair 2 against 1 and neither matches (F-0146 on ci-cuda). Vulkan
    ignores the variable, so its devices still pair against every card.
    """
    result: dict[int, LlamaDevice] = {}
    for vendor in sorted({g.vendor for g in gpus if g.vendor}):
        own = sorted((g for g in gpus if g.vendor == vendor), key=lambda g: g.index)
        candidates = _llama_candidates(vendor, devices)
        if cuda_visible is not None and any(d.backend == "CUDA" for d in candidates):
            own = [
                g
                for g in own
                if g.backend != "cuda" or g.backend_index is None or g.backend_index in cuda_visible
            ]
        claimed: set[str] = set()
        groups: dict[tuple[str, ...], list[GPUInfo]] = {}
        for gpu in own:
            named = tuple(d.id for d in candidates if _names_match(gpu.name, d.name))
            if named:
                groups.setdefault(named, []).append(gpu)
        for ids, members in groups.items():
            if len(ids) == len(members) and not claimed.intersection(ids):
                by_id = {d.id: d for d in candidates}
                for gpu, device_id in zip(members, ids, strict=True):
                    result[gpu.index] = by_id[device_id]
                claimed.update(ids)
        left_gpus = [g for g in own if g.index not in result]
        left_devices = [d for d in candidates if d.id not in claimed]
        if len(left_gpus) == 1 and len(left_devices) == 1:
            result[left_gpus[0].index] = left_devices[0]
    return result


def _refuse_cuda_hidden(
    selected: list[GPUInfo],
    devices: list[LlamaDevice],
    cuda_visible: set[int] | None,
    parent: str | None,
) -> None:
    """
    Refuse a card the service's ``CUDA_VISIBLE_DEVICES`` hides from a CUDA llama-server build.

    Matching leaves such a card unpaired, and "cannot be matched" with a pointer to
    ``llama_server_device`` sent people after a device that cannot reach it either (F-0147).
    The message is the one transformers and vLLM give for the same card (``cuda_env``).
    """
    if cuda_visible is None or not any(d.backend == "CUDA" for d in devices):
        return
    hidden = [
        g
        for g in selected
        if g.backend == "cuda"
        and g.backend_index is not None
        and g.backend_index not in cuda_visible
    ]
    if hidden:
        raise GpuSelectionError(
            f"{_describe(hidden[0])} is hidden from this service by "
            f"CUDA_VISIBLE_DEVICES={parent!r}; it can only use NVML GPU(s) "
            f"{sorted(cuda_visible) or 'none'}."
        )


def llama_device_for(
    selected: list[GPUInfo],
    gpus: list[GPUInfo],
    devices: list[LlamaDevice],
    cuda_visible: set[int] | None = None,
) -> str:
    """The ``--device`` value (``CUDA0,Vulkan1``) for the selected GPUs, or why there is none."""
    matched = match_llama_devices(gpus, devices, cuda_visible)
    ids: list[str] = []
    for gpu in selected:
        device = matched.get(gpu.index)
        if device is None:
            listed = ", ".join(f"{d.id} ({d.name})" for d in devices) or "none"
            raise GpuSelectionError(
                f"{_describe(gpu)} cannot be matched to a device of this llama-server build "
                f"(it lists: {listed}). Pin the device with llama_server_device instead; "
                "GET /system/llama-devices lists the values."
            )
        ids.append(device.id)
    return ",".join(ids)


def gpu_indexes_for_llama_device(
    device: str,
    gpus: list[GPUInfo],
    devices: list[LlamaDevice],
    cuda_visible: set[int] | None = None,
) -> list[int] | None:
    """The ``/system/resources`` indexes a ``--device`` value runs on, or None when unsure."""
    matched = match_llama_devices(gpus, devices, cuda_visible)
    by_id = {d.id.lower(): i for i, d in matched.items()}
    indexes: list[int] = []
    for part in (t.strip().lower() for t in device.split(",")):
        if not part or part == "none":
            continue
        if part not in by_id:
            return None
        indexes.append(by_id[part])
    return sorted(indexes) or None


def _same_devices(a: str, b: str) -> bool:
    def parts(s: str) -> set[str]:
        return {t.strip().lower() for t in s.split(",") if t.strip()}

    return parts(a) == parts(b)


def _has_flag(args: Iterable[str] | None, names: tuple[str, ...]) -> bool:
    return any(
        str(a) in names or any(str(a).startswith(f"{n}=") for n in names) for a in args or []
    )


def _flag_int(args: list[str] | None, names: tuple[str, ...]) -> int | None:
    items = [str(a) for a in args or []]
    for i, arg in enumerate(items):
        for name in names:
            raw = None
            if arg == name and i + 1 < len(items):
                raw = items[i + 1]
            elif arg.startswith(f"{name}="):
                raw = arg.split("=", 1)[1]
            if raw is not None:
                try:
                    return int(raw)
                except ValueError:
                    return None
    return None


# ----------------------------------------------------------------------------------- plans


def _device_entries(selected: list[GPUInfo], engine_ids: list[str]) -> list[dict[str, Any]]:
    return [
        {"index": g.index, "vendor": g.vendor, "name": g.name, "engine_device": engine_id}
        for g, engine_id in zip(selected, engine_ids, strict=True)
    ]


def _plan_torch(
    config: InferenceConfig,
    selected: list[GPUInfo],
    accel: str | None,
    env: dict[str, str],
    uuid_to_index: Callable[[], dict[str, int]],
) -> GpuPlan:
    engine = str(config.engine.value)
    backend = _torch_backend(selected, accel, engine)
    worker_env = _visibility_env(selected, backend, env, uuid_to_index)
    index_map = {g.index: n for n, g in enumerate(selected)}
    plan = GpuPlan(
        indexes=[g.index for g in selected],
        devices=_device_entries(selected, [f"{backend}:{n}" for n in range(len(selected))]),
        worker_env=worker_env,
    )
    if config.engine == InferenceEngine.TRANSFORMERS:
        # Checked here so a wrong number is a 400 now, not a failure in the worker later.
        remap_device_fields(config.max_memory, config.device_map, index_map)
        plan.index_map = index_map
        return plan

    # vLLM: tensor parallel x pipeline parallel has to cover exactly the selected GPUs; vLLM
    # would otherwise use the first TP*PP of them and leave the rest idle, or fail to start.
    extra = config.vllm_server_extra_args
    pp = _flag_int(extra, ("--pipeline-parallel-size", "-pp")) or 1
    tp_extra = _flag_int(extra, ("--tensor-parallel-size", "-tp"))
    explicit = tp_extra or (
        config.vllm_tensor_parallel_size
        if "vllm_tensor_parallel_size" in config.model_fields_set
        else None
    )
    count = len(selected)
    if explicit is not None:
        if explicit * pp != count:
            raise GpuSelectionError(
                f"vllm_tensor_parallel_size {explicit}"
                + (f" x pipeline parallel {pp}" if pp > 1 else "")
                + f" does not match the {count} GPU(s) in gpu_indexes. Leave "
                "vllm_tensor_parallel_size out to use one per selected GPU."
            )
    elif count % pp:
        raise GpuSelectionError(
            f"--pipeline-parallel-size {pp} does not divide the {count} GPU(s) in gpu_indexes."
        )
    else:
        plan.config_updates["vllm_tensor_parallel_size"] = count // pp
    return plan


def _require_environment(selected: list[GPUInfo], accel: str | None, engine: str) -> None:
    """Refuse a card that is not native to this environment; the same rule for every engine."""
    if not accel:
        return
    for gpu in selected:
        if native_accel(gpu) != accel:
            raise GpuSelectionError(
                f"{_describe(gpu)} is not a GPU of this backend's {accel.upper()} environment "
                f"(TRUSTA_ACCEL), so engine={engine} cannot use it. Every engine uses only the "
                "environment's own cards." + _environment_hint(gpu, accel)
            )


def _plan_llama(
    config: InferenceConfig,
    selected: list[GPUInfo],
    gpus: list[GPUInfo],
    llama_devices: list[LlamaDevice] | None,
    probe_error: str | None,
    accel: str | None = None,
    cuda_visible: set[int] | None = None,
    cuda_parent: str | None = None,
) -> GpuPlan:
    _require_environment(selected, accel, "llama_server")
    if _has_flag(config.llama_server_extra_args, ("--device", "-dev")):
        raise GpuSelectionError(
            "gpu_indexes and a --device in llama_server_extra_args both choose the GPUs; "
            "give one of them."
        )
    if not llama_devices:
        raise GpuSelectionError(
            "gpu_indexes needs llama-server's own device list to name the cards, and it could "
            f"not be read ({probe_error or 'no devices listed'}). Pin llama_server_device "
            "instead, or retry once llama-server is installed.",
            status_code=503 if probe_error else 400,
        )
    _refuse_cuda_hidden(selected, llama_devices, cuda_visible, cuda_parent)
    device = llama_device_for(selected, gpus, llama_devices, cuda_visible)
    if config.llama_server_device and not _same_devices(config.llama_server_device, device):
        raise GpuSelectionError(
            f"gpu_indexes {[g.index for g in selected]} means --device {device} in this "
            f"llama-server build, but llama_server_device is {config.llama_server_device!r}. "
            "Give one of them, or the same cards in both."
        )
    # Several devices: llama.cpp splits the layers across them (--split-mode layer, its
    # default) in proportion to their free memory unless --tensor-split in
    # llama_server_extra_args says otherwise. Nothing to add for that here.
    return GpuPlan(
        indexes=[g.index for g in selected],
        devices=_device_entries(selected, device.split(",")),
        config_updates={"llama_server_device": device},
    )


def _plan_strata(
    selected: list[GPUInfo],
    strata_backend: str | None,
    env: dict[str, str],
    uuid_to_index: Callable[[], dict[str, int]],
    accel: str | None = None,
) -> GpuPlan:
    if len(selected) != 1:
        raise GpuSelectionError(
            "engine=strata takes one GPU in gpu_indexes. A layer split across cards is laid "
            "out by Strata's own setup (--gpus), which also sizes each card's share; leave "
            "gpu_indexes out to use the run config's cards."
        )
    _require_environment(selected, accel, "strata")
    gpu = selected[0]
    if gpu.vendor == "nvidia" and gpu.backend == "cuda" and gpu.backend_index is not None:
        if strata_backend not in (None, "cuda"):
            raise GpuSelectionError(
                f"{_describe(gpu)} is an NVIDIA GPU, but this Strata engine is the "
                f"{strata_backend} build."
            )
        # Checked against the service's own limit; Strata's server then sets the variable
        # itself, from the run config's "gpu" in nvidia-smi numbering.
        cuda_env([gpu], env.get("CUDA_VISIBLE_DEVICES"), uuid_to_index)
        return GpuPlan(
            indexes=[gpu.index],
            devices=_device_entries([gpu], [f"cuda:{gpu.backend_index}"]),
            strata_gpu=gpu.backend_index,
        )
    if gpu.vendor == "intel" and gpu.backend == "xpu" and gpu.backend_index is not None:
        if strata_backend not in (None, "sycl"):
            raise GpuSelectionError(
                f"{_describe(gpu)} is an Intel GPU, but this Strata engine is the "
                f"{strata_backend} build."
            )
        return GpuPlan(
            indexes=[gpu.index],
            devices=_device_entries([gpu], [f"level_zero:{gpu.backend_index}"]),
            strata_env=xpu_env([gpu], env),
        )
    raise GpuSelectionError(
        f"{_describe(gpu)} cannot run Strata here: it needs an NVIDIA GPU (CUDA build) or an "
        "Intel GPU visible to this install's torch.xpu (SYCL build)."
    )


def plan_gpu_selection(
    config: InferenceConfig,
    gpus: list[GPUInfo],
    *,
    accel: str | None,
    env: dict[str, str],
    uuid_to_index: Callable[[], dict[str, int]] = dict,
    llama_devices: list[LlamaDevice] | None = None,
    llama_probe_error: str | None = None,
    strata_backend: str | None = None,
) -> GpuPlan | None:
    """
    Turn ``config.gpu_indexes`` into what the load's engine needs, or None when it is absent.

    ``gpus`` is ``/system/resources``' list (spec mode). ``accel`` is the torch build
    (torch_accel). ``env`` is the service's environment, whose CUDA_VISIBLE_DEVICES and
    ONEAPI_DEVICE_SELECTOR bound what may be handed out. ``uuid_to_index`` resolves an
    inherited CUDA_VISIBLE_DEVICES that names GPUs by UUID; it is only called for one.
    ``llama_devices`` is llama-server's ``--list-devices`` (llama_server only), and
    ``strata_backend`` the Strata engine's build, "cuda" or "sycl" (strata only).
    """
    if config.gpu_indexes is None:
        return None
    selected = pick_gpus(config.gpu_indexes, gpus)
    if config.engine == InferenceEngine.LLAMA_SERVER:
        return _plan_llama(
            config,
            selected,
            gpus,
            llama_devices,
            llama_probe_error,
            accel,
            cuda_visible_indexes(env, uuid_to_index),
            env.get("CUDA_VISIBLE_DEVICES"),
        )
    if config.engine == InferenceEngine.STRATA:
        return _plan_strata(selected, strata_backend, env, uuid_to_index, accel)
    return _plan_torch(config, selected, accel, env, uuid_to_index)


# -------------------------------------------------------------------------------- fine-tuning


@dataclass
class TrainingGpuPlan:
    """The cards one fine-tuning run trains on, as the training worker applies them."""

    num_gpus: int
    # Set in the training worker before torch touches a GPU: CUDA_VISIBLE_DEVICES in NVML
    # numbers with CUDA_DEVICE_ORDER=PCI_BUS_ID, or ONEAPI_DEVICE_SELECTOR. A multi-GPU run
    # hands the CUDA_VISIBLE_DEVICES entries to deepspeed as --include instead.
    worker_env: dict[str, str]
    # /system/resources indexes, when gpu_indexes chose the cards.
    indexes: list[int] | None = None

    def for_worker(self) -> dict[str, Any]:
        """The part the worker process needs, as plain data for the multiprocessing queue."""
        return {"env": dict(self.worker_env), "num_gpus": self.num_gpus}


def _visible_nvidia(
    gpus: list[GPUInfo], env: dict[str, str], uuid_to_index: Callable[[], dict[str, int]]
) -> list[int]:
    """NVML indexes of the NVIDIA cards this service may use, in CUDA_VISIBLE_DEVICES order."""
    nvidia = sorted(
        g.backend_index for g in gpus if g.backend == "cuda" and g.backend_index is not None
    )
    parent = env.get("CUDA_VISIBLE_DEVICES")
    if parent is None:
        return nvidia
    try:
        allowed = _visible_physical(parent, uuid_to_index)
    except GpuSelectionError as e:
        raise GpuSelectionError(
            f"This service runs with CUDA_VISIBLE_DEVICES={parent}, which cannot be matched to "
            "the GPUs of GET /system/resources, so multi-GPU training cannot tell which cards "
            "it may use. Run the service with numeric CUDA_VISIBLE_DEVICES or GPU UUIDs."
        ) from e
    return [i for i in dict.fromkeys(allowed) if i in nvidia]


def plan_training_gpus(
    gpu_indexes: list[int] | None,
    num_gpus: int,
    gpus: list[GPUInfo],
    *,
    num_gpus_given: bool,
    accel: str | None,
    env: dict[str, str],
    uuid_to_index: Callable[[], dict[str, int]] = dict,
) -> TrainingGpuPlan | None:
    """
    The cards a fine-tuning run trains on, or None to leave the single-GPU worker's choice.

    With ``gpu_indexes`` the rules are inference's: /system/resources numbering, one vendor of
    this environment, and a card hidden by an inherited CUDA_VISIBLE_DEVICES refused.
    ``num_gpus`` follows from it; one that was given and disagrees is refused, not guessed at.

    Without it, a multi-GPU run (``num_gpus > 1``) takes the first ``num_gpus`` NVIDIA cards
    the service may use. An inherited CUDA_VISIBLE_DEVICES is the deployment's limit here too:
    deepspeed would otherwise number every card on the host, and a service confined to GPU1
    trained on all of them. Asking for more cards than are visible is refused.
    """
    if gpu_indexes is not None:
        selected = pick_gpus(gpu_indexes, gpus)
        if num_gpus_given and num_gpus != len(selected):
            raise GpuSelectionError(
                f"num_gpus {num_gpus} does not match the {len(selected)} GPU(s) in "
                "gpu_indexes. Leave num_gpus out to train on every selected GPU."
            )
        backend = _torch_backend(selected, accel, "fine-tuning")
        if len(selected) > 1 and backend != "cuda":
            # Checked here, not by deepspeed_support's 501: that one ran on the num_gpus given.
            raise GpuSelectionError(
                "Multi-GPU fine-tuning runs through DeepSpeed, which needs NVIDIA GPUs. Select "
                "one Intel GPU in gpu_indexes."
            )
        return TrainingGpuPlan(
            num_gpus=len(selected),
            worker_env=_visibility_env(selected, backend, env, uuid_to_index),
            indexes=[g.index for g in selected],
        )
    if num_gpus <= 1:
        return None
    visible = _visible_nvidia(gpus, env, uuid_to_index)
    if len(visible) < num_gpus:
        parent = env.get("CUDA_VISIBLE_DEVICES")
        limit = f" (CUDA_VISIBLE_DEVICES={parent!r})" if parent is not None else ""
        raise GpuSelectionError(
            f"num_gpus {num_gpus} asks for more GPUs than this service can use: "
            f"{len(visible)} NVIDIA GPU(s) visible{limit}. Lower num_gpus to {len(visible)} or "
            "less."
            if visible
            else f"num_gpus {num_gpus} needs NVIDIA GPUs, and this service sees none{limit}."
        )
    return TrainingGpuPlan(
        num_gpus=num_gpus,
        worker_env={
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": ",".join(str(i) for i in visible[:num_gpus]),
        },
    )


def fine_tuning_issue(
    gpu: GPUInfo,
    gpus: list[GPUInfo],
    *,
    accel: str | None,
    env: dict[str, str],
    uuid_to_index: Callable[[], dict[str, int]] = dict,
) -> str | None:
    """Why a fine-tuning run cannot take ``gpu`` alone in gpu_indexes, or None when it can."""
    try:
        plan_training_gpus(
            [gpu.index], 1, gpus, num_gpus_given=False, accel=accel, env=env,
            uuid_to_index=uuid_to_index,
        )  # fmt: skip
    except GpuSelectionError as e:
        return str(e)
    return None


# ---------------------------------------------------------- what each card is to each engine

# How cards may be combined in one load, per engine; see the planners above.
SELECTION_RULES = {
    InferenceEngine.TRANSFORMERS: "same_backend",
    InferenceEngine.VLLM: "same_backend",
    InferenceEngine.LLAMA_SERVER: "same_backend",
    InferenceEngine.STRATA: "single",
}


@dataclass
class EngineAvailability:
    """Per card, which engines of this environment can load on it; for /system/resources."""

    engines: dict[int, list[str]]
    issues: dict[int, dict[str, str]]
    llama: dict[int, LlamaDevice]
    defaults: dict[str, list[int]]
    rules: dict[str, str]


def _card_issue(
    engine: InferenceEngine,
    gpu: GPUInfo,
    *,
    accel: str | None,
    env: dict[str, str],
    uuid_to_index: Callable[[], dict[str, int]],
    llama_matched: dict[int, LlamaDevice] | None,
    llama_devices: list[LlamaDevice] | None,
    llama_probe_error: str | None,
    strata_backend: str | None,
) -> str | None:
    """Why ``engine`` cannot load on ``gpu`` alone, or None when it can. The load's own checks."""
    try:
        if engine == InferenceEngine.LLAMA_SERVER:
            _require_environment([gpu], accel, "llama_server")
            if llama_matched is None:
                return "llama-server's device list could not be read" + (
                    f" ({llama_probe_error})." if llama_probe_error else "."
                )
            if gpu.index not in llama_matched:
                _refuse_cuda_hidden(
                    [gpu],
                    llama_devices or [],
                    cuda_visible_indexes(env, uuid_to_index),
                    env.get("CUDA_VISIBLE_DEVICES"),
                )
                backends = ", ".join(sorted({d.backend for d in llama_devices or []})) or "none"
                return (
                    f"This llama-server build (backends: {backends}) lists no device for "
                    f"{_describe(gpu)}."
                )
            return None
        if engine == InferenceEngine.STRATA:
            _plan_strata([gpu], strata_backend, env, uuid_to_index, accel)
            return None
        backend = _torch_backend([gpu], accel, str(engine.value))
        _visibility_env([gpu], backend, env, uuid_to_index)
        return None
    except GpuSelectionError as e:
        return str(e)


def engine_availability(
    gpus: list[GPUInfo],
    *,
    engines: list[InferenceEngine],
    accel: str | None,
    env: dict[str, str],
    uuid_to_index: Callable[[], dict[str, int]] = dict,
    llama_devices: list[LlamaDevice] | None = None,
    llama_probe_error: str | None = None,
    strata_backend: str | None = None,
) -> EngineAvailability:
    """
    For every card, the engines of the running environment that can load on it, and why not.

    Every card is listed whatever the environment, because the person sees them all in the OS
    and a card that vanished would look like a detection fault. What this environment cannot
    use is said per engine, with the same checks a load with ``gpu_indexes`` runs, so the
    picker and the 4xx never disagree. The environment itself is the deployment's setting,
    changed on the host by whoever runs the backend, never through this API; ``native_accel``
    only lets a picker say why a card is greyed out.

    ``defaults`` pre-selects the cards native to this environment: TRUSTA_ACCEL's, or CUDA
    first when it says nothing, as setup does. Discrete cards over integrated ones, one card for
    Strata. A card of the other environment is never offered to any engine, llama-server's
    Vulkan build included (_require_environment).
    """
    llama_matched = (
        match_llama_devices(gpus, llama_devices, cuda_visible_indexes(env, uuid_to_index))
        if llama_devices
        else None
    )
    per_card: dict[int, list[str]] = {}
    issues: dict[int, dict[str, str]] = {}
    for gpu in gpus:
        per_card[gpu.index] = []
        issues[gpu.index] = {}
        for engine in engines:
            issue = _card_issue(
                engine,
                gpu,
                accel=accel,
                env=env,
                uuid_to_index=uuid_to_index,
                llama_matched=llama_matched,
                llama_devices=llama_devices,
                llama_probe_error=llama_probe_error,
                strata_backend=strata_backend,
            )
            if issue is None:
                per_card[gpu.index].append(str(engine.value))
            else:
                issues[gpu.index][str(engine.value)] = issue

    native = accel or next((b for b in ("cuda", "xpu") if any(g.backend == b for g in gpus)), None)
    defaults: dict[str, list[int]] = {}
    for engine in engines:
        name = str(engine.value)
        usable = [g for g in gpus if name in per_card[g.index] and native_accel(g) == native]
        picks = [g for g in usable if not g.is_integrated] or usable
        if engine == InferenceEngine.STRATA:
            picks = picks[:1]
        defaults[name] = [g.index for g in picks]

    return EngineAvailability(
        engines=per_card,
        issues=issues,
        llama=llama_matched or {},
        defaults=defaults,
        rules={str(e.value): SELECTION_RULES[e] for e in engines if e in SELECTION_RULES},
    )
