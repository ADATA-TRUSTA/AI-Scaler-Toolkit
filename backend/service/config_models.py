"""Configuration models for inference and training."""

import os
import re
from enum import StrEnum
from typing import Any, Literal, Optional
from urllib.parse import urlsplit

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

from .server_args import (
    LLAMA_SERVER_RESERVED_FLAGS,
    STRATA_RESERVED_FLAGS,
    VLLM_SERVER_RESERVED_FLAGS,
    flag_groups,
    is_flag,
    is_loopback_host,
    reserved_flags_in,
)
from .settings import DEFAULT_GENERATION_TIMEOUT


class InferenceEngine(StrEnum):
    """Inference engine."""

    TRANSFORMERS = "transformers"
    LLAMA_SERVER = "llama_server"
    VLLM = "vllm"
    STRATA = "strata"


class QuantizationType(StrEnum):
    """Quantization type."""

    NONE = "none"
    INT8 = "int8"
    INT4 = "int4"
    NF4 = "nf4"  # 4-bit normal float used by QLoRA
    FP4 = "fp4"  # 4-bit float


class TrainingMethod(StrEnum):
    """Training method."""

    FULL = "full"
    LORA = "lora"
    QLORA = "qlora"


class MultimodalScope(StrEnum):
    """
    How much of a multimodal model a training run is allowed to change.

    TEXT_ONLY keeps the encoder *and* the bridge frozen, so image parsing stays
    exactly as pretrained and only the interpretation of those features is
    tuned. TEXT_AND_BRIDGE also trains the projector that maps encoder output
    into the text embedding space -- what you need when the image domain is far
    from the encoder's pretraining (industrial imaging, document scans, face
    identity) and the language tower alone cannot recover the difference.

    Unfreezing the encoder itself is deliberately not offered: it needs far more
    data than an on-prem SFT set, and destroys the pretrained features.
    """

    TEXT_ONLY = "text_only"
    TEXT_AND_BRIDGE = "text_and_bridge"


# What transformers accepts as a string device_map: a placement strategy, or a
# device name torch.device() parses. Kept to the backends this service runs on.
DEVICE_MAP_STRATEGIES = ("auto", "balanced", "balanced_low_0", "sequential")
_DEVICE_NAME = re.compile(r"(cpu|cuda|xpu|mps)(:\d+)?")


class InferenceSharedFields(BaseModel):
    """Fields shared by inference config and status."""

    model_name: str | None = Field(default=None, description="Model name or path")
    model_path: str | None = Field(
        default=None,
        description=(
            "Path to a locally fine-tuned model = output_dir; when set, it takes "
            "precedence over model_name for from_pretrained"
        ),
    )
    engine: InferenceEngine = Field(
        default=InferenceEngine.TRANSFORMERS,
        description="Inference engine: transformers (default), llama_server, vllm, strata",
    )
    quantization: QuantizationType | str | None = Field(
        default=None,
        description="Quantization type: none, int8, int4, nf4, fp4",
    )
    device_map: str | dict | None = Field(
        default="auto",
        description=(
            "Device map strategy, e.g. 'auto', 'cpu', 'cuda:0', "
            "{'': 0, 'cpu': 'cpu'}, 'balanced_low_0'"
        ),
    )
    gpu_indexes: list[int] | None = Field(
        default=None,
        description=(
            "GPUs the load may use, by the index GET /system/resources gives them "
            "(gpus[].index), for every engine. Omitted: the engine chooses, as before. "
            "An empty list is refused (400). Order does not matter. transformers and vLLM "
            "take GPUs of one vendor (their torch build's); vLLM sets --tensor-parallel-size "
            "to the count when not given; llama_server maps them to its --device ids and may "
            "mix vendors; Strata takes one. With it set, GPU numbers in max_memory and "
            "device_map are /system/resources indexes too"
        ),
    )
    model_total_memory: str | None = Field(
        default=None, description="Total memory the model needs, e.g. '15GB'"
    )
    max_memory: dict[int | str, str] | None = Field(
        default=None,
        description="Max memory per device, e.g. {0: '20GB', 'cpu': '50GB'}",
    )
    offload_folder: str | None = Field(
        default=None,
        description="Offload folder path, used to offload model weights to disk",
    )

    # Snapshot fields shared by GGUF / llama-server
    n_gpu_layers: int | None = Field(
        default=None, description="[llama_server] GPU layer count; -1 means all"
    )
    n_cpu_moe: int | None = Field(
        default=None,
        description="[llama_server] MoE expert layers kept on the CPU (-ncmoe); 0 = off",
    )
    n_ctx: int | None = Field(default=None, description="[llama_server] Context length")
    n_batch: int | None = Field(default=None, description="[llama_server] Batch size")
    llama_server_extra_args: list[str] | None = Field(
        default=None,
        description="[llama_server] Extra launch arguments, e.g. ['--load-mode', 'none', '-ctk', 'q8_0']",
    )

    # Shared vLLM fields
    vllm_gpu_memory_utilization: float | None = Field(
        default=None,
        description="[vLLM] --gpu-memory-utilization",
    )
    vllm_max_model_len: int | None = Field(
        default=None,
        description="[vLLM] --max-model-len; when omitted, vLLM decides automatically",
    )
    vllm_dtype: str | None = Field(default=None, description="[vLLM] --dtype")
    vllm_quantization: str | None = Field(
        default=None,
        description="[vLLM] --quantization, e.g. awq/gptq/fp8",
    )
    vllm_enforce_eager: bool | None = Field(
        default=None,
        description="[vLLM] Whether to pass --enforce-eager",
    )
    vllm_kv_cache_dtype: str | None = Field(
        default=None,
        description="[vLLM] --kv-cache-dtype, e.g. auto/fp8_e5m2/fp8_e4m3",
    )
    vllm_cpu_offload_gb: float | None = Field(
        default=None,
        description="[vLLM] --cpu-offload-gb",
    )
    vllm_cpu_offload_params: list[str] | None = Field(
        default=None,
        description="[vLLM] --cpu-offload-params: parameter-name segments to offload",
    )
    vllm_tensor_parallel_size: int | None = Field(
        default=None,
        description="[vLLM] --tensor-parallel-size",
    )
    vllm_max_num_seqs: int | None = Field(
        default=None,
        description="[vLLM] --max-num-seqs",
    )
    vllm_max_num_batched_tokens: int | None = Field(
        default=None,
        description="[vLLM] --max-num-batched-tokens",
    )
    vllm_enable_sleep_mode: bool | None = Field(
        default=None, description="[vLLM] Started with --enable-sleep-mode"
    )
    strata_config_path: str | None = Field(default=None, description="[Strata] Run config")
    strata_max_context: int | None = Field(default=None, description="[Strata] --max-context")
    strata_vram_limit_gb: float | None = Field(
        default=None, description="[Strata] VRAM limit in GB"
    )
    strata_auto_wake: bool | None = Field(
        default=None, description="[Strata] Wake on a request while asleep instead of 503"
    )
    strata_extra_args: list[str] | None = Field(
        default=None, description="[Strata] Engine flags set over the run config's"
    )
    strata_vision: bool | None = Field(
        default=None, description="[Strata] Image input on/off; None = the run config's"
    )
    strata_mmproj: str | None = Field(default=None, description="[Strata] Image projector GGUF")
    vllm_auto_wake: bool | None = Field(
        default=None, description="[vLLM] Wake on a request while asleep instead of 503"
    )
    vllm_mm_image_limit: int | None = Field(
        default=None,
        description="[vLLM] --limit-mm-per-prompt image limit",
    )
    vllm_mm_audio_limit: int | None = Field(
        default=None,
        description="[vLLM] --limit-mm-per-prompt audio limit",
    )
    vllm_mm_video_limit: int | None = Field(
        default=None,
        description="[vLLM] --limit-mm-per-prompt video limit",
    )
    vllm_kv_offloading_size: float | None = Field(
        default=None,
        description=(
            "[vLLM] --kv-offloading-size (in GB; under multi-GPU TP this is the total "
            "across all TP ranks, not per GPU)"
        ),
    )
    vllm_kv_offloading_disk_path: str | None = Field(
        default=None,
        description="[vLLM] Directory of the disk (NVMe) KV offload tier behind the DRAM tier",
    )
    vllm_kv_offloading_disk_max_gb: float | None = Field(
        default=None, description="[vLLM] Size cap for the disk KV tier (GiB)"
    )
    vllm_hf_overrides: str | dict[str, Any] | None = Field(
        default=None,
        description="[vLLM] --hf-overrides",
    )
    vllm_chat_template: str | None = Field(
        default=None,
        description="[vLLM] --chat-template",
    )
    vllm_tool_call_parser: str | None = Field(
        default=None,
        description=(
            "[vLLM] Tool-call parser: 'auto' infers it from the model's chat template, "
            "'off' serves chat only, any other value is passed to vLLM as-is"
        ),
    )
    vllm_reasoning_parser: str | None = Field(
        default=None,
        description=(
            "[vLLM] Reasoning parser: separates reasoning_content from the final "
            "content/tool_calls for thinking models. Unset (default) uses a checked "
            "default for the few models that have one (MiniCPM5: qwen3); 'off' serves "
            "without reasoning separation; any other value (e.g. deepseek_r1/qwen3/"
            "openai_gptoss/glm45) is passed to vLLM as-is. No 'auto' mode: a reasoning "
            "parser keys off a model-specific thinking delimiter that cannot be "
            "round-tripped like a tool call, so it must be set explicitly"
        ),
    )
    vllm_server_extra_args: list[str] | None = Field(
        default=None,
        description="[vLLM] Extra `vllm serve` launch arguments, appended verbatim, "
        'e.g. ["--trust-remote-code", "--tool-call-parser", "hermes"]',
    )


class LlamaServerConfigFields(BaseModel):
    """
    Everything the llama-server engine reads, and nothing another engine does.

    Grouped per engine so the set of settings one engine owns is enumerable rather
    than something a reader has to infer from a name prefix. That matters most for
    ``llama_server_extra_args``, which can carry a flag a field here already owns:
    :meth:`cli_key_owners` turns "does a typed field own this flag" into a lookup on
    the class instead of a table kept in step by hand.
    """

    # Config shared by GGUF / llama-server
    n_gpu_layers: int = Field(
        default=-1,
        description="[llama_server] GPU layer count; -1 means all",
        json_schema_extra={"cli_key": "n_gpu_layers"},
    )
    n_ctx: int = Field(
        default=4096,
        description="[llama_server] Context length",
        json_schema_extra={"cli_key": "n_ctx"},
    )
    n_batch: int = Field(
        default=512,
        description="[llama_server] Batch size",
        json_schema_extra={"cli_key": "n_batch"},
    )
    # Present on the estimator request models, so the /check and /recommend
    # responses name it -- and it used to be silently dropped here, which let a
    # caller paste a recommended MoE offload into load_model, get HTTP 200, and
    # end up with a full offload that filled the card. Accepted for real now.
    n_cpu_moe: int = Field(
        default=0,
        ge=0,
        description="[llama_server] Keep the MoE expert weights of the first N "
        "layers on the CPU (-ncmoe). 0 disables it.",
        json_schema_extra={"cli_key": "n_cpu_moe"},
    )

    # llama-server specific config (OpenAI-compatible API)
    llama_server_url: str | None = Field(
        default=None,
        description="[llama_server] Server base URL, e.g. http://127.0.0.1:8080",
    )
    llama_server_api_key: str | None = Field(
        default=None,
        description="[llama_server] API key (when the server requires auth)",
    )
    llama_server_model: str | None = Field(
        default=None,
        description="[llama_server] Model name used in requests; defaults to model_name",
    )
    llama_server_timeout: int = Field(
        default=300,
        description="[llama_server] Request timeout in seconds",
        ge=10,
    )
    llama_server_auto_start: bool = Field(
        default=True,
        description="[llama_server] Whether the engine starts a llama-server subprocess on load",
    )
    llama_server_binary: str | None = Field(
        default=None,
        description="[llama_server] llama-server binary path (uses the env default when omitted)",
    )
    llama_server_device: str | None = Field(
        default=None,
        description=(
            "[llama_server] Target offload device (maps to --device, e.g. 'Vulkan1' / 'CUDA0'); "
            "llama picks one itself when omitted. Use it to pin the card on multi-GPU hosts "
            "(e.g. Intel iGPU + NVIDIA)"
        ),
    )
    llama_server_host: str = Field(
        default="127.0.0.1", description="[llama_server] Host the subprocess binds to"
    )
    llama_server_port: int = Field(
        default=5001,
        description="[llama_server] Port used when starting the subprocess",
        ge=1,
        le=65535,
    )
    llama_server_np: int = Field(
        default=1,
        description="[llama_server] Parallel generation slots (llama-server -np)",
        ge=1,
        json_schema_extra={"cli_key": "n_parallel"},
    )
    llama_server_health_timeout: int = Field(
        default=300,
        description="[llama_server] Seconds to wait for the server to come up during load",
        ge=5,
    )
    llama_server_mmproj: str | None = Field(
        default=None,
        description=(
            "[llama_server] Multimodal projector (.gguf) path; --mmproj is appended "
            "automatically when set"
        ),
    )

    llama_server_extra_arg_overrides: list[str] | None = Field(
        default=None,
        description=(
            "[llama_server] Read-only: fields whose value came from "
            "llama_server_extra_args rather than from the request. Recomputed on "
            "every validation, so a value sent in is replaced"
        ),
    )

    @classmethod
    def cli_key_owners(cls) -> dict[str, str]:
        """
        Map each ``parse_llama_server_args`` key to the field that owns it.

        The alias table (``-ngl`` / ``--gpu-layers`` / ``--n-gpu-layers``, ``--flag=value``)
        stays in the estimator's parser, the sole place it is maintained; this side only
        declares which parsed key a typed field is the structured form of. ``model_path``
        is deliberately absent -- ``-m`` is resolved into a real file before the command is
        built, so writing it back would fight that resolution rather than record it.

        Returns:
            ``{parsed key: field name}`` for every field carrying a ``cli_key``.
        """
        owners: dict[str, str] = {}
        for name, field in cls.model_fields.items():
            extra = field.json_schema_extra
            key = extra.get("cli_key") if isinstance(extra, dict) else None
            if isinstance(key, str):
                owners[key] = name
        return owners


class VllmConfigFields(BaseModel):
    """Everything the vLLM engine reads. See :class:`LlamaServerConfigFields` on grouping."""

    # vLLM OpenAI-compatible server specific config
    vllm_gpu_memory_utilization: float = Field(
        default=0.8,
        description="[vLLM] --gpu-memory-utilization",
        ge=0.05,
        le=0.99,
    )
    vllm_max_model_len: int | None = Field(
        default=None,
        description="[vLLM] --max-model-len; when omitted, vLLM decides automatically",
        ge=1,
    )
    vllm_dtype: str = Field(default="auto", description="[vLLM] --dtype")
    vllm_quantization: str | None = Field(
        default=None,
        description="[vLLM] --quantization, e.g. awq/gptq/fp8",
    )
    vllm_enforce_eager: bool = Field(
        default=False,
        description="[vLLM] Whether to pass --enforce-eager",
    )
    vllm_kv_cache_dtype: str | None = Field(
        default=None,
        description="[vLLM] --kv-cache-dtype, e.g. auto/fp8_e5m2/fp8_e4m3",
    )
    vllm_cpu_offload_gb: float = Field(
        default=0.0,
        ge=0.0,
        description=(
            "[vLLM] --cpu-offload-gb: GB of model weights kept in pinned CPU memory and "
            "read by the GPU over PCIe on every forward pass"
        ),
    )
    vllm_cpu_offload_params: list[str] | None = Field(
        default=None,
        description=(
            "[vLLM] --cpu-offload-params: restrict vllm_cpu_offload_gb to parameters whose "
            "dotted name contains one of these segments. ['experts'] offloads only the MoE "
            "expert weights and keeps attention on the GPU, which is how a MoE model larger "
            "than the card loads without also slowing attention. Matching is by whole name "
            "segment: 'experts' matches mlp.experts.w13_qweight, 'expert' does not. Omit to "
            "offload any weights, in order, until vllm_cpu_offload_gb is used up. Requires "
            "vllm_cpu_offload_gb > 0"
        ),
    )
    vllm_kv_offloading_size: float | None = Field(
        default=None,
        ge=0.0,
        description=(
            "[vLLM] --kv-offloading-size: GB of pinned CPU memory for the DRAM KV offload "
            "tier (under multi-GPU TP this is the total across all TP ranks, not per GPU). "
            "Prefix KV evicted from the GPU is kept here and loaded back instead of "
            "recomputed; prefix caching is turned on with it. It is also the gateway for "
            "vllm_kv_offloading_disk_path: a block on disk is copied into this tier before "
            "the GPU can use it"
        ),
        validation_alias=AliasChoices("vllm_kv_offloading_size", "vllm_swap_space"),
    )
    vllm_kv_offloading_disk_path: str | None = Field(
        default=None,
        description=(
            "[vLLM] Directory for a disk (NVMe) KV offload tier behind the DRAM tier. Every "
            "block stored in DRAM is also written here, and a prefix evicted from DRAM is "
            "loaded back from here. Loads pass through the DRAM tier, so "
            "vllm_kv_offloading_size must hold the longest prefix to be reused, or the "
            "disk is read and nothing is hit. Files survive a restart and are reused. The "
            "directory has no size cap and is never pruned. Use an SSD; relative paths are "
            "resolved against the service's working directory. Requires "
            "vllm_kv_offloading_size > 0"
        ),
    )
    vllm_kv_offloading_disk_max_gb: float | None = Field(
        default=None,
        gt=0,
        description=(
            "[vLLM] Size cap (GiB) for vllm_kv_offloading_disk_path. vLLM itself never evicts "
            "from the disk tier, so without a cap it only grows. Checked when the model "
            "loads and then every VLLM_KV_DISK_CHECK_INTERVAL seconds; over the cap, the "
            "least recently used blocks are deleted down to 90% of it. Deleting is safe "
            "while vLLM runs: a missing block is a cache miss and is recomputed. "
            "POST /inference/kv_cache/disk/cleanup trims or clears it on demand, with or "
            "without a cap. Requires vllm_kv_offloading_disk_path"
        ),
    )
    vllm_tensor_parallel_size: int = Field(
        default=1,
        ge=1,
        description="[vLLM] --tensor-parallel-size",
    )
    vllm_max_num_seqs: int | None = Field(
        default=None,
        ge=1,
        description="[vLLM] --max-num-seqs",
    )
    vllm_max_num_batched_tokens: int | None = Field(
        default=None,
        ge=1,
        description="[vLLM] --max-num-batched-tokens",
    )
    vllm_enable_sleep_mode: bool = Field(
        default=False,
        description=(
            "[vLLM] Start with --enable-sleep-mode so POST /inference/sleep can free the "
            "GPU without unloading: the weights move to pinned CPU memory and the KV "
            "cache is dropped (measured on one 16 GB GPU with Qwen3.5-35B-A3B GPTQ-Int4: "
            "12.9 GiB freed, woken in 0.3 s). Costs host RAM equal to the weights on the "
            "GPU while asleep. Needs VLLM_SERVER_HOST on loopback, because the sleep "
            "endpoints come with vLLM's admin API"
        ),
    )
    vllm_auto_wake: bool = Field(
        default=True,
        description=(
            "[vLLM] With the model asleep, a generation request wakes it first (true, "
            "default) or is refused with HTTP 503 (false). Refusing keeps the GPU free "
            "for whatever it was released to; waking reclaims it, which can fail if "
            "another process now holds that memory"
        ),
    )
    # vLLM multimodal (Vision / Audio / Video) specific config
    # Applies to VLM models such as Gemma 4, Gemma 3n, Qwen-VL, LLaVA
    vllm_mm_image_limit: int | None = Field(
        default=None,
        ge=1,
        description=(
            "[vLLM] Max image count in --limit-mm-per-prompt; required, e.g. 1, when a "
            "multimodal model (such as gemma-4-E2B-it) should handle images"
        ),
    )
    vllm_mm_audio_limit: int | None = Field(
        default=None,
        ge=1,
        description=(
            "[vLLM] Max audio count in --limit-mm-per-prompt; only needed for models with "
            "audio support such as Gemma 4 E2B/E4B"
        ),
    )
    vllm_mm_video_limit: int | None = Field(
        default=None,
        ge=1,
        description="[vLLM] Max video count in --limit-mm-per-prompt",
    )
    vllm_hf_overrides: str | dict[str, Any] | None = Field(
        default=None,
        description=(
            "[vLLM] --hf-overrides, forces an override of HuggingFace config.json fields; "
            "e.g. when gemma-4-E2B-it is misdetected as a text-only architecture, set "
            '{"architectures":["Gemma4ForConditionalGeneration"]} to force the multimodal '
            "variant. Accepts a dict or a JSON string"
        ),
    )
    vllm_chat_template: str | None = Field(
        default=None,
        description=(
            "[vLLM] --chat-template, path to a custom chat template file (.jinja); needed "
            "to support /v1/chat/completions when tokenizer_config.json has no "
            "chat_template field (e.g. some base or quantized builds)"
        ),
    )
    vllm_tool_call_parser: str = Field(
        default="auto",
        description=(
            "[vLLM] Tool-call parser. 'auto' (default) infers it from the model's chat "
            "template and enables tool calling; 'off' serves chat only; any other value "
            "is passed to vLLM as-is (e.g. hermes/qwen3_coder/qwen3_xml/gemma4/"
            "llama3_json/mistral/deepseek_v3). vLLM requires --enable-auto-tool-choice "
            "and --tool-call-parser together, so they are emitted as a pair or not at all. "
            "When auto-detection finds no recognised tool-call syntax, tool calling stays "
            "off and the reason is logged"
        ),
    )
    vllm_reasoning_parser: str | None = Field(
        default=None,
        description=(
            "[vLLM] Reasoning parser for thinking models. Unset (default) uses a "
            "checked default for the few models that have one (MiniCPM5: qwen3) and "
            "no parser otherwise; 'off' emits no --reasoning-parser flag; any other "
            "value (deepseek_r1/qwen3/openai_gptoss/glm45...) is passed to vLLM as-is "
            "to split reasoning_content from the final content/tool_calls. There is "
            "deliberately no 'auto' mode (unlike vllm_tool_call_parser), because a "
            "reasoning parser cannot be reliably auto-detected"
        ),
    )

    @field_validator("vllm_chat_template", mode="before")
    @classmethod
    def _normalize_vllm_chat_template(cls, v: Any) -> Any:  # noqa: ANN401 - pydantic pre-validator accepts arbitrary raw input
        """Normalize an empty chat_template string to None."""
        if v is None:
            return None
        if isinstance(v, str):
            stripped = v.strip()
            return stripped or None
        return v

    @field_validator("vllm_hf_overrides", mode="before")
    @classmethod
    def _normalize_vllm_hf_overrides(cls, v: Any) -> Any:  # noqa: ANN401 - pydantic pre-validator accepts arbitrary raw input
        """Accept a dict/list or a JSON string; an empty string counts as unset."""
        if v is None:
            return None
        if isinstance(v, str):
            stripped = v.strip()
            return stripped or None
        if isinstance(v, (dict, list)):
            return v
        raise ValueError("vllm_hf_overrides must be a dict, list, JSON string, or None")

    @field_validator("vllm_cpu_offload_params", mode="before")
    @classmethod
    def _normalize_vllm_cpu_offload_params(cls, v: Any) -> Any:  # noqa: ANN401 - pydantic pre-validator accepts arbitrary raw input
        """
        Accept a list or a comma/space separated string; drop blanks and repeats.

        A form field naturally produces ``"experts"`` or ``"experts, shared_expert"``,
        and an empty selection produces ``[]`` or ``""``. Both empty forms mean "no
        restriction", which vLLM spells as leaving the flag out, so they become None.
        """
        if v is None:
            return None
        if isinstance(v, str):
            v = v.replace(",", " ").split()
        if not isinstance(v, (list, tuple)):
            return v  # not a list: let the list[str] type check reject it with a 422
        out: list[str] = []
        for item in v:
            name = str(item).strip()
            if name and name not in out:
                out.append(name)
        return out or None

    @field_validator("vllm_kv_offloading_disk_path", mode="before")
    @classmethod
    def _normalize_vllm_kv_offloading_disk_path(cls, v: Any) -> Any:  # noqa: ANN401 - pydantic pre-validator accepts arbitrary raw input
        """
        Blank means no disk tier; anything else becomes an absolute path.

        Resolved here, in the service process that also launches vLLM, so the path
        reported by /inference/status is the one actually written to. A relative path
        would otherwise depend on which launcher started the service.
        """
        if v is None:
            return None
        if not isinstance(v, str):
            return v  # not a string: let the str type check reject it with a 422
        stripped = v.strip()
        if not stripped:
            return None
        return os.path.abspath(os.path.expanduser(stripped))


class StrataConfigFields(BaseModel):
    """
    Everything the Strata engine reads. See :class:`LlamaServerConfigFields` on grouping.

    Only what a first-time user sets is a field here. The rest of Strata's start-up flags
    (KV format and residency, speculative decoding, the expert cache) live in the run config
    its setup writes, which strata_config_path points at; strata_extra_args sets any of
    them for one load without editing that file.
    Always on where the engine has it: deep sleep (POST /inference/sleep frees the GPU in
    about 2 s and keeps the conversation; the BUILD.json beside STRATA_ENGINE_BINARY says
    whether this build has it, and an Intel Arc one does not), saving the conversation on
    unload and restoring it on the next load. Image input follows the run config unless
    strata_vision says otherwise.
    """

    strata_config_path: str | None = Field(
        default=None,
        description=(
            "[Strata] The model's Strata run config (the strata-<model>.json Strata's "
            "setup writes: pack, GGUF shards, vision encoder, and the advanced start-up "
            "flags). Optional: when omitted, the one in STRATA_HOME whose first GGUF "
            "shard is model_path is used"
        ),
    )
    strata_max_context: int | None = Field(
        default=None,
        ge=1024,
        description="[Strata] Context length in tokens; when omitted, the run config's value",
    )
    strata_vram_limit_gb: float | None = Field(
        default=None,
        gt=0,
        description=(
            "[Strata] Most VRAM the model may take while awake, in GB. Strata sizes its "
            "expert cache to fill the GPU; this leaves the rest free for other programs "
            "(turned into --vram-reserve-mib from the VRAM free at load). More is faster: "
            "decode measured 72-84 tok/s at ~15 GB against 45-54 at ~8 GB, so rather "
            "than a low limit, leave it unset and POST /inference/sleep when another "
            "program needs the GPU. When omitted, the run config's reserve"
        ),
    )
    strata_auto_wake: bool = Field(
        default=True,
        description=(
            "[Strata] With the model asleep, a generation request wakes it first "
            "(true, default) or is refused with HTTP 503 (false) -- turn it off while "
            "another program holds the GPU the model gave up"
        ),
    )
    strata_extra_args: list[str] | None = Field(
        default=None,
        description=(
            "[Strata] Engine flags set over the run config's args, e.g. "
            '["--resident-budget-gib", "13.3", "--sleep-backup", "file"]. Each flag replaces '
            "the run config's own (with its values) or is added; --resident-budget-gib and "
            "--resident-experts replace each other. The run config file is not changed"
        ),
    )
    strata_vision: bool | None = Field(
        default=None,
        description=(
            "[Strata] Image input. true: on, adding Strata's image encoder when the run "
            "config has none (STRATA_VISION_BINARY, the model's GGUF, and strata_mmproj or "
            "an mmproj GGUF found beside the model or one folder up); false: off, which "
            "also frees the encoder's ~1 GB of RAM; omitted: as the run config has it"
        ),
    )
    strata_mmproj: str | None = Field(
        default=None,
        description=(
            "[Strata] The image projector (mmproj .gguf) for image input; when omitted, the "
            "run config's, else one found beside the model's GGUF or one folder up"
        ),
    )


class InferenceConfig(
    LlamaServerConfigFields,
    VllmConfigFields,
    StrataConfigFields,
    InferenceSharedFields,
):
    """
    Inference config - uses the Hugging Face Transformers format directly.

    Examples:
    {
        "model_name": "Qwen/Qwen3-4B",
        "quantization": "none",
        "device_map": "auto",
        "model_total_memory": "15GB",
        "max_memory": {"0": "5GB", "cpu": "5GB"},
        "offload_folder": "./offload"
    }
    or
    {
        "model_name": "Qwen/Qwen3-8B",
        "quantization": "none",
        "model_total_memory": "20GB",
        "device_map": "cpu"
    }
    """

    # Reject unknown keys instead of dropping them. pydantic's default is to
    # ignore them in silence, which turned a wrong load into an HTTP 200: a
    # sizing recommendation from /estimate_memory/gguf/check pasted straight into
    # load_model lost its n_cpu_moe and loaded a full offload that filled the
    # card, with a success response. A 422 naming the field is the difference
    # between a typo and a mystery.
    model_config = ConfigDict(extra="forbid")

    # pydantic idiom: narrow the optional parent field (str | None) to required str.
    model_name: str = Field(..., description="Model name or path")  # pyright: ignore[reportGeneralTypeIssues]
    quantization: QuantizationType = Field(
        default=QuantizationType.NONE,
        description="Quantization type: none, int8, int4, nf4, fp4",
    )
    torch_dtype: str = Field(default="auto", description="Torch dtype")
    trust_remote_code: bool = Field(default=True, description="Trust remote code")
    use_cache: bool = Field(default=True, description="Use KV cache")

    @field_validator("device_map")
    @classmethod
    def _check_device_map(cls, v: str | dict | None) -> str | dict | None:
        """
        Refuse a string transformers would not take, before it reaches the worker.

        Any non-empty string used to pass straight to from_pretrained, so "none" (once
        offered by /config/offload_types) failed the load with transformers' own
        ValueError, minutes later and in the worker. Mapping it to None is no fix:
        no device_map loads onto the CPU.
        """
        if not isinstance(v, str):
            return v
        name = v.strip()
        if name in DEVICE_MAP_STRATEGIES or _DEVICE_NAME.fullmatch(name):
            return name
        raise ValueError(
            f"device_map {v!r} is not a device or a placement strategy: use a device such "
            f"as 'cuda:0', 'xpu:0' or 'cpu', or one of {', '.join(DEVICE_MAP_STRATEGIES)}"
        )

    @field_validator("llama_server_host")
    @classmethod
    def _keep_llama_server_on_loopback(cls, v: str) -> str:
        """The server this service starts listens on this machine only -- see server_args."""
        if not is_loopback_host(v):
            raise ValueError(
                "llama_server_host must be a loopback address (127.0.0.1, ::1 or localhost): "
                "the server is reached through this service, never directly"
            )
        return v

    @field_validator("llama_server_url")
    @classmethod
    def _keep_llama_server_url_on_loopback(cls, v: str | None) -> str | None:
        """
        A request may point at a llama-server of its own, but only on this machine.

        The service connects to whatever this names and sends it every prompt, with
        LLAMA_SERVER_API_KEY. Anywhere else, a request could make this machine call into
        its network on the request's behalf. A server elsewhere is the operator's to
        configure, through LLAMA_SERVER_URL, which this does not touch.
        """
        if v is None or not v.strip():
            return v
        parts = urlsplit(v.strip())
        if parts.scheme not in ("http", "https") or not is_loopback_host(parts.hostname):
            raise ValueError(
                "llama_server_url must be an http(s) address on this machine "
                "(127.0.0.1, ::1 or localhost); set LLAMA_SERVER_URL for a server elsewhere"
            )
        return v

    @field_validator("llama_server_extra_args")
    @classmethod
    def _refuse_reserved_llama_flags(cls, v: list[str] | None) -> list[str] | None:
        """Flags that decide who can reach llama-server belong to this service."""
        if found := reserved_flags_in(v, LLAMA_SERVER_RESERVED_FLAGS):
            raise ValueError(
                f"llama_server_extra_args cannot set {', '.join(found)}: this service decides "
                "where the server listens, who may use it and what it writes"
            )
        return v

    @field_validator("vllm_server_extra_args")
    @classmethod
    def _refuse_reserved_vllm_flags(cls, v: list[str] | None) -> list[str] | None:
        """Flags that decide who can reach vLLM, or what code it loads, belong to this service."""
        if found := reserved_flags_in(v, VLLM_SERVER_RESERVED_FLAGS):
            raise ValueError(
                f"vllm_server_extra_args cannot set {', '.join(found)}: this service decides "
                "where the server listens, who may use it and what it loads"
            )
        return v

    @field_validator("strata_extra_args")
    @classmethod
    def _check_strata_extra_args(cls, v: list[str] | None) -> list[str] | None:
        """Flags only, none this service runs the engine with or that write files."""
        if v is None:
            return v
        args = [str(a).strip() for a in v if str(a).strip()]
        if args and not is_flag(args[0]):
            raise ValueError(
                f"strata_extra_args must start with a flag, not {args[0]!r}: each value "
                "follows the flag it belongs to"
            )
        if found := reserved_flags_in(args, STRATA_RESERVED_FLAGS):
            raise ValueError(
                f"strata_extra_args cannot set {', '.join(found)}: this service runs the "
                "engine as a server with deep sleep on, and does not let a load write files "
                "the engine is pointed at (image input is strata_vision)"
            )
        return args

    @model_validator(mode="after")
    def _strata_fields_or_extra_args(self) -> "InferenceConfig":
        """One place per setting: a field and the same flag in extra_args would disagree."""
        flags = {flag for flag, _ in flag_groups(self.strata_extra_args or [])}
        for field, flag in (
            ("strata_max_context", "--max-context"),
            ("strata_vram_limit_gb", "--vram-reserve-mib"),
        ):
            if flag in flags and getattr(self, field) is not None:
                raise ValueError(f"set {field} or {flag} in strata_extra_args, not both")
        return self

    @model_validator(mode="after")
    def _sync_llama_server_extra_args(self) -> "InferenceConfig":
        """
        Fold flags in ``llama_server_extra_args`` back into the fields that own them.

        llama-server applies the last occurrence of a repeated flag and this engine
        appends extra_args last, so a flag written there already wins at the process
        level. What it did not do was reach the config: ``-c 32768`` alongside
        ``n_ctx=128000`` ran at 32768 while /inference/status went on reporting 128000,
        and nothing downstream -- a client sizing its history against the window, an
        operator reading the status -- could see the difference. Writing the value back
        makes the config that is reported the config that is in effect.

        Only fields declaring a ``cli_key`` are folded. Everything else in extra_args
        (``--mlock``, ``-ctk``, an unrecognised flag) is left alone: it has no
        structured form here, so there is nothing to keep in sync.
        """
        self.llama_server_extra_arg_overrides = None
        if self.engine != InferenceEngine.LLAMA_SERVER or not self.llama_server_extra_args:
            return self

        # Imported here rather than at module scope: the parser lives in the inference
        # package, which sits above this module in the import order. It also owns the
        # flag alias table (-ngl / --gpu-layers / --n-gpu-layers, --flag=value), so this
        # side declares only which parsed key a field is the structured form of.
        from .inference.gguf_estimator import parse_llama_server_args

        try:
            parsed = parse_llama_server_args(self.llama_server_extra_args)
        except Exception:  # pragma: no cover - a malformed arg must not block the load
            return self

        parsed_settings = parsed.get("settings") or {}
        overrides: list[str] = []
        for cli_key, field_name in LlamaServerConfigFields.cli_key_owners().items():
            if cli_key not in parsed_settings:
                continue
            value = parsed_settings[cli_key]
            # The parser reports an unparseable value as None and warns; keep ours.
            if value is None or value == getattr(self, field_name):
                continue
            object.__setattr__(self, field_name, value)
            overrides.append(field_name)

        self.llama_server_extra_arg_overrides = overrides or None
        return self

    @model_validator(mode="after")
    def _validate_vllm_offload(self) -> "InferenceConfig":
        """
        Reject offload settings that would load fine and quietly do nothing.

        1. ``vllm_cpu_offload_params`` only narrows ``vllm_cpu_offload_gb``; with a 0 GB
           budget it names weights to offload and offloads none of them.
        2. The disk tier is reached through the DRAM tier: vLLM copies a block from
           disk into DRAM before the GPU can load it. With no DRAM tier there is no
           connector at all, and the disk path would be ignored.
        3. ``vllm_server_extra_args`` is appended last, so a repeated flag there wins.
           ``--kv-transfer-config`` replaces the whole connector config, so the disk
           tier would vanish while /inference/status kept reporting it; the same holds
           for ``--cpu-offload-params``. And ``--no-enable-prefix-caching`` leaves the
           offload tiers with no block hashes to store or look up.
        """
        if self.vllm_cpu_offload_params and self.vllm_cpu_offload_gb <= 0:
            raise ValueError(
                "vllm_cpu_offload_params is set but vllm_cpu_offload_gb is 0: it only "
                "chooses which weights the offload budget goes to, so nothing would be "
                "offloaded. Set vllm_cpu_offload_gb, or drop vllm_cpu_offload_params"
            )

        kv_offload_on = bool(self.vllm_kv_offloading_size and self.vllm_kv_offloading_size > 0)
        if self.vllm_kv_offloading_disk_max_gb and not self.vllm_kv_offloading_disk_path:
            raise ValueError(
                "vllm_kv_offloading_disk_max_gb caps the disk KV tier, but "
                "vllm_kv_offloading_disk_path is not set, so there is no tier to cap"
            )
        if self.vllm_kv_offloading_disk_path and not kv_offload_on:
            raise ValueError(
                "vllm_kv_offloading_disk_path needs vllm_kv_offloading_size > 0: blocks on "
                "disk are loaded back through the DRAM tier, so without one the disk tier "
                "is never used. Size it to hold the longest prefix you want to reuse"
            )

        extra = [str(a).split("=", 1)[0] for a in (self.vllm_server_extra_args or [])]
        conflicts = []
        if self.vllm_kv_offloading_disk_path and "--kv-transfer-config" in extra:
            conflicts.append("--kv-transfer-config replaces vllm_kv_offloading_disk_path")
        if self.vllm_cpu_offload_params and "--cpu-offload-params" in extra:
            conflicts.append("--cpu-offload-params overrides vllm_cpu_offload_params")
        if kv_offload_on and "--no-enable-prefix-caching" in extra:
            conflicts.append(
                "--no-enable-prefix-caching leaves vllm_kv_offloading_size nothing to offload"
            )
        if conflicts:
            raise ValueError(
                "vllm_server_extra_args conflicts with the offload fields: "
                + "; ".join(conflicts)
                + ". Set it in one place only"
            )
        return self


class ChatRequest(BaseModel):
    """Chat request."""

    message: str = Field(..., description="User message")
    max_new_tokens: int = Field(default=512, description="Max tokens to generate")
    temperature: float = Field(default=0.7, description="Temperature", ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, description="Top-p sampling", ge=0.0, le=1.0)
    top_k: int = Field(default=50, description="Top-k sampling", ge=0)
    repetition_penalty: float = Field(default=1.1, description="Repetition penalty", ge=1.0)
    stream: bool = Field(default=True, description="Whether to stream the response")
    system_prompt: str | None = Field(default=None, description="System prompt")

    # Timeout control
    total_timeout: int = Field(
        default_factory=lambda: DEFAULT_GENERATION_TIMEOUT,
        description=(
            "Total generation timeout in seconds; generation stops once exceeded. "
            "Defaults to the DEFAULT_GENERATION_TIMEOUT setting"
        ),
        ge=10,
    )

    # Chat template control
    enable_thinking: bool | None = Field(
        default=True,
        description=(
            "Enable thinking mode (for models that support it, e.g. DeepSeek, QwQ). "
            "None = use the model default"
        ),
    )

    # RAG control
    use_rag: bool = Field(
        default=False, description="Whether to run RAG retrieval and inject context"
    )
    rag_top_k: int = Field(default=3, description="Number of documents RAG returns", ge=1, le=50)
    rag_query: str | None = Field(
        default=None, description="Override the user message as the RAG query"
    )
    rag_include_sources: bool = Field(
        default=True, description="Whether to include sources in the prompt"
    )

    # Hybrid session management
    session_id: str | None = Field(
        default=None,
        description="Session ID; when set, history can be kept on the backend",
    )
    reset_history: bool = Field(
        default=False,
        description="Whether to reset session history before this request (needs session_id)",
    )
    # Optional: history passed straight from the frontend (takes precedence when set)
    # Structure mirrors OpenAI: [{role: user|assistant|system, content: str}]
    history: list[dict[str, str]] | None = Field(
        default=None,
        description="Optional conversation history; overrides the backend copy when set",
    )
    images: list[str] | None = Field(
        default=None,
        description=(
            "Optional image inputs (only effective on multimodal models). "
            "Each item may be a local file path, an http(s) URL, or data:image/...;base64,..."
        ),
        max_length=8,
    )
    request_id: str | None = Field(
        default=None,
        description=(
            "Optional request ID. Once set it can be used with /inference/stop_generation "
            "to stop exactly this request"
        ),
    )


class OpenAIChatMessage(BaseModel):
    """OpenAI-compatible message format."""

    role: str = Field(..., description="Message role, e.g. system/user/assistant")
    content: str | list[dict[str, Any]] | None = Field(
        default="",
        description="Message content; a string, or an OpenAI multimodal content parts list",
    )
    name: str | None = Field(
        default=None,
        description="Optional name field, common on tool/function messages",
    )
    tool_calls: list[dict[str, Any]] | None = Field(
        default=None, description="Tool call list in an assistant message"
    )
    tool_call_id: str | None = Field(
        default=None, description="The tool_call_id this tool message answers"
    )


class OpenAIChatCompletionRequest(BaseModel):
    """OpenAI-compatible /v1/chat/completions request."""

    model_config = ConfigDict(populate_by_name=True)

    model: str | None = Field(default=None, description="Model name (compatibility field)")
    messages: list[OpenAIChatMessage] = Field(
        ..., min_length=1, description="Multi-turn conversation messages"
    )
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    top_k: int = Field(default=50, ge=0)
    total_timeout: int | None = Field(
        default_factory=lambda: DEFAULT_GENERATION_TIMEOUT,
        ge=10,
        description=(
            "Total generation timeout in seconds; defaults to the "
            "DEFAULT_GENERATION_TIMEOUT setting"
        ),
    )
    max_tokens: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Max tokens to generate; omitted means until EOS or the context is "
            "full, as in the OpenAI API"
        ),
        validation_alias=AliasChoices("max_tokens", "max_completion_tokens"),
    )
    presence_penalty: float | None = Field(
        default=None,
        ge=-2.0,
        le=2.0,
        description=(
            "OpenAI-compatible field; approximately mapped when repetition_penalty is not "
            "given explicitly"
        ),
    )
    stream: bool = Field(default=False, description="Whether to stream back over SSE")
    stream_options: dict[str, Any] | None = Field(
        default=None,
        description="OpenAI-compatible stream_options, e.g. {'include_usage': true}",
    )
    user: str | None = Field(
        default=None, description="End-user identifier (can map to session_id)"
    )

    # Backend extension fields below, kept aligned with /inference/chat
    repetition_penalty: float = Field(default=1.1, ge=1.0)
    session_id: str | None = Field(default=None)
    reset_history: bool = Field(default=False)
    # None = "caller said nothing", which is what _resolve_enable_thinking already
    # infers from model_fields_set -- the old default=True was never read by it and
    # only advertised a default the server does not apply. Thinking stays opt-in:
    # a fine-tune never saw a <|think|> prefix, so defaulting it on silently
    # changes the prompt out from under every adapter.
    enable_thinking: bool | None = Field(default=None)
    # OpenAI's reasoning switch. Templates such as MiniCPM5's only know a boolean
    # enable_thinking, so this is folded into it when neither of the explicit
    # controls is given (see _resolve_enable_thinking).
    reasoning_effort: str | None = Field(
        default=None,
        description=(
            "OpenAI-compatible reasoning level; 'none'/'minimal' turn thinking off, "
            "any other level turns it on, unless enable_thinking is given"
        ),
    )
    # Strata only: this request's AMX CPU share (the engine's strata_tune.amx). None = the
    # engine's start-up setting; other engines never see it.
    strata_amx: bool | None = Field(
        default=None,
        description="Strata: turn the AMX CPU prefill share on or off for this request",
    )
    chat_template_kwargs: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Compatible with extra_body.chat_template_kwargs, e.g. {'enable_thinking': false}"
        ),
    )
    use_rag: bool = Field(default=False)
    rag_top_k: int = Field(default=3, ge=1, le=50)
    rag_query: str | None = Field(default=None)
    rag_include_sources: bool = Field(default=True)
    request_id: str | None = Field(default=None)
    tools: list[dict[str, Any]] | None = Field(
        default=None, description="OpenAI tool definition list"
    )
    tool_choice: str | dict[str, Any] | None = Field(
        default=None, description="OpenAI tool_choice setting"
    )
    # Strata prompt-cache hints. Sent where strata_tune goes (Strata, and llama-server, which
    # may front an external Strata); vLLM and the worker engines never see them.
    strata_checkpoint: bool | None = Field(
        default=None,
        description=(
            "Strata only. false marks a one-shot call (a classifier, a judge) that no later "
            "request extends: Strata keeps no conversation checkpoint for it, so it does not "
            "replace the one the next turn of the conversation needs"
        ),
    )
    strata_prefix: dict[str, StrictInt] | None = Field(
        default=None,
        description=(
            'Strata only. Where a shared prefix ends: {"messages": K}, {"message": I, '
            '"chars": N} or {"tokens": N}. Strata pins its checkpoint there. Dropped (and '
            "logged) when the messages AST sends differ from the request's up to that point"
        ),
    )

    @field_validator("strata_prefix")
    @classmethod
    def _check_strata_prefix(cls, v: dict[str, int] | None) -> dict[str, int] | None:
        """Accept exactly the shapes Strata's server accepts, so a bad one is a 422 here."""
        # PydanticCustomError, not ValueError: /v1/chat/completions returns exc.errors()
        # as the 422 body, and a ValueError in its ctx is not JSON-serializable (a 500).
        if v is None:
            return v
        if set(v) not in ({"messages"}, {"tokens"}, {"message", "chars"}):
            raise PydanticCustomError(
                "strata_prefix_shape",
                'strata_prefix must be {"messages": K}, {"message": I, "chars": N} '
                'or {"tokens": N}',
            )
        for key, value in v.items():
            least = 0 if key == "message" else 1
            if value < least:
                raise PydanticCustomError(
                    "strata_prefix_value",
                    "strata_prefix.{key} must be a whole number of {least} or more",
                    {"key": key, "least": least},
                )
        return v


class StopGenerationRequest(BaseModel):
    """Stop generation request."""

    request_id: str | None = Field(
        default=None,
        description="Optional worker request ID. When set, stops exactly that generation",
    )
    session_id: str | None = Field(
        default=None,
        description=(
            "Optional conversation session ID. Without request_id, the backend looks up the "
            "session's currently active worker request and stops it"
        ),
    )


class CleanupGenerationMemoryRequest(BaseModel):
    """Cleanup generation memory request."""

    slot: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Optional slot id. When set, only that slot's cache is cleared; otherwise all "
            "visible slots are cleared"
        ),
    )


class KvDiskCleanupRequest(BaseModel):
    """Trim the vLLM disk KV tier on demand."""

    target_gb: float = Field(
        default=0.0,
        ge=0.0,
        description=(
            "Size (GiB) to trim the disk KV tier down to, least recently used blocks "
            "first. 0 (the default) empties it"
        ),
    )


class KvDiskUsageResponse(BaseModel):
    """What the vLLM disk KV tier holds right now."""

    path: str = Field(description="vllm_kv_offloading_disk_path of the current model")
    max_gb: float | None = Field(
        default=None, description="vllm_kv_offloading_disk_max_gb; null when uncapped"
    )
    total_bytes: int = Field(description="Bytes of block files plus in-flight temp files")
    blocks: int = Field(description="Distinct KV blocks (one hash across all groups)")
    block_files: int = Field(description="Block files on disk (a block has one per group)")
    temp_files: int = Field(description="Temp files of writes in flight or abandoned")


class KvDiskCleanupResponse(BaseModel):
    """Result of an on-demand disk KV tier trim."""

    path: str = Field(description="vllm_kv_offloading_disk_path of the current model")
    deleted_files: int = Field(description="Files deleted")
    freed_bytes: int = Field(description="Bytes freed")
    remaining_bytes: int = Field(description="Bytes left in the tier")


class RagAddDocument(BaseModel):
    """Request to add or update a RAG document."""

    doc_id: str | None = Field(default=None, description="Document ID; generated when omitted")
    content: str = Field(..., description="Plain text content")


class TrainingConfig(BaseModel):
    """
    Training config.

    Supports three training methods:
    - full: full-parameter fine-tuning
    - lora: LoRA parameter-efficient fine-tuning
    - qlora: QLoRA quantization + LoRA fine-tuning
    """

    model_name: str = Field(
        ..., description="Model name label (the label from the models registry config)"
    )
    method: TrainingMethod = Field(..., description="Training method: lora / qlora / full")
    dataset_path: str = Field(
        ...,
        description=(
            "Training dataset: a path to a local .json / .jsonl file, or any other value, "
            "which is treated as a Hugging Face Hub dataset id. A Hub id cannot carry a "
            "config/subset or split selector, and skips the local-file format sniffing — set "
            "prompt_field/completion_field/text_field to match its columns"
        ),
    )
    output_dir: str = Field(..., description="Output folder path for the fine-tuned model files")
    offload_folder: str | None = Field(
        default=None,
        description=(
            "Per-job offload folder; overrides the DeepSpeed JSON config. Leave unset to use "
            "the DEEPSPEED_NVME_DIR setting, which is where a deployment points at its fast "
            "disk. This used to default to the relative './deepspeed_offload', which was never "
            "None and so silently made DEEPSPEED_NVME_DIR unreachable -- every run offloaded "
            "beside the code instead of to the configured NVMe"
        ),
    )
    generation_check_path: str | None = Field(
        default=None,
        description=(
            "Path to a JSON file of held-out probes to GENERATE against after training, "
            "e.g. [{'image': 'imgs/x.jpg', 'question': 'Who is this?', 'expected': 'Simon'}]. "
            "Loss cannot tell you the model learned the right rule -- a run can converge "
            "while having learned 'answer Simon for any person'. Results land in the job log"
        ),
    )

    # LoRA/QLoRA specific
    lora_r: int = Field(
        default=8,
        description=(
            "[method = LoRA/QLoRA only] LoRA rank, controls the trainable parameter count. "
            "Higher means more parameters and possibly better results, but slower training"
        ),
    )
    lora_alpha: int = Field(
        default=16,
        description=("[method = LoRA/QLoRA only] LoRA alpha scaling factor, usually 1-2x lora_r"),
    )
    lora_dropout: float = Field(
        default=0.05,
        description="[method = LoRA/QLoRA only] LoRA dropout rate, guards against overfitting",
    )
    lora_target_modules: list[str] | None = Field(
        default=None,
        description=(
            "[method = LoRA/QLoRA only] LoRA target module list, naming the layers LoRA is "
            "applied to. null uses the defaults (e.g. q_proj, k_proj, v_proj, o_proj)"
        ),
    )
    multimodal_scope: MultimodalScope = Field(
        default=MultimodalScope.TEXT_ONLY,
        description=(
            "[multimodal models only] How much of the model to train. 'text_only' trains the "
            "language tower and keeps the vision/audio encoder and its projector frozen. "
            "'text_and_bridge' also trains the projector, for image domains the encoder was "
            "not pretrained on. Ignored for text-only checkpoints"
        ),
    )

    # Training hyperparameters
    num_train_epochs: int = Field(default=3, description="Number of training epochs")
    per_device_train_batch_size: int = Field(
        default=1, description="Samples taken per training step (batch size)"
    )
    gradient_accumulation_steps: int = Field(
        default=8, description="Gradients accumulated before each parameter update"
    )
    learning_rate: float = Field(
        default=2e-4,
        description="Learning rate, controls the size of each parameter update",
    )
    warmup_steps: int = Field(
        default=100, description="Steps to warm up with a smaller learning rate"
    )
    logging_steps: int = Field(
        default=10,
        description="Steps between training progress reports (loss, step, ...)",
    )
    save_steps: int = Field(default=500, description="Steps between checkpoint saves")
    save_total_limit: int | None = Field(
        default=2,
        description="Max checkpoints to keep; the oldest are deleted beyond this",
    )
    max_seq_length: int = Field(
        default=2048,
        description="Max token length during training; longer inputs are truncated",
    )
    max_image_pixels: int | None = Field(
        default=None,
        ge=1,
        description=(
            "[image training only] Max pixels per image (width x height) fed to the vision "
            "tower. Dynamic-resolution processors (Qwen-VL family) turn a large photo into "
            "thousands of image tokens and OOM in backward -- a 1600x1501 photo costs 2350 "
            "tokens, a 768x768 cap costs 552. Images are downscaled to fit, never upscaled; "
            "the dataset files are left untouched. None keeps the checkpoint's own limit. "
            "Ignored by fixed-resolution processors, which already resize to a set size."
        ),
    )

    # Dataset field configuration - pick one of the three training modes
    text_field: str | None = Field(
        default="text",
        description=(
            "[Training mode 1] Single-field mode: predict later turns from earlier ones. "
            "Names the dataset field, e.g. 'text'. Mutually exclusive with the other modes"
        ),
    )
    prompt_field: str | None = Field(
        default=None,
        description=(
            "[Training mode 2] Two-field mode: separates question from answer. Names the "
            "dataset prompt field, e.g. 'prompt'. Must be used with completion_field"
        ),
    )
    completion_field: str | None = Field(
        default=None,
        description=(
            "[Training mode 2] Two-field mode: separates question from answer. Names the "
            "dataset completion field, e.g. 'completion'. Must be used with prompt_field"
        ),
    )
    messages_field: str | None = Field(
        default=None,
        description=(
            "[Training mode 3] OpenAI chat format mode: the dataset has a messages field "
            "(list of {role, content}). TRL applies the model's chat template automatically "
            "and computes loss on assistant tokens only. Left empty, a messages field in the "
            "dataset is detected automatically"
        ),
    )
    # Evaluation / held-out test set
    eval_split_ratio: float | None = Field(
        default=None,
        ge=0.0,
        lt=1.0,
        description=(
            "Fraction of the training set held out as a test set (0~1, e.g. 0.1 means 10%). "
            "Empty or 0 skips evaluation. The held-out data is evaluated periodically during "
            "training and once more after training ends"
        ),
    )
    eval_steps: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Steps between test-set evaluations. Defaults to logging_steps when empty. Only "
            "effective when eval_split_ratio is set"
        ),
    )
    eval_split_seed: int = Field(
        default=42,
        description=(
            "Random seed for the test-set split, so the same data always yields the same split"
        ),
    )
    save_tokenizer: bool = Field(
        default=True,
        description="Whether to save the tokenizer to the output dir after training",
    )

    # DeepSpeed settings
    use_deepspeed: bool = Field(
        default=False,
        description=(
            "Whether to train with DeepSpeed offload (needs deepspeed_config or "
            "deepspeed_profile when enabled)"
        ),
    )
    deepspeed_config: str | None = Field(
        default=None,
        description=(
            "[Option 1] Full path to a detailed DeepSpeed config file, e.g. "
            "'./my_deepspeed.json'. Use either this or deepspeed_profile"
        ),
    )
    deepspeed_profile: str | None = Field(
        default=None,
        description=(
            "[Option 2] DeepSpeed config profile name, loaded automatically from "
            "service/configs/deepspeed/<profile>.json. Use either this or deepspeed_config"
        ),
    )
    # SFTTrainer specific
    use_sft_trainer: bool = Field(
        default=True,
        description="Whether to train with TRL's SFTTrainer (recommended for instruction tuning)",
    )
    packing: bool = Field(
        default=False,
        description=(
            "[use_sft_trainer=True only] Whether to enable packing (pack several short "
            "sequences into one long sequence for better training throughput)"
        ),
    )
    gradient_checkpointing: bool = Field(
        default=True,
        description=(
            "Whether to enable gradient checkpointing (trades compute time for memory; "
            "essential for large-model training)"
        ),
    )
    use_flash_attention: bool = Field(
        default=False,
        description=(
            "Whether to enable Triton-accelerated attention: tries flash_attention_2 first "
            "(needs the flash-attn package), falling back to PyTorch's built-in sdpa (also a "
            "Triton kernel) when unavailable. Speeds up attention and lowers VRAM usage"
        ),
    )
    num_gpus: int = Field(
        default=1,
        ge=1,
        validation_alias=AliasChoices("num_gpus", "num_gpu"),
        description=(
            "GPU count used for fine-tuning. 1 = single GPU (default); >1 launches multi-GPU "
            "distributed training via deepspeed (NVIDIA only) on the first num_gpus cards the "
            "service may use. A CUDA_VISIBLE_DEVICES the service runs with limits those cards; "
            "asking for more than are visible is refused (400). With gpu_indexes set it is "
            "derived from it, and a different value is refused (400)"
        ),
    )
    gpu_indexes: list[int] | None = Field(
        default=None,
        description=(
            "GPUs to fine-tune on, by the index GET /system/resources gives them "
            "(gpus[].index), as for POST /inference/load_model. Omitted: the first card "
            "(num_gpus 1) or the first num_gpus visible NVIDIA cards. An empty list is "
            "refused (400). Order does not matter. Cards must be of one vendor, the one this "
            "backend's environment runs (TRUSTA_ACCEL); more than one card needs NVIDIA"
        ),
    )

    @field_validator(
        "text_field",
        "prompt_field",
        "completion_field",
        "messages_field",
        "deepspeed_config",
        "deepspeed_profile",
        mode="before",
    )
    @classmethod
    def _normalize_optional_str(cls, v: Any) -> Any:  # noqa: ANN401 - pydantic pre-validator accepts arbitrary raw input
        """
        Normalize optional string fields.

        The frontend and other callers often use an empty string "" for "not set"; convert it
        to None to remove the ambiguity. Strings are also stripped.
        """
        if v is None:
            return None
        if isinstance(v, str):
            stripped = v.strip()
            return stripped or None
        return v

    @model_validator(mode="after")
    def _validate_qlora_scope(self) -> "TrainingConfig":
        """
        Refuse QLoRA together with a trainable cross-modal bridge.

        Scope B trains the bridge in full via peft `modules_to_save`, but under
        QLoRA the bridge is itself quantized -- `get_keys_to_not_convert` spares
        only tied/output modules, so the projector becomes a 4-bit Linear. peft
        then calls `requires_grad_(True)` on a uint8 tensor, which torch
        rejects. It fails inside `get_peft_model`, before training, but the
        message points at dtypes rather than at the combination that caused it.
        """
        if (
            self.method is TrainingMethod.QLORA
            and self.multimodal_scope is MultimodalScope.TEXT_AND_BRIDGE
        ):
            raise ValueError(
                f"method='qlora' cannot be combined with "
                f"multimodal_scope='{MultimodalScope.TEXT_AND_BRIDGE}': the bridge is "
                "quantized to 4-bit along with the rest of the model, and a quantized "
                "tensor cannot be made trainable. Use method='lora' to train the bridge, "
                f"or keep QLoRA with multimodal_scope='{MultimodalScope.TEXT_ONLY}'."
            )
        return self

    @model_validator(mode="after")
    def _validate_deepspeed_selection(self) -> "TrainingConfig":
        """
        Require a config or a profile whenever DeepSpeed is enabled.

        Without one, `_resolve_deepspeed_config` returns None and only warns:
        TrainingArguments gets `deepspeed=None`, so ZeRO-3 is silently off and
        the whole model sits on the GPU -- an OOM that looks like the profile
        was simply too ambitious. Asking for offload and getting none is never
        what the caller meant, so refuse it up front.
        """
        if self.use_deepspeed and not (self.deepspeed_config or self.deepspeed_profile):
            raise ValueError(
                "use_deepspeed=True requires either 'deepspeed_config' (a path to a JSON "
                "file) or 'deepspeed_profile' (a name under service/configs/deepspeed/). "
                "Without one, DeepSpeed would be silently disabled and the model would be "
                "loaded entirely onto the GPU."
            )
        return self

    @model_validator(mode="after")
    def _validate_dataset_fields(self) -> "TrainingConfig":
        """
        Validate dataset field configuration.

        - prompt_field and completion_field must both be set or both be omitted.
        - messages_field cannot be combined with prompt_field/completion_field.
        - The three modes are mutually exclusive (if none is set, dataset_loader auto-detects).
        """
        has_prompt = bool(self.prompt_field)
        has_completion = bool(self.completion_field)
        has_messages = bool(self.messages_field)

        if has_prompt != has_completion:
            raise ValueError(
                "prompt_field and completion_field must both be set or both be empty/None."
            )
        if has_messages and (has_prompt or has_completion):
            raise ValueError(
                "messages_field cannot be combined with prompt_field/completion_field; "
                "the three training modes are mutually exclusive."
            )
        return self


class DeviceAllocation(BaseModel):
    """Device allocation statistics."""

    summary: str | None = Field(
        default=None, description="Module count per device, e.g. 'cuda:0:30, cpu:10'"
    )
    total_modules: int | None = Field(default=None, description="Total module count of the model")
    layer_lines: list[str] | None = Field(
        default=None,
        description="Per-layer allocation, e.g. ['model.layers.0 -> cuda:0', ...]",
    )


class ModelStatus(InferenceSharedFields):
    """Model status."""

    loaded: bool = Field(default=False, description="Whether the model is loaded")
    is_loading: bool = Field(default=False, description="Whether the model is loading")
    sleeping: bool = Field(
        default=False,
        description=(
            "[vLLM / Strata] Loaded but asleep (POST /inference/sleep): the GPU is free "
            "and the weights wait in CPU memory. POST /inference/wake, or a request when "
            "vllm_auto_wake / strata_auto_wake is on, brings it back"
        ),
    )
    loading_error: str | None = Field(default=None, description="Load error message")
    quantization: str | None = Field(default=None, description="Quantization type")
    device: str | None = Field(default=None, description="Device")
    memory_usage: dict | None = Field(default=None, description="Memory usage")
    vllm_kv_disk_usage_bytes: int | None = Field(
        default=None,
        description=(
            "[vLLM] Bytes in the disk KV tier as of the last cap check (null without a cap); "
            "GET /inference/kv_cache/disk measures it now"
        ),
    )
    device_allocation: DeviceAllocation | None = Field(
        default=None,
        description="Actual device allocation stats (only available once loaded)",
    )
    prefill_strategy: str | None = Field(
        default=None,
        description="[llama_server] Prefill strategy, e.g. slot or cache_prompt",
    )
    llama_capabilities: list[str] | None = Field(
        default=None, description="[llama_server] Capabilities reported by /v1/models"
    )
    llama_server_binary: str | None = Field(
        default=None,
        description="[llama_server] Absolute path of the binary this load runs",
    )
    llama_server_device: str | None = Field(
        default=None,
        description=(
            "[llama_server] The --device this load runs on, whether the request named it or "
            "this service chose it for a machine set up for Intel. None: llama.cpp picked"
        ),
    )
    gpu_devices: list[dict[str, Any]] | None = Field(
        default=None,
        description=(
            "GPUs the load runs on, one entry per GPU: index (GET /system/resources), "
            "vendor, name, engine_device (the engine's own name for it: cuda:0, Vulkan1, "
            "level_zero:0). From gpu_indexes, or for llama_server from the --device it was "
            "pinned to. None: the engine chose and this service cannot tell which"
        ),
    )
    llama_server_np: int | None = Field(
        default=None,
        description="[llama_server] Parallel slots (-np); -c is split across them",
    )
    llama_server_extra_arg_overrides: list[str] | None = Field(
        default=None,
        description=(
            "[llama_server] Fields whose effective value came from "
            "llama_server_extra_args rather than from the load request"
        ),
    )
    llama_model_meta: dict[str, int] | None = Field(
        default=None,
        description=(
            "[llama_server] Model metadata from /v1/models: n_ctx_train, n_params, "
            "n_embd, n_vocab, size. These describe the model file, not this load -- "
            "for the window actually served see served_context_length"
        ),
    )
    served_context_length: int | None = Field(
        default=None,
        description=(
            "Prompt window one request actually gets, as reported by the running "
            "engine: llama-server /props (per slot, already capped) or vLLM's own "
            "max_model_len. None when the engine does not report one"
        ),
    )
    slot_restore_summary: dict[str, Any] | None = Field(
        default=None, description="[llama_server] Summary of the slot restore result"
    )
    loaded_at: float | None = Field(
        default=None, description="Unix timestamp of when the model finished loading"
    )


class TrainingLog(BaseModel):
    """Training progress log."""

    timestamp: float = Field(..., description="Timestamp")
    step: int = Field(..., description="Step")
    loss: float = Field(..., description="Loss")
    learning_rate: float | None = Field(None, description="Learning Rate")
    epoch: float | None = Field(None, description="Epoch")
    accuracy: float | None = Field(None, description="Accuracy or Eval Accuracy")
    split: str = Field(
        default="train",
        description="Whether this metric comes from the training set (train) or test set (eval)",
    )


class GPULog(BaseModel):
    """Per-GPU log."""

    index: int = Field(..., description="GPU Index")
    name: str = Field(..., description="GPU Name")
    gpu_util_percent: float = Field(..., description="GPU Util %")
    gpu_memory_used_gb: float = Field(..., description="Used Memory (GB)")
    gpu_memory_total_gb: float = Field(..., description="Total Memory (GB)")
    temperature: float | None = Field(None, description="Temperature (C)")


class ResourceLog(BaseModel):
    """System resource log (field structure matches /system/resources)."""

    timestamp: float = Field(..., description="Timestamp")
    cpu: Optional["CPUInfo"] = Field(default=None, description="CPU/RAM resource info")
    gpu: Optional["GPUResource"] = Field(default=None, description="GPU resource info")
    disk: Optional["DiskResource"] = Field(default=None, description="Disk resource info")


class TrainingHistoryResponse(BaseModel):
    """Training history response."""

    session_id: str
    logs: list[TrainingLog]
    eval_logs: list[TrainingLog] = Field(
        default_factory=list,
        description=(
            "Held-out test set evaluation metrics, kept separate from training metrics; "
            "empty when evaluation is disabled"
        ),
    )


class SystemResourceHistoryResponse(BaseModel):
    """System resource history response."""

    session_id: str
    resources: list[ResourceLog]


class TrainingStatus(BaseModel):
    """Training status."""

    is_training: bool = Field(default=False, description="Whether training is in progress")
    progress: float = Field(default=0.0, description="Training progress (0-1)")
    current_step: int = Field(default=0, description="Current step")
    total_steps: int = Field(default=0, description="Total steps")
    loss: float | None = Field(default=None, description="Current loss")
    current_epoch: float | None = Field(default=0.0, description="Current epoch")
    total_epochs: int | None = Field(default=None, description="Total epochs")
    status: str | None = Field(default=None, description="Coarse status string")
    phase: str | None = Field(
        default=None, description="Fine-grained lifecycle phase (see core.Phase)"
    )
    phase_detail: str | None = Field(
        default=None, description="Human-readable detail for the current phase"
    )
    session_id: str | None = Field(default=None, description="Current session ID")
    job_id: str | None = Field(
        default=None, description="Job ID (alias of session_id; universal key for logs)"
    )
    error: str | None = Field(
        default=None, description="Real error message only (progress lives in `phase`)"
    )
    config: TrainingConfig | None = Field(
        default=None, description="Current or last training config"
    )


class TrainingLogEventsResponse(BaseModel):
    """Structured training-log events for a job (SSE backlog / polling)."""

    job_id: str
    cursor: int = Field(
        default=0, description="Highest event seq returned; pass as `since` next time"
    )
    events: list[dict[str, Any]] = Field(default_factory=list)


class MemoryEstimateRequest(BaseModel):
    """Memory estimate request."""

    model_name: str = Field(..., description="Model name or path")
    quantization: QuantizationType = Field(
        default=QuantizationType.NONE,
        description="Quantization type: none, int8, int4, nf4, fp4",
    )
    batch_size: int = Field(default=1, description="Batch size", ge=1, le=32)
    sequence_length: int = Field(default=2048, description="Sequence length", ge=512, le=32768)
    include_activations: bool = Field(
        default=True, description="Whether to include activation memory in the estimate"
    )


class MemoryEstimateResponse(BaseModel):
    """Memory estimate response."""

    model_name: str
    model_size_billions: float
    size_source: Literal["config", "model_name"] = Field(
        default="model_name",
        description=(
            "Where the parameter count came from. 'config' means it was counted from "
            "the checkpoint itself; 'model_name' means the config could not be read (a "
            "gated repo with no token, or private and offline) and the parameter count, "
            "hidden size and layer count were all inferred from the name. Every figure "
            "below inherits that uncertainty, so show it as an approximation rather "
            "than a measurement"
        ),
    )
    quantization: str
    memory_breakdown_gb: dict[str, float]
    overhead_details_gb: dict[str, float] | None = None
    recommendations: dict[str, float]
    offload_strategies: list[dict]
    notes: list[str]


class KvCacheType(StrEnum):
    """llama.cpp KV cache data types accepted by -ctk / -ctv."""

    F32 = "f32"
    F16 = "f16"
    BF16 = "bf16"
    Q8_0 = "q8_0"
    Q5_1 = "q5_1"
    Q5_0 = "q5_0"
    Q4_1 = "q4_1"
    Q4_0 = "q4_0"
    IQ4_NL = "iq4_nl"


class GgufEstimateBase(BaseModel):
    """llama.cpp runtime settings shared by all GGUF memory estimation requests."""

    model_path: str = Field(
        default="",
        description=(
            "Path to the GGUF file; for a sharded model the first shard is enough. "
            "May also be supplied as -m inside args."
        ),
    )
    args: str | list[str] | None = Field(
        default=None,
        validation_alias=AliasChoices("args", "llama_server_extra_args"),
        description=(
            "Extra llama-server arguments, taken verbatim from the frontend's "
            'InferenceConfig.llama_server_extra_args, e.g. ["-ncmoe","24","-ctk","q8_0"]. '
            'A single string such as "-ngl 20 -c 32768" is accepted too. Every alias is '
            "supported (-ngl/--gpu-layers/--n-gpu-layers), as is --flag=value form and "
            "-ot/--override-tensor. Values given here override the other fields of this "
            "JSON body, matching how llama-server appends these arguments last."
        ),
    )
    n_batch: int = Field(default=2048, description="Logical batch size (-b)", ge=1, le=1048576)
    n_ubatch: int = Field(default=512, description="Physical batch size (-ub)", ge=1, le=1048576)
    n_parallel: int = Field(default=1, description="Parallel sequence count (-np)", ge=1, le=256)
    flash_attn: bool = Field(default=True, description="Whether flash attention is on (-fa)")
    n_gpu: int = Field(default=1, description="Number of GPUs taking part in offload", ge=0, le=16)
    tensor_split: list[float] | None = Field(
        default=None,
        description="Multi-GPU split ratio (-ts); split evenly when omitted",
    )


class GgufEstimateRequest(GgufEstimateBase):
    """Request for a single-point GGUF memory estimate."""

    n_gpu_layers: int = Field(
        default=-1, description="Layers to offload to the GPU (-ngl); -1 means all"
    )
    n_ctx: int = Field(
        default=0,
        description="Context length (-c); 0 uses the model's trained context length",
        ge=0,
    )
    cache_type_k: KvCacheType = Field(default=KvCacheType.F16, description="K cache type (-ctk)")
    cache_type_v: KvCacheType = Field(default=KvCacheType.F16, description="V cache type (-ctv)")
    n_cpu_moe: int = Field(
        default=0,
        description="Keep the MoE expert weights of the first N layers on the CPU (-ncmoe)",
        ge=0,
    )
    cpu_moe: bool = Field(
        default=False,
        description="Keep MoE expert weights of every layer on the CPU (--cpu-moe)",
    )
    no_kv_offload: bool = Field(default=False, description="Hold the whole KV cache in host memory")
    swa_full: bool = Field(
        default=False, description="Use a full-size cache on sliding-window models"
    )
    include_per_layer: bool = Field(
        default=True, description="Whether to return the per-layer memory table"
    )
    verify: bool = Field(
        default=False,
        description=(
            "Also call llama-fit-params for exact figures; requires that binary and adds "
            "roughly a second"
        ),
    )


class GgufSweepRequest(GgufEstimateBase):
    """Request for a GGUF feasibility sweep."""

    n_gpu_layers_grid: list[int] | None = Field(
        default=None,
        description="-ngl values to sweep; a ladder is generated when omitted",
    )
    n_ctx_grid: list[int] | None = Field(
        default=None,
        description="Context lengths to sweep; common values are used when omitted",
    )
    kv_quant_grid: list[KvCacheType] | None = Field(
        default=None, description="KV cache types to sweep; defaults to [f16, q8_0]"
    )
    gpu_budget_mib: float | None = Field(
        default=None,
        description="GPU memory budget in MiB; currently free VRAM is read when omitted",
        ge=0,
    )
    host_budget_mib: float | None = Field(
        default=None,
        description="Host memory budget in MiB; currently free DRAM is read when omitted",
        ge=0,
    )
    margin_mib: float = Field(
        default=1024, description="Memory to leave free on each device, in MiB", ge=0
    )


class GgufRecommendRequest(GgufEstimateBase):
    """Request for a recommended GGUF configuration."""

    n_ctx: int = Field(
        default=0,
        description="Target context length; 0 uses the model's trained context length",
        ge=0,
    )
    n_ctx_min: int = Field(
        default=4096,
        description="Lowest context length the search may fall back to",
        ge=256,
    )
    n_ctx_max: int = Field(
        default=0,
        description=(
            "Highest context the search may grow to when spending leftover budget; "
            "0 uses the model's trained context length"
        ),
        ge=0,
    )
    target_utilization: float = Field(
        default=0.9,
        description=(
            "Fraction of the usable budget the result should reach. Does not constrain the "
            "search, only whether the response reports unexplained headroom and why"
        ),
        ge=0.0,
        le=1.0,
    )
    gpu_budget_mib: float | None = Field(
        default=None,
        description="GPU memory budget in MiB; currently free VRAM is read when omitted",
        ge=0,
    )
    host_budget_mib: float | None = Field(
        default=None,
        description="Host memory budget in MiB; currently free DRAM is read when omitted",
        ge=0,
    )
    margin_mib: float = Field(
        default=1024, description="Memory to leave free on each device, in MiB", ge=0
    )
    allow_kv_quant: bool = Field(
        default=True, description="Whether the KV cache may be quantized to make it fit"
    )
    allow_ctx_reduction: bool = Field(
        default=True, description="Whether the context may be shortened to make it fit"
    )
    kv_cache_types: list[KvCacheType] | None = Field(
        default=None,
        description=(
            "KV cache ladder the search walks, first fit wins; overrides allow_kv_quant. "
            "Pass a single type to pin it"
        ),
    )
    verify: bool = Field(
        default=True,
        description=(
            "Cross-check the final recommendation with llama-fit-params; skipped when the "
            "binary is absent"
        ),
    )


class GgufPlanRequest(GgufEstimateBase):
    """Request for a menu of GGUF configurations across GPU budgets and KV cache types."""

    gpu_budgets_mib: list[float] | None = Field(
        default=None,
        description=(
            "GPU budgets in MiB to solve for, one plan each; currently free VRAM is used "
            "when omitted"
        ),
    )
    kv_cache_types: list[KvCacheType] | None = Field(
        default=None,
        description="KV cache types to offer per budget; defaults to [f16, q8_0, q4_0]",
    )
    n_ctx: int = Field(
        default=0,
        description="Pin the context length; 0 lets each candidate grow into its budget",
        ge=0,
    )
    n_ctx_min: int = Field(
        default=4096,
        description="Lowest context length a candidate may fall back to",
        ge=256,
    )
    n_ctx_max: int = Field(
        default=0,
        description=(
            "Highest context a candidate may grow to; 0 uses the model's trained context length"
        ),
        ge=0,
    )
    host_budget_mib: float | None = Field(
        default=None,
        description="Host memory budget in MiB; currently free DRAM is read when omitted",
        ge=0,
    )
    margin_mib: float = Field(
        default=1024, description="Memory to leave free on each device, in MiB", ge=0
    )
    target_utilization: float = Field(
        default=0.9,
        description="Fraction of each budget a candidate should reach before it is called full",
        ge=0.0,
        le=1.0,
    )
    verify: bool = Field(
        default=True,
        description=(
            "Cross-check every candidate with llama-fit-params; skipped when the binary is "
            "absent. Costs roughly a second per candidate"
        ),
    )


class GgufEstimateResponse(BaseModel):
    """Response for a single-point GGUF memory estimate."""

    source: str
    model_path: str
    settings: dict[str, Any]
    model_info: dict[str, Any]
    memory_breakdown_mib: dict[str, Any]
    placement: dict[str, Any]
    per_layer_mib: list[dict[str, Any]] | None = None
    parsed_args: dict[str, Any] | None = Field(
        default=None,
        description="Parsed args: the settings applied, the flags skipped, and any warnings",
    )
    verification: dict[str, Any] | None = None
    notes: list[str]


class GgufSweepResponse(BaseModel):
    """Response for a GGUF feasibility sweep."""

    source: str
    model_path: str
    model_info: dict[str, Any]
    grid: dict[str, Any]
    budgets_mib: dict[str, Any]
    margin_mib: float
    rows: list[dict[str, Any]]
    truncated: bool
    parsed_args: dict[str, Any] | None = Field(
        default=None,
        description="Parsed args: the settings applied, the flags skipped, and any warnings",
    )


class GgufConfigCheckResponse(BaseModel):
    """Response for a GGUF pre-flight check: does this llama-server configuration fit."""

    fits: bool = Field(
        ..., description="Whether the configuration fits current VRAM, margin included"
    )
    verdict: str = Field(..., description="One of ok / gpu_short / host_short / unknown_budget")
    summary: str = Field(..., description="One-line conclusion, ready to show in the frontend")
    model_path: str
    resolved_settings: dict[str, Any] = Field(
        ...,
        description=(
            "The llama.cpp settings actually in effect, derived from the config plus "
            "llama_server_extra_args"
        ),
    )
    parsed_args: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Parsed llama_server_extra_args: the settings applied, the flags skipped, and "
            "any warnings"
        ),
    )
    model_info: dict[str, Any]
    budgets_mib: dict[str, Any]
    memory_breakdown_mib: dict[str, Any]
    placement: dict[str, Any]
    per_layer_mib: list[dict[str, Any]] | None = None
    suggestion: dict[str, Any] | None = Field(
        default=None,
        description=(
            "A workable configuration and llama-server argument string, returned when the "
            "requested one does not fit"
        ),
    )
    verification: dict[str, Any] | None = None
    notes: list[str]


class GgufRecommendResponse(BaseModel):
    """Response for a recommended GGUF configuration."""

    source: str
    model_path: str
    model_info: dict[str, Any]
    budgets_mib: dict[str, Any]
    margin_mib: float
    recommended: dict[str, Any]
    utilization: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "How fully the budget is used: usable_budget_mib, allocated_mib, headroom_mib, "
            "utilization_pct, within_budget, and the correction applied after verification"
        ),
    )
    memory_breakdown_mib: dict[str, Any]
    placement: dict[str, Any]
    host_fits: bool
    llama_server_args: str
    parsed_args: dict[str, Any] | None = Field(
        default=None,
        description="Parsed args: the settings applied, the flags skipped, and any warnings",
    )
    verification: dict[str, Any] | None = None
    notes: list[str]


class GgufPlanResponse(BaseModel):
    """Response holding one plan per GPU budget, each with several candidate settings."""

    source: str
    model_path: str
    model_info: dict[str, Any]
    margin_mib: float
    host_budget_mib: float | None = None
    kv_cache_types: list[str]
    verified: bool = Field(
        default=False,
        description="Whether the figures were confirmed with llama-fit-params",
    )
    plans: list[dict[str, Any]] = Field(
        description=(
            "One entry per GPU budget: usable_budget_mib, the ranked candidates (best "
            "offload first, then longest context), and the recommended argument string"
        )
    )
    parsed_args: dict[str, Any] | None = Field(
        default=None,
        description="Parsed args: the settings applied, the flags skipped, and any warnings",
    )
    notes: list[str]


# ==================== System Resource Models ====================


class MemoryModule(BaseModel):
    """Memory module info."""

    size: str | None = None
    type: str | None = None
    speed_mhz: int | None = None
    manufacturer: str | None = None


class MemoryInfo(BaseModel):
    """Full memory info (spec and usage combined)."""

    # Spec
    total_gb: float | None = None
    type: str | None = None
    speed_mhz: int | None = None
    modules: list[MemoryModule] = Field(default_factory=list)
    # Usage
    used_gb: float | None = None  # System DRAM used
    cached_gb: float | None = None  # OS Cache / Buffers (often contains mmap models)
    other_used_gb: float | None = None  # Reserved for breakdown / compatibility
    free_gb: float | None = None
    percent: float | None = None  # System DRAM used percent
    system_used_gb: float | None = None  # Total system used
    # scope=process with the service in its own cgroup: memory.current of that cgroup
    # and its anon / page-cache / shmem split. Includes reclaimable page cache, so it is
    # a breakdown beside used_gb (PSS), not a replacement for it.
    app_cgroup_gb: float | None = None
    app_anon_gb: float | None = None
    app_file_gb: float | None = None
    app_shmem_gb: float | None = None

    note: str | None = None


class CPUInfo(BaseModel):
    """Combined CPU info."""

    # Spec
    model: str | None = None
    cores: int | None = None
    threads: int | None = None
    architecture: str | None = None
    max_frequency_mhz: float | None = None

    # Usage
    cpu_util_percent: float | None = None

    # Sub-resources
    dram: MemoryInfo | None = None


class GPUInfo(BaseModel):
    """GPU info (spec and usage combined)."""

    index: int
    name: str
    total_gb: float
    used_gb: float | None = None
    free_gb: float | None = None
    percent: float | None = None
    gpu_util: float | None = None  # GPU Compute Usage %
    temperature: float | None = None
    vendor: str | None = None  # nvidia | intel | amd | unknown
    # Which runtime numbers this entry, and its number there. "cuda": NVML's index, the one
    # nvidia-smi prints (PCI bus order). "xpu": torch.xpu's index, which is Level Zero's.
    # None: found only by the OS (DXGI on Windows, DRM sysfs on Linux), which no torch build
    # of this install can use; llama.cpp's Vulkan build still can. ``index`` is the number a
    # load's gpu_indexes takes; these two say what it is to the engine.
    backend: str | None = None
    backend_index: int | None = None
    # An integrated adapter's "VRAM" is carved out of system RAM: it reports tens
    # of GB free while being useless as a model-loading target. Anything sizing a
    # load has to exclude these rather than sum them in. Derived from DXGI's
    # DedicatedVideoMemory, not from the vendor name -- a discrete Intel Arc must
    # stay is_integrated=False.
    is_integrated: bool = False
    # Spec mode only (None in usage mode): what this card is to the engines of the running
    # environment. A backend process runs in one environment (TRUSTA_ACCEL: the CUDA or the
    # XPU build of torch, and the llama-server and Strata builds installed with it), and can
    # only say what that one can do; the environment is the deployment's setting, changed on the
    # host by whoever runs the backend, never through the API. So every card is
    # listed, and these say which engines can load on it here and why the others cannot.
    # native_accel: the environment this card's vendor needs ("cuda" for NVIDIA, "xpu" for
    # Intel), to compare with gpu.environment.accel. A card whose native_accel differs needs
    # the other environment, for every engine.
    native_accel: str | None = None
    engines: list[str] | None = None
    # engine -> why it cannot use this card in this environment.
    engine_issues: dict[str, str] | None = None
    # The llama-server --device id this card is ("CUDA0", "Vulkan1") and its backend, also for
    # a card of the other environment, which llama_server still does not take.
    llama_device: str | None = None
    llama_backend: str | None = None
    # Spec mode only: whether POST /training/start takes this card in gpu_indexes, and why not.
    # The same check the request runs. Fine-tuning is NVIDIA's (Intel only as one card of an
    # XPU environment, without DeepSpeed); more than one card in a run needs NVIDIA.
    fine_tuning: bool | None = None
    fine_tuning_issue: str | None = None


class GpuEnvironment(BaseModel):
    """The environment the backend runs in, as far as GPU selection depends on it."""

    # The torch build: "cuda", "xpu", or None when neither TRUSTA_ACCEL nor torch says.
    accel: str | None = None
    # Engines this host can start (the same list as /health supported_engines).
    engines: list[str] = Field(default_factory=list)
    # Backends of the installed llama-server build ("CUDA", "SYCL", "Vulkan"); None when its
    # device list could not be read, with llama_error saying why.
    llama_backends: list[str] | None = None
    llama_error: str | None = None
    # The Strata engine's build, "cuda" or "sycl", when Strata is offered.
    strata_backend: str | None = None


class DiskDevice(BaseModel):
    """Physical disk device (lsblk)."""

    name: str
    size: str | None = None
    model: str | None = None
    type: str | None = None


class DiskMount(BaseModel):
    """Logical mount point (df)."""

    path: str
    total_gb: float | None = None
    used_gb: float | None = None
    free_gb: float | None = None
    percent: float | None = None
    fstype: str | None = None
    folder_size_gb: float | None = None
    read_speed_mbps: float | None = None
    write_speed_mbps: float | None = None
    error: str | None = None


class GPUResource(BaseModel):
    """Combined GPU resource model."""

    available: bool
    gpus: list[GPUInfo]
    # Spec mode only; None in usage mode and in resource history.
    environment: GpuEnvironment | None = None
    # engine -> the gpu_indexes to pre-select: the cards native to this environment (CUDA
    # first when the environment does not say), discrete ones over integrated, one for Strata.
    default_gpu_indexes: dict[str, list[int]] | None = None
    # engine -> how cards may be combined in one load: "same_backend" (one vendor, the torch
    # build's; llama_server too), "single" (Strata takes one card).
    selection_rules: dict[str, str] | None = None


class AppDiskEntry(BaseModel):
    """One location the service's data occupies on disk."""

    category: str  # "models", "offload", "runtime" or "open_files"
    path: str
    label: str | None = None  # registry label, for a model
    size_gb: float
    size_bytes: int  # exact; size_gb is rounded for display


class AppDiskUsage(BaseModel):
    """Disk space this service's own data occupies (scope=process)."""

    total_gb: float
    by_category: dict[str, float]
    entries: list[AppDiskEntry]
    skipped: list[str] = Field(default_factory=list)  # protected or unreadable paths


class DiskResource(BaseModel):
    """Combined disk resource model."""

    devices: list[DiskDevice] | None = None
    mounts: list[DiskMount]
    main: DiskMount | None = None
    app: AppDiskUsage | None = None  # only with scope=process in usage mode


class SystemResourcesResponse(BaseModel):
    """System resources API response."""

    mode: str  # "spec" or "usage"
    scope: str = "system"  # "system" (whole machine) or "process" (this service's tree)
    # scope=process only: how the service's processes were found, "cgroup" (its own
    # scope, which keeps reparented children) or "process_tree" (parent/child links).
    process_source: str | None = None
    timestamp: str
    cpu: CPUInfo
    gpu: GPUResource
    disk: DiskResource


class ModelConversionRequest(BaseModel):
    """Model conversion request."""

    model_path: str = Field(..., description="HF model path or ID")
    output_path: str | None = Field(
        default=None,
        description="Output GGUF file path; defaults to the model_path directory",
    )
    outtype: str = Field(
        default="f16",
        description="Output type, passed straight to the llama.cpp convert script",
    )


class ConversionResponse(BaseModel):
    """Conversion response."""

    job_id: str
    status: str
    message: str
