"""
Keep Qwen4-Exp's frozen n-gram embedding out of DeepSpeed ZeRO-3.

Qwen4-Exp (Qwen3.8-Flash-Next) carries a per-layer-embedding n-gram table of
~51B parameters -- 95 GiB in bf16, stored as 128 row shards. Two things make it
impossible to load under ZeRO-3 as-is:

1. ``zero.Init`` materialises every parameter whole on the local GPU before
   partitioning it, so constructing the single ``nn.Embedding`` asks a 48 GB
   card for 95 GiB and OOMs before any weight is read.
2. The checkpoint conversion mapping concatenates the 128 shards into one
   95 GiB CPU tensor -- per rank -- before handing it to the ZeRO-3 loader.

The table is a lookup, never a matmul, and LoRA never trains it. So instead:

* ``install()`` builds the model with a parameter-less placeholder where the
  ``nn.Embedding`` would be, and drops the shard-concatenate converter.
* ``attach()`` swaps the placeholder for a CPU lookup over ``np.memmap`` views
  of the checkpoint shards. Every rank maps the same files, so the page cache
  holds one copy for the whole job. It also re-reads every checkpoint-backed
  buffer: the placeholder leaves the n-gram module parameter-less, which is
  exactly the shape ``restore_zero3_skipped_buffers`` exists for, but the text
  class (``Qwen4ExpForCausalLM``) names modules ``model.layers.*`` while the
  checkpoint says ``model.language_model.layers.*``, so the generic restore
  would match nothing.
* ``prepare_zero3_moe()`` marks the sparse-MoE block a ZeRO-3 leaf, so the
  routed experts are gathered as one unit instead of tracing hooks per expert.

Only the full-precision checkpoint is supported. The FP8 release stores the
n-gram shards without a scale, so they cannot be dequantised, and transformers
skips ``zero.Init`` for any quantized load anyway.
"""

import json
import logging
import re
import struct
from typing import TYPE_CHECKING

import torch
from torch import nn

if TYPE_CHECKING:
    from pathlib import Path

    from transformers import PreTrainedModel

logger = logging.getLogger(__name__)

QWEN4_EXP_MODEL_TYPES = frozenset({"qwen4_exp", "qwen4_exp_text"})
_CONVERSION_KEY = "qwen4_exp_text"
_SHARD_RE = re.compile(r"\.ngram_embedding\.shard_(\d+)\.weight$")


def needs_ngram_offload(model_type: str | None) -> bool:
    """True for a Qwen4-Exp checkpoint loaded under DeepSpeed ZeRO-3."""
    if model_type not in QWEN4_EXP_MODEL_TYPES:
        return False
    from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled

    return bool(is_deepspeed_zero3_enabled())


class _Placeholder(nn.Module):
    """Stands in for the n-gram ``nn.Embedding`` during construction; owns no tensor."""

    def __init__(
        self, num_embeddings: int, embedding_dim: int, *args: object, **kwargs: object
    ) -> None:
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim


class ShardedCPUEmbedding(nn.Module):
    """
    Frozen embedding lookup over equal-row CPU tensors (memmap views or plain tensors).

    Registers no parameter or buffer, so ZeRO-3, PEFT and ``model.to()`` all pass
    over it. ``weight`` exists only because the n-gram module's forward reads
    ``self.ngram_embedding.weight.device`` to decide where to send the ids.
    """

    def __init__(self, shards: "list[torch.Tensor]") -> None:
        super().__init__()
        if not shards:
            raise ValueError("ShardedCPUEmbedding needs at least one shard")
        self._shards = shards
        self.rows = shards[0].shape[0]
        if any(s.shape[0] != self.rows for s in shards[:-1]):
            raise ValueError("every shard but the last must have the same number of rows")
        self.num_embeddings = sum(s.shape[0] for s in shards)
        self.embedding_dim = shards[0].shape[1]
        self._device_probe = torch.empty(0, dtype=shards[0].dtype)

    @property
    def weight(self) -> torch.Tensor:
        """Empty CPU tensor: tells the caller where the lookup runs."""
        return self._device_probe

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """Look up ``ids`` (any shape, any device); returns a CPU tensor ``(*ids.shape, dim)``."""
        flat = ids.reshape(-1).cpu()
        out = torch.empty(flat.numel(), self.embedding_dim, dtype=self._device_probe.dtype)
        shard_idx, local = flat // self.rows, flat % self.rows
        for s in shard_idx.unique().tolist():
            hit = shard_idx == s
            out[hit] = self._shards[s][local[hit]]
        return out.view(*ids.shape, self.embedding_dim)


def install() -> None:
    """
    Patch Qwen4-Exp so constructing it never allocates the n-gram table.

    Idempotent. Must run before ``from_pretrained``. Affects only the
    Qwen4-Exp n-gram class and the Qwen4-Exp conversion mapping.
    """
    from transformers.models.qwen4_exp import modeling_qwen4_exp as qwen4

    cls = qwen4.Qwen4ExpTextNGramEmbedding
    if getattr(cls, "_ast_ngram_patched", False):
        return
    original_init = cls.__init__

    def __init__(self: nn.Module, *args: object, **kwargs: object) -> None:
        # The class reads the name `nn.Embedding` from torch at call time, so
        # swapping it for the duration of __init__ is enough and nothing else
        # constructed in the meantime can see the swap (construction is serial).
        real = torch.nn.Embedding
        torch.nn.Embedding = _Placeholder  # type: ignore[misc]
        try:
            original_init(self, *args, **kwargs)  # pyright: ignore[reportArgumentType]
        finally:
            torch.nn.Embedding = real  # type: ignore[misc]

    cls.__init__ = __init__  # type: ignore[method-assign]
    cls._ast_ngram_patched = True  # type: ignore[attr-defined]

    from transformers import conversion_mapping
    from transformers.core_model_loading import WeightConverter

    base = conversion_mapping.get_checkpoint_conversion_mapping(_CONVERSION_KEY) or []
    kept = [
        c
        for c in base
        if not (
            isinstance(c, WeightConverter)
            and any("ngram_embedding" in p for p in c.source_patterns)
        )
    ]
    if len(kept) != len(base) - 1:
        raise RuntimeError(
            f"Expected exactly one n-gram shard converter in the '{_CONVERSION_KEY}' "
            f"conversion mapping, found {len(base) - len(kept)}. This transformers "
            "version loads Qwen4-Exp differently; the ZeRO-3 n-gram patch needs updating."
        )
    conversion_mapping.register_checkpoint_conversion_mapping(_CONVERSION_KEY, kept, overwrite=True)


def _normalize(key: str) -> str:
    """Map checkpoint and module names to one namespace (text class drops `language_model`)."""
    return key.replace("model.language_model.", "model.", 1)


def _memmap_bf16(path: "Path", key: str, headers: dict) -> torch.Tensor:
    """Zero-copy bf16 view of one safetensors tensor, backed by the page cache."""
    import numpy as np

    if path not in headers:
        with open(path, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            headers[path] = (8 + n, json.loads(f.read(n)))
    data_start, header = headers[path]
    meta = header[key]
    if meta["dtype"] != "BF16":
        raise ValueError(
            f"n-gram shard {key} is {meta['dtype']}, expected BF16. Only the full-precision "
            "Qwen4-Exp checkpoint can be trained under ZeRO-3 (the FP8 release stores these "
            "shards without a scale)."
        )
    begin, _ = meta["data_offsets"]
    arr = np.memmap(
        path, dtype=np.uint16, mode="r", offset=data_start + begin, shape=tuple(meta["shape"])
    )
    return torch.from_numpy(arr).view(torch.bfloat16)


def attach(model: "PreTrainedModel", model_name_or_path: str) -> tuple[int, int, int]:
    """
    Swap placeholders for memmap lookups and restore every checkpoint buffer.

    Call right after ``from_pretrained`` and before PEFT wraps the model.
    Returns ``(embeddings_attached, buffers_restored, buffers_corrected)``.
    """
    import warnings

    from transformers.models.qwen4_exp import modeling_qwen4_exp as qwen4

    from .zero3_utils import _checkpoint_buffer_sources, _open_checkpoint

    sources = _checkpoint_buffer_sources(model_name_or_path)
    if not sources:
        raise RuntimeError(f"Could not locate the checkpoint files of '{model_name_or_path}'")
    by_name = {}
    for key, path in sources.items():
        by_name.setdefault(_normalize(key), (key, path))

    # torch warns that the read-only memmap is not writable; nothing writes to it.
    warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
    headers: dict = {}
    attached = 0
    for name, module in model.named_modules():
        if not isinstance(module, qwen4.Qwen4ExpTextNGramEmbedding):
            continue
        placeholder = module.ngram_embedding
        if not isinstance(placeholder, _Placeholder):
            raise TypeError(f"{name}.ngram_embedding was built before install() ran")
        prefix = _normalize(f"{name}.ngram_embedding.shard_")
        shards = sorted(
            (int(m[1]), key, path)
            for norm, (key, path) in by_name.items()
            if norm.startswith(prefix) and (m := _SHARD_RE.search(norm))
        )
        if not shards:
            raise RuntimeError(f"No n-gram shards for {name} in '{model_name_or_path}'")
        emb = ShardedCPUEmbedding([_memmap_bf16(path, key, headers) for _, key, path in shards])
        if (emb.num_embeddings, emb.embedding_dim) != (
            placeholder.num_embeddings,
            placeholder.embedding_dim,
        ):
            raise RuntimeError(
                f"{name}: checkpoint n-gram table is {emb.num_embeddings}x{emb.embedding_dim}, "
                f"model expects {placeholder.num_embeddings}x{placeholder.embedding_dim}"
            )
        # Deliberately not an nn.Embedding: that is the whole point of the swap.
        module.ngram_embedding = emb  # pyright: ignore[reportAttributeAccessIssue]
        attached += 1

    restored = corrected = 0
    by_file: dict = {}
    for module_name, module in model.named_modules():
        prefix = f"{module_name}." if module_name else ""
        for buffer_name, buffer in module.named_buffers(recurse=False):
            hit = by_name.get(_normalize(prefix + buffer_name))
            if buffer is not None and hit is not None:
                by_file.setdefault(hit[1], []).append((buffer, hit[0]))
    for path, items in by_file.items():
        with _open_checkpoint(path) as reader:
            for buffer, key in items:
                value = reader.get_tensor(key)
                if buffer.shape != value.shape:
                    raise RuntimeError(
                        f"buffer {key}: model {tuple(buffer.shape)} vs checkpoint {tuple(value.shape)}"
                    )
                if not torch.equal(buffer.cpu(), value.to(buffer.dtype)):
                    corrected += 1
                buffer.data.copy_(value.to(device=buffer.device, dtype=buffer.dtype))
                restored += 1

    logger.info(
        f"[Qwen4ExpNGram] attached {attached} memmap n-gram table(s); "
        f"restored {restored} checkpoint buffers ({corrected} were wrong)"
    )
    return attached, restored, corrected


def prepare_zero3_moe(model: nn.Module) -> None:
    """Make the sparse-MoE block a ZeRO-3 leaf (gathered whole, not per expert)."""
    # deepspeed is a Linux-only optional dependency
    from deepspeed.utils import set_z3_leaf_modules  # pyright: ignore[reportMissingImports]
    from transformers.models.qwen4_exp import modeling_qwen4_exp as qwen4

    set_z3_leaf_modules(model, [qwen4.Qwen4ExpTextSparseMoeBlock])
