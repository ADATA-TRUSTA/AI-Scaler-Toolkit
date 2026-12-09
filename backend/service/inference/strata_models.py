"""The GGUF files Strata can run: imported by the engine and by the model registry alike."""

import functools
import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path

# The GGUF files Strata's setup installs from --gguf-dir, by the name of the first (or only)
# file: (--family, --model). It is setup's own list for the strata-sleep package the build
# carries (MODELS / FAMILIES in setup.py, "SUPPORTED_GGUFS"; the names below are what its
# model_file() returns for each model, as of Strata 0.2.28); setup refuses any other GGUF,
# the plain K-quants among them. The model list marks these (strata_supported), which is all
# the frontend offers for Strata; this is the one copy, so a Strata upgrade changes it here only.
STRATA_GGUF_MODELS: dict[str, tuple[str, str]] = {
    name.lower(): choice
    for name, choice in {
        "Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf": ("qwen", "Q2_0"),
        "Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf": ("qwen", "IQ2_XS"),
        "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf": ("qwen", "IQ3_XXS"),
        "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf": ("qwen", "IQ3_S"),
        "Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf": ("swift", "IQ2_XS"),
        "Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf": ("swift", "IQ3_XXS"),
        "Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf": ("swift", "IQ3_S"),
        "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf": ("coder", "IQ1_M"),
        "Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf": ("unsloth", "UD-IQ4_XS"),
        # Unsloth's v3.1 sets (Strata 0.2.26+). The v3.1 UD-IQ4_XS is another file under the
        # same name with four shards instead of three, so setup calls it UD-IQ4_XS-v31.
        "Qwen3.8-Flash-Next-UD-IQ1_M-00001-of-00003.gguf": ("unsloth", "UD-IQ1_M"),
        "Qwen3.8-Flash-Next-UD-Q2_0-00001-of-00003.gguf": ("unsloth", "UD-Q2_0"),
        "Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf": ("unsloth", "UD-IQ2_XS"),
        "Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00004.gguf": ("unsloth", "UD-Q2_K_XL"),
        "Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf": ("unsloth", "UD-IQ3_XXS"),
        "Qwen3.8-Flash-Next-UD-Q3_K_XL-00001-of-00004.gguf": ("unsloth", "UD-Q3_K_XL"),
        "Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf": ("unsloth", "UD-IQ4_XS-v31"),
        "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf": ("unsloth", "UD-Q4_K_XL"),
        "Qwen3.8-Flash-Next-UD-Q5_K_XL-00001-of-00006.gguf": ("unsloth", "UD-Q5_K_XL"),
        "Qwen3.8-Flash-Next-UD-Q6_K_XL-00001-of-00006.gguf": ("unsloth", "UD-Q6_K_XL"),
        "Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf": ("unsloth", "Q8_0"),
        "Qwen3.8-Flash-Next-Gyro-S-TQ1_0.gguf": ("gyro", "Gyro-S"),
        "Qwen3.8-Flash-Next-Gyro-M-TQ2_0.gguf": ("gyro", "Gyro-M"),
        # Qwen4-35B-A3B (Strata 0.2.26+): Unsloth's UD builds, run on the q4_lite engine the
        # package carries; setup prepares a trunk view and the expert pack of its own.
        "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf": ("qwen4-35b-a3b", "UD-Q4_K_XL"),
        "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf": ("qwen4-35b-a3b", "UD-IQ4_XS"),
        "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf": ("qwen4-35b-a3b", "UD-IQ3_XXS"),
        "Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf": ("qwen4-35b-a3b", "UD-Q5_K_XL"),
        "Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf": ("qwen4-35b-a3b", "UD-Q6_K_XL"),
        "Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf": ("qwen4-35b-a3b", "UD-Q8_K_XL"),
    }.items()
}


QWEN4_FAMILY = "qwen4-35b-a3b"
# Qwen4-35B-A3B's geometry as its GGUF header gives it (qwen4exp.*): the q4_lite engine runs a
# model of this shape and no other. Qwen3.8-Flash-Next is qwen4exp too, with other numbers.
QWEN4_GEOMETRY = {
    "embedding_length": 2048,
    "expert_count": 256,
    "expert_used_count": 8,
    "expert_feed_forward_length": 512,
}
QWEN4_TRUNK_BLOCKS = 40  # block_count less the in-file MTP block (nextn_predict_layers)
# Shard 1's size of each build setup takes (strata_control/qwen4_family.py's pinned files): a
# custom file runs as the build closest to it in size, as Strata's own importer does.
QWEN4_BUILD_BYTES = {
    "UD-IQ3_XXS": 17_214_963_808,
    "UD-IQ4_XS": 20_516_282_464,
    "UD-Q4_K_XL": 24_719_106_144,
    "UD-Q5_K_XL": 27_838_636_640,
    "UD-Q6_K_XL": 30_450_999_392,
    "UD-Q8_K_XL": 40_530_169_952,
}
PLE_TENSOR = "per_layer_token_embd.weight"
_SHARD = re.compile(r"^(?P<base>.+)-(?P<no>\d{5})-of-(?P<count>\d{5})\.gguf$", re.IGNORECASE)
_SCALARS = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}
_MAX_ITEMS = 1 << 20  # a header with more keys, tensors or array items than this is not read
_MAX_STRING = 1 << 20


@dataclass(frozen=True)
class StrataCustomModel:
    """
    A person's own Qwen4-35B-A3B GGUF (a fine-tune, another maker's quantization).

    Setup takes it with --custom-label and its files by role with --gguf-file, run as the
    closest build.
    """

    family: str
    model: str
    label: str
    shard1: str  # the file with the model's tensors and its header
    shard2: str  # the file with the per-layer embedding table (the same file when it is one)


@dataclass(frozen=True)
class _GgufHeader:
    kv: dict[str, object]  # scalars and strings; arrays are skipped
    offsets: dict[str, int]  # tensor name -> its data's offset from data_start
    data_start: int
    size: int


def _read_header(path: str) -> _GgufHeader | None:
    """A GGUF file's metadata and tensor offsets, reading only its header; None when it is not one."""
    try:
        with open(path, "rb") as f:
            size = os.fstat(f.fileno()).st_size

            def take(n: int) -> bytes:
                data = f.read(n)
                if len(data) != n:
                    raise ValueError("truncated header")
                return data

            def number(fmt: str) -> int | float | bool:
                return struct.unpack(fmt, take(struct.calcsize(fmt)))[0]

            def text() -> str:
                n = int(number("<Q"))
                if n > _MAX_STRING:
                    raise ValueError("string too long")
                return take(n).decode("utf-8", "replace")

            def skip_value(kind: int) -> object:
                if kind == 8:
                    return text()
                if kind == 9:
                    item, count = int(number("<I")), int(number("<Q"))
                    if count > _MAX_ITEMS:
                        raise ValueError("array too long")
                    for _ in range(count):
                        skip_value(item)
                    return None
                if kind not in _SCALARS:
                    raise ValueError(f"unknown value type {kind}")
                return number(_SCALARS[kind])

            if take(4) != b"GGUF":
                return None
            version, tensors, keys = int(number("<I")), int(number("<Q")), int(number("<Q"))
            if version < 2 or tensors > _MAX_ITEMS or keys > _MAX_ITEMS:
                return None
            kv: dict[str, object] = {}
            for _ in range(keys):
                key = text()
                value = skip_value(int(number("<I")))
                if value is not None:
                    kv[key] = value
            offsets: dict[str, int] = {}
            for _ in range(tensors):
                name = text()
                dims = int(number("<I"))
                if dims > 8:
                    raise ValueError("too many dimensions")
                take(8 * dims + 4)  # the dimensions and the type
                offsets[name] = int(number("<Q"))
            align = kv.get("general.alignment", 32)
            align = align if isinstance(align, int) and align > 0 else 32
            data_start = -(-f.tell() // align) * align
            return _GgufHeader(kv, offsets, data_start, size)
    except (OSError, ValueError, struct.error):
        return None


def _tensor_bytes(header: _GgufHeader, name: str) -> int:
    """The bytes of one tensor's data: from its offset to the next tensor's, or to the file's end."""
    start = header.offsets[name]
    after = [o for o in header.offsets.values() if o > start]
    end = min(after) if after else header.size - header.data_start
    return max(0, end - start)


def _is_qwen4_35b_a3b(kv: dict[str, object]) -> bool:
    if kv.get("general.architecture") != "qwen4exp":
        return False
    if any(kv.get(f"qwen4exp.{key}") != value for key, value in QWEN4_GEOMETRY.items()):
        return False
    blocks, mtp = kv.get("qwen4exp.block_count"), kv.get("qwen4exp.nextn_predict_layers", 0)
    return isinstance(blocks, int) and isinstance(mtp, int) and blocks - mtp == QWEN4_TRUNK_BLOCKS


@functools.lru_cache(maxsize=256)
def _custom_choice(path: str, _size: int, _mtime_ns: int) -> StrataCustomModel | None:
    first = Path(path)
    match = _SHARD.match(first.name)
    files = [first]
    if match:
        count = int(match.group("count"))
        if count > 2:  # the trunk view is made from shard 1 alone: its tensors must all be there
            return None
        files = [
            first.with_name(f"{match.group('base')}-{i:05d}-of-{count:05d}.gguf")
            for i in range(1, count + 1)
        ]
    headers = [h for h in (_read_header(str(f)) for f in files) if h is not None]
    if len(headers) != len(files) or not _is_qwen4_35b_a3b(headers[0].kv):
        return None
    at = next((i for i, h in enumerate(headers) if PLE_TENSOR in h.offsets), None)
    if at is None:
        return None
    ple = headers[at]
    if at > 0 and set(ple.offsets) != {PLE_TENSOR}:  # the second file is the table alone
        return None
    holder = files[at]
    weights = sum(h.size for h in headers) - _tensor_bytes(ple, PLE_TENSOR)
    model = min(QWEN4_BUILD_BYTES, key=lambda b: abs(QWEN4_BUILD_BYTES[b] - weights))
    stem = match.group("base") if match else re.sub(r"(?i)\.gguf$", "", first.name)
    return StrataCustomModel(QWEN4_FAMILY, model, stem, str(files[0]), str(holder))


def strata_custom_choice(gguf_path: str) -> StrataCustomModel | None:
    """
    The person's own Qwen4-35B-A3B GGUF Strata can run as a custom build, or None.

    It is found by what its header says (the model's geometry, where the per-layer embedding
    table is), not by its name: a published file under its own name is STRATA_GGUF_MODELS'.
    One file, or two where the second holds the table alone, as llama.cpp's gguf-split leaves
    them; any shard of the set may be named. Only the headers are read, once per file version.
    """
    path = Path(gguf_path).expanduser()
    if path.name.lower() in STRATA_GGUF_MODELS or path.suffix.lower() != ".gguf":
        return None
    match = _SHARD.match(path.name)
    if match and match.group("no") != "00001":
        path = path.with_name(f"{match.group('base')}-00001-of-{match.group('count')}.gguf")
    try:
        stat = path.stat()
    except OSError:
        return None
    return _custom_choice(str(path), stat.st_size, stat.st_mtime_ns)


def strata_model_choice(gguf_path: str) -> tuple[str, str] | None:
    """(--family, --model) Strata's setup takes for this GGUF, or None when it cannot run it."""
    choice = STRATA_GGUF_MODELS.get(Path(gguf_path).name.lower())
    if choice is not None:
        return choice
    custom = strata_custom_choice(gguf_path)
    return (custom.family, custom.model) if custom else None
