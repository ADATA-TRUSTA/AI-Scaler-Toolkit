"""A person's own Qwen4-35B-A3B GGUF (a fine-tune) set up as a Strata custom build."""

import json
import os
import struct
from pathlib import Path

import pytest

from service.inference import strata_models
from service.inference.engines import strata_engine
from service.inference.strata_models import (
    PLE_TENSOR,
    StrataCustomModel,
    strata_custom_choice,
    strata_model_choice,
)

QWEN4 = {
    "general.architecture": "qwen4exp",
    "general.name": "My Qwen4 tune",
    "qwen4exp.block_count": 41,
    "qwen4exp.nextn_predict_layers": 1,
    "qwen4exp.embedding_length": 2048,
    "qwen4exp.expert_count": 256,
    "qwen4exp.expert_used_count": 8,
    "qwen4exp.expert_feed_forward_length": 512,
}
FLASH_NEXT = {
    **QWEN4,
    "qwen4exp.block_count": 48,
    "qwen4exp.embedding_length": 2560,
    "qwen4exp.expert_used_count": 10,
    "qwen4exp.expert_feed_forward_length": 640,
}
del FLASH_NEXT["qwen4exp.nextn_predict_layers"]


def _string(text: str) -> bytes:
    data = text.encode()
    return struct.pack("<Q", len(data)) + data


def _write_gguf(path: Path, kv: dict, tensors: list[tuple[str, int]]) -> Path:
    """A GGUF file with this metadata and these tensors (name, data bytes): a real header, filler data."""
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv) + 1)
    for key, value in kv.items():
        if isinstance(value, str):
            out += _string(key) + struct.pack("<I", 8) + _string(value)
        else:
            out += _string(key) + struct.pack("<I", 4) + struct.pack("<I", value)
    # an array value the reader has to step over
    out += (
        _string("tokenizer.ggml.tokens")
        + struct.pack("<IIQ", 9, 8, 2)
        + _string("a")
        + _string("b")
    )
    offset = 0
    for name, size in tensors:
        out += _string(name) + struct.pack("<I", 1) + struct.pack("<Q", size) + struct.pack("<I", 0)
        out += struct.pack("<Q", offset)
        offset += size
    out += b"\0" * (-len(out) % 32) + b"\1" * offset
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(out)
    return path


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    """An installed Strata (serve/server.py, its venv's interpreter, a deep-sleep engine)."""
    home = tmp_path / "Strata"
    (home / "serve").mkdir(parents=True)
    (home / "serve" / "server.py").write_text("")
    python = home / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python.parent.mkdir(parents=True)
    python.write_text("")
    engine = home / "build-sleep" / "strata"
    engine.parent.mkdir()
    engine.write_text("")
    (engine.parent / "BUILD.json").write_text(
        json.dumps({"version": "0.1.75", "backend": "cuda", "sleep_mode": True})
    )
    monkeypatch.setattr(strata_engine, "STRATA_HOME", str(home))
    monkeypatch.setattr(strata_engine, "STRATA_PYTHON", "")
    monkeypatch.setattr(strata_engine, "STRATA_ENGINE_BINARY", str(engine))
    monkeypatch.setattr(strata_engine, "STRATA_DATA_DIR", "")
    monkeypatch.setattr(strata_engine, "strata_update_needed", lambda: None)
    return home


@pytest.fixture(autouse=True)
def _fresh_cache():
    strata_models._custom_choice.cache_clear()
    yield
    strata_models._custom_choice.cache_clear()


@pytest.fixture
def small_builds(monkeypatch):
    """Build sizes on the scale of the test files: the closest one is the build a file runs as."""
    monkeypatch.setattr(
        strata_models,
        "QWEN4_BUILD_BYTES",
        {"UD-IQ4_XS": 1000, "UD-Q4_K_XL": 2000, "UD-Q8_K_XL": 4000},
    )


def test_a_renamed_split_set_is_found_by_its_header(tmp_path, small_builds):
    folder = tmp_path / "my tune"
    first = _write_gguf(
        folder / "tune-00001-of-00002.gguf", QWEN4, [("token_embd.weight", 100), ("blk.0.x", 1800)]
    )
    second = _write_gguf(folder / "tune-00002-of-00002.gguf", {}, [(PLE_TENSOR, 5000)])
    want = StrataCustomModel("qwen4-35b-a3b", "UD-Q4_K_XL", "tune", str(first), str(second))
    assert strata_custom_choice(str(first)) == want
    assert strata_custom_choice(str(second)) == want  # any shard of the set names it
    # the model list and setup see it as the build it runs as
    assert strata_model_choice(str(first)) == ("qwen4-35b-a3b", "UD-Q4_K_XL")


def test_one_file_holds_the_table_too(tmp_path, small_builds):
    one = _write_gguf(
        tmp_path / "merged-tune.gguf",
        QWEN4,
        [("blk.0.x", 300), (PLE_TENSOR, 7000), ("output.weight", 100)],
    )
    # the table's bytes are not the model's: 400 + the header is closest to UD-IQ4_XS
    assert strata_custom_choice(str(one)) == StrataCustomModel(
        "qwen4-35b-a3b", "UD-IQ4_XS", "merged-tune", str(one), str(one)
    )


def test_a_published_file_is_the_name_table_s_and_other_models_are_not_taken(tmp_path):
    official = _write_gguf(
        tmp_path / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", QWEN4, [(PLE_TENSOR, 10)]
    )
    assert strata_custom_choice(str(official)) is None
    assert strata_model_choice(str(official)) == ("qwen4-35b-a3b", "UD-Q4_K_XL")

    flash = _write_gguf(tmp_path / "flash-tune.gguf", FLASH_NEXT, [(PLE_TENSOR, 10)])
    other = _write_gguf(tmp_path / "llama.gguf", {"general.architecture": "llama"}, [("a", 10)])
    not_gguf = tmp_path / "notes.gguf"
    not_gguf.write_text("not a gguf")
    for path in (flash, other, not_gguf, tmp_path / "gone.gguf"):
        assert strata_custom_choice(str(path)) is None
        assert strata_model_choice(str(path)) is None


def test_layouts_the_trunk_view_cannot_be_made_from_are_not_offered(tmp_path):
    # no per-layer embedding table at all
    bare = _write_gguf(tmp_path / "bare.gguf", QWEN4, [("blk.0.x", 10)])
    assert strata_custom_choice(str(bare)) is None
    # a second shard with model tensors in it: the trunk view reads shard 1 alone
    folder = tmp_path / "split"
    first = _write_gguf(folder / "t-00001-of-00002.gguf", QWEN4, [("blk.0.x", 10)])
    _write_gguf(folder / "t-00002-of-00002.gguf", {}, [("blk.1.x", 10), (PLE_TENSOR, 10)])
    assert strata_custom_choice(str(first)) is None
    # three shards, or one missing
    three = _write_gguf(tmp_path / "3" / "t-00001-of-00003.gguf", QWEN4, [(PLE_TENSOR, 10)])
    assert strata_custom_choice(str(three)) is None
    lone = _write_gguf(tmp_path / "lone" / "t-00001-of-00002.gguf", QWEN4, [("blk.0.x", 10)])
    assert strata_custom_choice(str(lone)) is None


def _custom_set(tmp_path: Path) -> tuple[Path, Path]:
    folder = tmp_path / "hub" / "my tune"
    first = _write_gguf(folder / "tune-00001-of-00002.gguf", QWEN4, [("blk.0.x", 100)])
    second = _write_gguf(folder / "tune-00002-of-00002.gguf", {}, [(PLE_TENSOR, 100)])
    return first, second


def test_setup_is_given_the_files_by_role_under_a_label_of_their_own(
    checkout, tmp_path, monkeypatch
):
    first, second = _custom_set(tmp_path)
    calls = []
    monkeypatch.setattr(strata_engine, "_run_setup_step", lambda cmd, cwd, env: calls.append(cmd))
    monkeypatch.setattr(strata_engine, "find_run_config", lambda gguf: tmp_path / "run.json")
    monkeypatch.setattr(strata_engine, "STRATA_DATA_DIR", "")
    strata_engine.prepare_model(str(first))
    cmd = calls[0]
    assert cmd[cmd.index("--family") + 1] == "qwen4-35b-a3b"
    assert cmd[cmd.index("--model") + 1] in strata_models.QWEN4_BUILD_BYTES
    assert cmd[cmd.index("--gguf-dir") + 1] == str(first)  # the file: setup takes exactly this set
    assert cmd[cmd.index("--custom-label") + 1] == "tune"
    files = [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--gguf-file"]
    assert files == [f"shard1={first}", f"shard2={second}"]


def test_a_first_load_hands_the_install_script_the_label_and_files(tmp_path, monkeypatch):
    first, second = _custom_set(tmp_path)
    monkeypatch.setattr(strata_engine, "STRATA_INSTALL_DIR", str(tmp_path / "strata"))
    for key in ("STRATA_HOME", "STRATA_PYTHON", "STRATA_ENGINE_BINARY"):
        monkeypatch.setattr(strata_engine, key, "")
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(strata_engine, "strata_installable", lambda: True)
    monkeypatch.setattr(strata_engine, "strata_package", lambda: None)
    seen: dict = {}

    def capture(cmd, cwd, env):
        seen.update(env)
        raise RuntimeError("stopped before the install ran")

    monkeypatch.setattr(strata_engine, "_run_setup_step", capture)
    with pytest.raises(RuntimeError, match="stopped before the install ran"):
        strata_engine.prepare_model(str(first))
    assert seen["TRUSTA_STRATA_SETUP_ARGS"].startswith("--family qwen4-35b-a3b --model ")
    assert seen["TRUSTA_STRATA_GGUF_DIR"] == str(first)
    assert seen["TRUSTA_STRATA_CUSTOM_LABEL"] == "tune"
    assert seen["TRUSTA_STRATA_GGUF_FILES"].splitlines() == [f"shard1={first}", f"shard2={second}"]


def test_an_official_load_sets_no_custom_build(checkout, tmp_path, monkeypatch):
    gguf = tmp_path / "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
    calls = []
    monkeypatch.setattr(strata_engine, "_run_setup_step", lambda cmd, cwd, env: calls.append(cmd))
    monkeypatch.setattr(strata_engine, "find_run_config", lambda gguf: tmp_path / "run.json")
    strata_engine.prepare_model(str(gguf))
    assert "--custom-label" not in calls[0] and "--gguf-file" not in calls[0]


def test_the_custom_build_s_own_config_is_found_and_no_official_one(checkout, tmp_path):
    first, _second = _custom_set(tmp_path)
    source = {"exe": "x", "port": 1, "args": []}
    # an official install from the same folder and of the build the files run as
    official = {
        **source,
        "args": ["--native", "/prepared/trunk40.gguf"],
        "model_name": "qwen4-35b-a3b-ud-q4_k_xl",
        "own_gguf_dir": str(first.parent),
    }
    (checkout / "strata-qwen4-35b-a3b-ud-q4_k_xl.json").write_text(json.dumps(official))
    assert strata_engine.find_run_config(str(first)) is None

    custom = {
        **official,
        "custom": True,
        "custom_source": str(first),
        "model_name": "qwen4-35b-a3b-custom-tune",
    }
    (checkout / "strata-qwen4-35b-a3b-custom-tune.json").write_text(json.dumps(custom))
    assert (
        strata_engine.find_run_config(str(first))
        == checkout / "strata-qwen4-35b-a3b-custom-tune.json"
    )
