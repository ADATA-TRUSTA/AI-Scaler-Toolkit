"""The test suite must not write into the developer's real service/configs (F-0059),
and must not pick a draft model for a GGUF repo (F-0062)."""

import json
import os
from pathlib import Path

import pytest
from model_fixtures import model_ggufs

from service import model_registry


def test_suite_runs_against_a_private_config_dir():
    override = os.environ.get("TRUSTA_CONFIG_DIR")
    assert override, "tests/conftest.py should have set TRUSTA_CONFIG_DIR"
    real = Path(model_registry.__file__).resolve().parent / "configs"
    assert Path(override).resolve() != real.resolve()
    assert model_registry.REGISTRY_PATH.parent.resolve() == Path(override).resolve()


def test_config_dir_follows_the_override(monkeypatch, tmp_path):
    monkeypatch.setenv("TRUSTA_CONFIG_DIR", str(tmp_path))
    assert model_registry.config_dir() == tmp_path
    monkeypatch.delenv("TRUSTA_CONFIG_DIR")
    assert model_registry.config_dir().name == "configs"


def test_last_finetuned_marker_is_written_beside_the_registry(monkeypatch, tmp_path):
    """model_saver and ModelRegistry.list_models must agree on where the marker is."""
    monkeypatch.setenv("TRUSTA_CONFIG_DIR", str(tmp_path))
    (tmp_path / "last_finetuned_model.json").write_text(
        json.dumps({"base_model_name": "x"}), encoding="utf-8"
    )
    registry = model_registry.ModelRegistry.__new__(model_registry.ModelRegistry)
    registry.path = model_registry.config_dir() / "models_registry.json"
    registry.mutex = __import__("threading").Lock()
    registry.path.write_text(
        json.dumps({"base_models": [], "finetuned_models": [], "llama_gguf_models": []}),
        encoding="utf-8",
    )
    assert registry.list_models()["last_finetuned"] == {"base_model_name": "x"}


@pytest.mark.parametrize(
    ("names", "expected"),
    [
        (["eagle3-gpt-oss-20b.gguf", "gpt-oss-20b-mxfp4.gguf"], ["gpt-oss-20b-mxfp4.gguf"]),
        (["a-draft.gguf", "mmproj-x.gguf"], []),
        (["z-model.gguf", "gpt-oss.gguf"], ["gpt-oss.gguf", "z-model.gguf"]),
    ],
)
def test_model_ggufs_skips_drafts(tmp_path, names, expected):
    for name in names:
        (tmp_path / name).write_bytes(b"x")
    assert [f.name for f in model_ggufs(str(tmp_path), prefer="gpt-oss")] == expected


# --- F-0057: a GGUF repo cached with one quantisation must not read as "missing" ------


def _fake_hub_cache(root: Path, repo_id: str, files: dict[str, bytes], rev: str = "abc123") -> None:
    model_dir = root / ("models--" + repo_id.replace("/", "--"))
    snap = model_dir / "snapshots" / rev
    snap.mkdir(parents=True)
    for name, data in files.items():
        (snap / name).write_bytes(data)
    (model_dir / "refs").mkdir()
    (model_dir / "refs" / "main").write_text(rev)


def _only_cache(monkeypatch, root: Path) -> None:
    import model_fixtures

    monkeypatch.setattr(model_fixtures, "_readable_hub_caches", lambda: [str(root)])


def test_partial_gguf_snapshot_is_found_with_allow_partial(monkeypatch, tmp_path):
    from model_fixtures import local_snapshot

    _fake_hub_cache(tmp_path, "org/some-GGUF", {"model-Q4_K_M.gguf": b"x", "README.md": b"r"})
    _only_cache(monkeypatch, tmp_path)

    path = local_snapshot("org/some-GGUF", allow_partial=True)

    assert path is not None
    assert [f.name for f in model_ggufs(path)] == ["model-Q4_K_M.gguf"]


def test_allow_partial_still_needs_weights(monkeypatch, tmp_path):
    from model_fixtures import local_snapshot

    _fake_hub_cache(tmp_path, "org/meta-only", {"README.md": b"r", "config.json": b"{}"})
    _only_cache(monkeypatch, tmp_path)

    assert local_snapshot("org/meta-only", allow_partial=True) is None
    assert local_snapshot("org/not-cached-at-all", allow_partial=True) is None


def test_allow_partial_follows_a_dangling_ref_to_the_snapshot_that_exists(monkeypatch, tmp_path):
    from model_fixtures import local_snapshot

    _fake_hub_cache(tmp_path, "org/dangling", {"m.gguf": b"x"}, rev="realrev")
    (tmp_path / "models--org--dangling" / "refs" / "main").write_text("neverdownloaded")
    _only_cache(monkeypatch, tmp_path)

    path = local_snapshot("org/dangling", allow_partial=True)

    assert path is not None and path.endswith("realrev")
