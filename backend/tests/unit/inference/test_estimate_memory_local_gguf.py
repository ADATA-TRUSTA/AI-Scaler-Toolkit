"""GET /inference/estimate_memory/{name} for a GGUF model registered on this machine (F-0094).

It used to answer "Cannot determine the model size": there is no HF config for a local file,
and the name carries no size. The file's own tensor table is the estimate to use.
"""

import pytest
from fastapi.testclient import TestClient

from service.app import app

pytestmark = pytest.mark.models

# As this machine: see test_remote_access.py.
client = TestClient(app, client=("127.0.0.1", 50000), base_url="http://127.0.0.1")


def _register(monkeypatch, tmp_path, *, exists=True):
    path = tmp_path / "Qwen3-8B-Q4_K_M.gguf"
    if exists:
        path.write_bytes(b"GGUF")
    monkeypatch.setattr(
        "service.app.model_registry.list_models",
        lambda: {
            "llama_gguf_models": [
                {"model_name": "Qwen3-8B-GGUF", "label": "Qwen3-8B-Q4_K_M", "model_path": str(path)}
            ]
        },
    )
    return path


def test_a_registered_local_gguf_is_estimated_from_its_file(monkeypatch, tmp_path):
    path = _register(monkeypatch, tmp_path)
    seen = {}

    def _estimate(model_path, **kwargs):
        seen.update(model_path=model_path, **kwargs)
        return {"notes": [], "total_gpu_mib": 123}

    monkeypatch.setattr("service.app.gguf_memory_estimator.estimate", _estimate)
    monkeypatch.setattr(
        "service.app.memory_estimator.estimate_memory_requirements",
        lambda **kw: pytest.fail("the HF estimator must not be used for a local GGUF"),
    )

    resp = client.get(
        "/inference/estimate_memory/Qwen3-8B-Q4_K_M", params={"sequence_length": 4096}
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["estimator"] == "gguf"
    assert body["model_path"] == str(path)
    assert body["total_gpu_mib"] == 123
    assert seen["n_ctx"] == 4096
    assert seen["model_path"] == str(path)


def test_the_model_name_works_as_well_as_the_label(monkeypatch, tmp_path):
    _register(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "service.app.gguf_memory_estimator.estimate", lambda p, **kw: {"notes": []}
    )

    assert client.get("/inference/estimate_memory/Qwen3-8B-GGUF").status_code == 200


def test_a_registered_gguf_whose_file_is_gone_is_not_used(monkeypatch, tmp_path):
    _register(monkeypatch, tmp_path, exists=False)
    monkeypatch.setattr(
        "service.app.gguf_memory_estimator.estimate",
        lambda p, **kw: pytest.fail("there is no file to read"),
    )
    monkeypatch.setattr(
        "service.app.memory_estimator.estimate_memory_requirements",
        lambda **kw: {"error": "Cannot determine the model size"},
    )

    resp = client.get("/inference/estimate_memory/Qwen3-8B-Q4_K_M")

    assert resp.status_code == 400


def test_a_name_that_is_not_a_registered_gguf_still_goes_to_the_hf_estimator(
    monkeypatch, tmp_path
):
    _register(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "service.app.memory_estimator.estimate_memory_requirements",
        lambda **kw: {"model_name": kw["model_name"], "from": "hf"},
    )

    resp = client.get("/inference/estimate_memory/llama-2-7b")

    assert resp.status_code == 200
    assert resp.json()["from"] == "hf"
