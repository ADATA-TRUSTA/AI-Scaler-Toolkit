"""
An engine's refusal of the request on the paths agents use (F-0093).

llama-server refuses a prompt over n_ctx with 400 ``exceed_context_size_error``. The
non-stream request without tools already answers with that 400
(test_openai_endpoint_backend_routing.py); an agent's request carries tools, and often
streams, and both still sent the refusal on as a 500 / a ``server_error`` event.
"""

import asyncio
import json
from types import SimpleNamespace

import httpx2
import pytest
from fastapi.testclient import TestClient
from openai import BadRequestError, InternalServerError

from service.app import app
from service.inference.async_server_client import AsyncServerClient, _as_runtime_error

pytestmark = pytest.mark.inference

# As this machine: see test_remote_access.py.
client = TestClient(app, client=("127.0.0.1", 50000), base_url="http://127.0.0.1")

# What llama-server answered in E-0034 for a prompt over its window.
OVERFLOW = {
    "code": 400,
    "message": "request (70000 tokens) exceeds the available context size (65536 tokens), "
    "try increasing it",
    "type": "exceed_context_size_error",
    "n_prompt_tokens": 70000,
    "n_ctx": 65536,
}
TOOLS = [{"type": "function", "function": {"name": "get_weather"}}]
MESSAGES = [{"role": "user", "content": "hi"}]


def _status_error(cls, status, body):
    """The OpenAI client's own error for ``status`` with ``body``, as it raises it."""
    request = httpx2.Request("POST", "http://127.0.0.1:8080/v1/chat/completions")
    response = httpx2.Response(status, request=request, json={"error": body})
    return cls(f"Error code: {status} - {{'error': {body}}}", response=response, body=body)


def _refused():
    return _as_runtime_error(_status_error(BadRequestError, 400, OVERFLOW))


def _use_server_engine(monkeypatch):
    monkeypatch.setattr("service.app.model_manager.is_loaded", lambda: True)
    monkeypatch.setattr(
        "service.app.model_manager.config",
        SimpleNamespace(engine="llama_server", model_path=None, model_name="Qwen/Qwen3-4B"),
        raising=False,
    )


def _sse_errors(body):
    with client.stream("POST", "/v1/chat/completions", json=body) as resp:
        assert resp.status_code == 200  # the stream had started: the error is an event
        lines = [line for line in resp.iter_lines() if line.startswith("data:")]
    events = [line.split("data:", 1)[1].strip() for line in lines]
    return [json.loads(e)["error"] for e in events if e != "[DONE]" and "error" in e]


def test_the_clients_own_error_keeps_the_status_it_cannot_refit(monkeypatch):
    # the real openai error, through the client: the prompt alone is over the window, so
    # lowering max_tokens cannot help and the refusal is raised with its status
    raised = _status_error(BadRequestError, 400, OVERFLOW)

    async def create(**kwargs):
        raise raised

    server = AsyncServerClient.__new__(AsyncServerClient)
    server.client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )

    async def awake():
        return None

    monkeypatch.setattr(server, "_refuse_if_asleep", awake, raising=False)
    with pytest.raises(RuntimeError) as caught:
        asyncio.run(server._create_completion({"max_tokens": 128}, 5, "generate"))
    assert caught.value.upstream_status == 400  # type: ignore[attr-defined]


def test_a_refused_request_with_tools_gets_the_engines_status(monkeypatch):
    _use_server_engine(monkeypatch)

    async def refuse(**kwargs):
        raise _refused()

    monkeypatch.setattr("service.app.model_manager.agenerate", refuse)
    body = {"model": "m", "stream": False, "messages": MESSAGES, "tools": TOOLS}
    resp = client.post("/v1/chat/completions", json=body)
    assert resp.status_code == 400
    assert "exceeds the available context size" in resp.json()["detail"]


def test_a_failure_with_tools_on_the_servers_side_is_still_a_500(monkeypatch):
    _use_server_engine(monkeypatch)

    async def crash(**kwargs):
        raise _as_runtime_error(
            _status_error(InternalServerError, 500, {"message": "the engine crashed"})
        )

    monkeypatch.setattr("service.app.model_manager.agenerate", crash)
    body = {"model": "m", "stream": False, "messages": MESSAGES, "tools": TOOLS}
    assert client.post("/v1/chat/completions", json=body).status_code == 500


@pytest.mark.parametrize("tools", [None, TOOLS])
def test_a_refused_stream_says_it_was_the_request(monkeypatch, tools):
    _use_server_engine(monkeypatch)

    async def refuse(**kwargs):
        raise _refused()
        yield  # pragma: no cover - makes this an async generator

    monkeypatch.setattr("service.app.model_manager.agenerate_stream", refuse)
    body = {"model": "m", "stream": True, "messages": MESSAGES}
    if tools:
        body["tools"] = tools
    errors = _sse_errors(body)
    assert len(errors) == 1
    assert errors[0]["type"] == "invalid_request_error"
    assert "exceeds the available context size" in errors[0]["message"]


def test_a_stream_failure_on_the_servers_side_stays_a_server_error(monkeypatch):
    _use_server_engine(monkeypatch)

    async def crash(**kwargs):
        raise _as_runtime_error(OSError("Connection reset by peer"))
        yield  # pragma: no cover - makes this an async generator

    monkeypatch.setattr("service.app.model_manager.agenerate_stream", crash)
    errors = _sse_errors({"model": "m", "stream": True, "messages": MESSAGES})
    assert [e["type"] for e in errors] == ["server_error"]
