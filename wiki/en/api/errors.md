---
title: Error model
summary: What status codes mean in this service, the three shapes of detail, how errors are sent once a stream has started, how an engine's own refusal is passed on, and how OOM and vLLM startup failures are classified.
updatedAt: 2026-12-11
---

# Error model

## `detail` comes in three shapes

**Callers must handle all three**, or error messages get lost.

```jsonc
// string (most common)
{"detail": "Model with label 'foo' not found"}

// list[dict]: 422 validation errors; the sentence is in msg, the field in loc
{"detail": [{"loc": ["body", "vllm_max_model_len"],
             "msg": "Input should be a valid integer, got a number with a fractional part",
             "type": "int_parsing"}]}

// dict: 507 OOM, 410 deprecated, 400 GGUF check
{"detail": {"error": "Out of Memory (OOM)", "message": "...", "is_oom": true,
            "suggestions": ["Use POST /inference/force_cleanup_gpu ...", "..."]}}
```

> A `422` `msg` often starts with pydantic's `"Value error, "`; cross-field rules (for example
> "this offload setting would do nothing") have a `loc` that points at no field.

> One exception to `detail`: `GET /v1/models/{model}` for a model that is not loaded (or not served under that name) answers `404`
> with an OpenAI-style body, `{"error": {"message": ..., "type": "invalid_request_error", "code": "model_not_found"}}`.

## What status codes mean

| Code | Meaning |
|---|---|
| `400` | Invalid parameters, or a domain rule fails (GGUF estimation on a non-GGUF; a `gpu_indexes` or `llama_server_device` the load cannot honour; a model id the Hub reports as missing; a local file as an image input; chat with no model loaded). Also **the engine server's own `400`, `413` or `422` for a request it refused**, passed on as is |
| `404` | The named resource does not exist (task, job, model, file) |
| **`409`** | **The current state does not allow it**: a model is loaded, loading or being unloaded (a load of the same model with different settings included), a repeated delete, a label that already exists, a cancel of a task that is not running, sleep/wake in the wrong state, an engine without sleep (the Intel Strata build, for one) |
| `410` | `POST /inference/chat` is deprecated |
| `422` | Request validation failed |
| `500` | Unexpected exception. This includes starting a training run while one is already going (`detail`: *Training is already in progress*), which is not a `409` |
| **`501`** | **This machine cannot do it**: fine-tuning off Linux, vLLM not installed |
| `502` | The engine failed during sleep/wake |
| `503` | The model is asleep and auto-wake is off, with `Retry-After: 1`; or a chat request with `tools` arrives while no model is loaded (*Model not loaded*; try again later); or `gpu_indexes` was refused because llama-server's device list could not be read |
| **`507`** | **Out of memory**; `detail` carries `is_oom` and `suggestions` |

Three deliberate choices:

- **`409`, not `400`**: the request is fine; sent again later, it succeeds.
- **`501`, not `403`**: an unsupported platform is not a permission problem. `detail` is a sentence
  you can show users as is.
- **`507`, not `500`**: OOM is a lack of resources, and there is advice to give.

> Most `500` `detail`s are the text of an underlying exception and **are not necessarily fit to show users**.

### Codes from the access layer

Remote-access checks run before any route, and their `detail` is always a string:

| Code | When |
|---|---|
| `401` | Another machine sent no key or a wrong key (with `WWW-Authenticate: Bearer`) |
| `403` | A page from another site, a `Host` that is neither localhost nor an IP, a path outside the allow-list, or remote access not enabled |
| `429` | Too many wrong keys from one address; locked out (with `Retry-After`) |

Each message is explained in [Troubleshooting by symptom](../operations/troubleshooting.md#another-machine-cannot-connect).

## Errors after a stream has started

Once a stream starts, the HTTP status is already 200. Later errors are sent as an OpenAI-style error
object in the event stream, and the stream ends:

```
data: {"error": {"message": "CUDA out of memory...", "type": "server_error"}}
```

When the engine server had refused the request itself (`400`, `413`, `422`), `type` is
`invalid_request_error` instead, so a client can tell a bad request from a service failure.

| Path | Where the error is |
|---|---|
| Ordinary requests (including non-streaming chat) | HTTP status + `detail` |
| Mid-stream chat | The SSE event's `error.message` |

A client disconnect and a generation failure are kept apart on purpose: only connection-type
exceptions count as "the client went away"; everything else becomes a structured SSE error —
otherwise a failed generation would look like a connection dropping for no reason.

## Where OOM shows up

| Source | Shape |
|---|---|
| Non-streaming chat | `507` + `detail.is_oom: true` + `suggestions` |
| `GET /inference/error_details` | `{"has_error", "is_oom", "error_traceback", "process_alive"}` |
| vLLM startup failure | Classified as `oom` |

## vLLM startup failures in thirteen classes

```
oom · config · port_busy · model_not_found · cuda_mismatch · gpu_fault · driver_too_old
shared_library_missing · toolchain_missing · jit_build · chat_template · quantization · unknown
```

`driver_too_old` means the NVIDIA driver is older than the CUDA version vLLM's kernels were built
with; `jit_build` means a kernel vLLM builds on first use (FlashInfer's JIT) failed while compiling.

**Look at the class first; do not assume OOM.** See [vLLM](../engines/vllm.md).

## Related

- [Chat](chat.md)
- [Remote access and the trust boundary](remote-access.md)
- [Troubleshooting by symptom](../operations/troubleshooting.md)
