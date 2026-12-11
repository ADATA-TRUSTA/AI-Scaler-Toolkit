---
title: API overview
summary: The backend's 55 routes by group and purpose; the route list itself is in docs/usage.en.md, and this page adds each group's behaviour and limits.
updatedAt: 2026-12-11
---

# API overview

The full route list with command-line examples is in
[`docs/usage.en.md`](../../../docs/usage.en.md#api-routes); interactive docs are at the service's
`/docs` (reachable from this machine only). This page adds **each group's behaviour and limits**.

## Basics

| Fact | Notes |
|---|---|
| Address | Desktop app: `http://127.0.0.1:8571`; from source: `SERVICE_PORT`, default `8000` |
| Path prefix | **No `/api`**; everything is at the root. A prefix behind a reverse proxy is added by the proxy |
| Who can call | Everything from this machine; other machines need a key and get only `/v1/` by default. See [Remote access](remote-access.md) |
| Error format | See [Error model](errors.md) |

## Groups

| Group | Paths | Notes |
|---|---|---|
| Service | `/health`, `/` | `/health` reports available engines and whether fine-tuning runs; it is **the only path open to the network** (without a key it only says the service is alive) |
| Chat | `/v1/chat/completions`, `/v1/models`, `/v1/models/{model}` | OpenAI-compatible. See [Chat](chat.md) |
| Inference lifecycle | `/inference/load_model`, `unload_model`, `status`, `stop_generation`… | One model at a time |
| Sleep / wake | `/inference/sleep`, `/inference/wake` | Release the GPU without unloading (vLLM, Strata) |
| Disk KV tier | `/inference/kv_cache/disk`, `/cleanup` | vLLM's NVMe KV usage and cleanup |
| Memory estimation | `/inference/estimate_memory`, `/inference/estimate_memory/{model_name}`, `/gguf`, `/gguf/{check,recommend,sweep,plan}` | See [Memory estimation](../memory/estimation.md). `{model_name}` also accepts a registered local GGUF, estimated from its file |
| Models | `/config/models`, `/download`, `/convert`… | Download, delete, convert to GGUF. Each entry of `GET /config/models` names its list in `model_type` |
| Enums and examples | `/config/{quantization,offload}_types`, `/config/training_methods`, `/examples/*` | |
| Training | `/training/*` | Linux. See [Fine-tuning overview](../training/index.md) |
| Documents (RAG) | `/rag/docs`, `/rag/search` | |
| System | `/system/resources`, `/system/llama-devices` | CPU, RAM, GPU, disk; `?mode=spec|usage`. See [System resources](#system-resources) |

`POST /inference/chat` is deprecated and returns `410`; use `/v1/chat/completions`.

## Inference lifecycle

### One model at a time

| Situation | `POST /inference/load_model` returns |
|---|---|
| Same model, same settings | `200 {"status": "already_loaded"}` |
| The same model with any setting different | **`409`**, and the `detail` lists the settings that differ; unload first |
| A different model | **`409`**; unload first |
| Still loading | `409` |
| A model is being unloaded | `409`; wait for the unload to finish |
| This machine cannot run that engine | `501` with the reason |
| `gpu_indexes` the engine cannot honour, or a `llama_server_device` that does not exist | `400` with the reason (`503` if llama-server's device list could not be read) |

> **Every setting is compared**, not a short list, apart from the model's identity, the llama-server
> port (it may be moved off a busy one) and the derived `llama_server_extra_arg_overrides`. A reload
> that changes any other field is refused with `409` rather than answered `already_loaded`; unload,
> then load.

When a load fails, `GET /inference/status` reports `loaded: false` with `loading_error` (plus
`error_type` and `is_oom`), and **recovery is manual**: call `load_model` again, or
`POST /inference/force_cleanup_gpu`. `GET /inference/error_details` returns the error the worker
recorded (with `is_oom` and the traceback).

### Choosing the GPUs

`gpu_indexes` (on `load_model`, and on `POST /training/start`) selects the cards by the `index`
that `GET /system/resources` gives each GPU, for every engine. Omitted, the engine chooses as before;
an empty list is refused (`400`). The service decides at the API entry, so a selection an engine
cannot run is a `400` that says so, not a failure minutes into the load:

| Engine | What `gpu_indexes` can be |
|---|---|
| `transformers`, `vllm` | Cards of one vendor, the one their torch build drives. vLLM sets `--tensor-parallel-size` to the count unless given |
| `llama_server` | Mapped to its `--device` ids. Not together with a `--device` in extra args |
| `strata` | One card |

Every engine takes only the cards of the environment the backend is deployed with (`TRUSTA_ACCEL`:
NVIDIA for `cuda`, Intel for `xpu`); a card of the other vendor waits for that environment. With
`gpu_indexes` set, GPU numbers in `max_memory` and `device_map` are the same `/system/resources`
indexes. `GET /inference/status` reports `gpu_devices`, one entry per GPU the load runs on.

### Sleep / wake

Supported by `vllm` (load with `vllm_enable_sleep_mode`) and `strata` only; other engines, and a
call with no model loaded, return `409`. The difference is the KV: vLLM drops it, Strata keeps the
conversation. **The Intel (SYCL) Strata engine has no deep sleep** (its `BUILD.json` says so), so
sleep on it is also `409`; only the CUDA builds sleep.

| Request | Response |
|---|---|
| `POST /inference/sleep {"mode": "wait"}` | Sleeps after running generations finish |
| `POST /inference/sleep {"mode": "abort"}` | Aborts them, then sleeps |
| The engine fails | `502` |
| A generation request while asleep | Wakes automatically; with `vllm_auto_wake` / `strata_auto_wake` off, `503` and `Retry-After: 1` |

**The backend never decides on its own when to sleep.** The caller coordinates (an agent handing
the GPU to image generation, for example). Wake can fail because another program took the GPU
memory (`502`); re-read `/inference/status`.

An unload ends any generation still running first. For Strata, a sleep saves the conversation
before the GPU is released, so an unload while asleep keeps that save.

## Model downloads

| Behaviour | Notes |
|---|---|
| `POST /config/models/download` | Checks the id on the Hub first: a malformed id, or one the Hub definitely reports as missing (a private repo without a token looks the same), is **`400` at once**. Otherwise it returns a `task_id` and downloads in the background. If the Hub cannot be reached for the check, the task is queued anyway and the failure shows in the task |
| A label that already exists | `409`, unless `force_download` is set (not checked for a GGUF download with `filename`) |
| A GGUF repo without `filename` | **Downloads every quantization** (can be many GB) |
| `POST /config/models/download/{task_id}/cancel` | The task goes to `cancelling`, then `cancelled` once it stops; a task that is not running answers `409` |
| Download tasks | Kept in memory only (finished ones are pruned to the newest 50); **gone after a restart** |
| `DELETE /config/models/{label}` | With `?delete_files=true`: returns `202` and deletes in the background; the model is `deleting`, or `delete_failed` on failure; deleting the same one again is `409`. Without it, only the registry entry is removed and the files stay |

> With `HF_XET_ENABLED`, a Xet transfer cannot be interrupted midway, so a cancel may wait for the current file to finish.

## RAG

`/rag/*` manages documents and search; `/v1/chat/completions` also accepts `use_rag`,
`rag_top_k`, `rag_query` and `rag_include_sources`. The web interface has no RAG screen at present.
The `/rag/*` routes are closed to other machines unless `SERVICE_REMOTE_ACCESS=all`, but `use_rag` would be a way round that,
so a request from another machine has `use_rag` switched off (the request still runs, as plain inference) rather than refused.

## System resources

`GET /system/resources` takes `mode` (`spec` or `usage`; anything else is `400`), `disk_path`,
`calc_size` and `scope`.

| Parameter | Behaviour |
|---|---|
| `mode=spec` | Hardware specs. **Every GPU the OS reports is listed**, and each says which engines of the running environment can load on it (`engines`), why the others cannot (`engine_issues`), which environment its vendor needs (`native_accel`), the matching llama-server device (`llama_device`, `llama_backend`) and whether fine-tuning can use it (`fine_tuning`, `fine_tuning_issue`). `gpu.environment`, `gpu.default_gpu_indexes` and `gpu.selection_rules` give the rest a GPU picker needs. The environment is read-only here: it is set where the backend is deployed |
| `mode=usage` | Current load and used memory |
| `scope=system` (default) | The whole machine |
| `scope=process` | With `mode=usage`: DRAM and GPU memory held by **this service and its child processes only** (engine servers, inference workers, training launchers). The keys are the same; `process_source` says whether it was counted by `cgroup` or by `process_tree`, and `disk.app` is added: the space the service's own data takes (registered models, offload tiers, runtime files, files its process tree has open). `scope` is not `system` or `process`: `400` |
| `calc_size=true` | Walks `disk_path`; refused (`400`) for OS system directories |

`GET /system/llama-devices` lists the devices llama-server offers to `--device` (`CUDA0`,
`Vulkan1`), the values `llama_server_device` takes. They are **not** the indexes of
`/system/resources`: a Vulkan build numbers every adapter it can see, NVIDIA's included. It starts
the binary to ask, so an unreachable or missing binary is reported in the body (`available: false`),
not as an HTTP error; `?binary=` asks about another build.

## Related

- [Chat](chat.md)
- [Error model](errors.md)
- [Remote access and the trust boundary](remote-access.md)
- [Service architecture](../architecture.md)
