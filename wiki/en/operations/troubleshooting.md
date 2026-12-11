---
title: Troubleshooting by symptom
summary: What to check first for a given symptom; the cases where the symptom points the wrong way come first.
updatedAt: 2026-12-11
---

# Troubleshooting by symptom

**The entry point is the symptom, not the component.** Causes are explained on their own pages;
this one only says "see X, check Y". For install and everyday problems see
[`docs/faq.en.md`](../../../docs/faq.en.md).

## Symptoms that point the wrong way

| Symptom | Looks like | Actually |
|---|---|---|
| "Training failed", but `output_dir` has weights | Training broke | **The final GGUF conversion failed.** The weights are saved; do not retrain — convert with `POST /config/models/convert`. See [GGUF conversion](../models/gguf-conversion.md) |
| vLLM says the model is not found, but the path is right | Wrong model path | **A GPU compiler is missing**: `intel-ocloc` on Intel (`No such file or directory: 'ocloc'`), `nvcc` on NVIDIA |
| Changed a setting and reloaded; it was refused | The setting was not accepted | **A loaded model is not reloaded in place.** The `409` lists the settings that differ; unload, then load. Only an identical request answers `already_loaded` |
| The fine-tuned model answers worse than before | Fine-tuning failed | **Thinking is on**, and the training data had no think block. Retry with `enable_thinking: false` |
| The agent returns an empty string, like a failed merge | The merge broke | **LoRA scaling became 1.0**, so the adapter barely acts |

## Another machine cannot connect

**Read the status code and message first:**

| Response | Meaning | What to do |
|---|---|---|
| `403` …*available on the computer running AI Scaler Toolkit only* | This path is local only; the web interface and `/docs` always are | Open it locally, or check you are calling `/v1/` |
| `403` …*the inference API (/v1/) only* | The path is in the management API and `SERVICE_REMOTE_ACCESS` is the default `inference` | Set `all` to open it, **after reading the risk note** |
| `403` …*not enabled on this service* | `SERVICE_API_KEY` is empty | Enable remote access in Settings and set a key |
| `401` …*A valid API key is required* | Wrong key or wrong format | `Authorization: Bearer <key>`; bearer only |
| `403` …*Web pages from other sites cannot use this service* | A cross-site page, or `Origin` is `null` | Open it from a page this machine serves |
| `403` …*must be addressed to localhost or an IP address* | `Host` is neither localhost nor an IP | Connect by `localhost` or IP |
| `429`, everything refused after a few tries | 10 wrong keys in a minute → 5-minute lockout (a wrong key sent to `/health` counts too); `Retry-After` says how long | Wait it out, or restart the service |
| Through a reverse proxy on another machine, the web interface is `403` | The backend sees the proxy's address, which is not this machine; `X-Forwarded-For` is never read | Open the web interface locally. See [Behind a reverse proxy](reverse-proxy.md) |
| Through a reverse proxy on the same machine, everything is open without a key | The backend sees 127.0.0.1 | Authenticate at the proxy. See [Behind a reverse proxy](reverse-proxy.md) |

Without a key `/health` only says the service is alive, so another machine cannot see the engine list.

## Loading a model

| Symptom | Cause |
|---|---|
| `409 A model is already loaded` | One at a time; unload first |
| `409 A model is already being loaded` | The previous load is still running |
| `409 A model is being unloaded` | Wait for the unload to finish, then load again |
| `409` listing *Settings that differ from the loaded model* | The same model, loaded with other settings; unload first |
| `501` with a sentence | Unsupported here (vLLM off Linux, vLLM not installed, Strata not set up); the sentence is the reason |
| `400` about `gpu_indexes` or `llama_server_device` | The selection cannot be honoured. See [GPU selection](#gpu-selection) |
| `ValueError: When passing device_map as a string...` | `device_map` was `none`; use `cuda:0` or `auto` |
| Loads, but runs on the CPU | `device_map` omitted lands on the CPU |
| A multimodal GGUF has no vision | mmproj is missing, **and nothing says so** |
| On Windows, a transformers load fails with `No module named 'triton'` | transformers 5.25 loads models with Hub kernels that import Triton, which Windows lacks. Since v0.8.1 the backend sets `USE_HUB_KERNELS=NO` on Windows, unless the variable is already set |
| A MoE larger than the GPU will not load | vLLM: `vllm_cpu_offload_params=["experts"]`; llama.cpp: `n_cpu_moe`; or `recommend` from [Memory estimation](../memory/estimation.md) |
| Loads fine, but every generation fails to connect | A llama-server port problem; check `llama_server_url` is not set to point elsewhere |

## vLLM

| Symptom | Check |
|---|---|
| No vLLM in the menu | Not Linux, or not installed; see `GET /health`'s `supported_engines`. Setup installs vLLM by default on CUDA and Intel GPU hosts; it is missing if setup ran with `TRUSTA_SETUP_VLLM=0`, so run it again with `TRUSTA_SETUP_VLLM=1` |
| On an Intel iGPU, each load after the first gets a smaller KV cache, or is refused with *Not enough memory ... on this Intel iGPU* | The iGPU shares system memory, and the driver keeps pages pooled after an exit that vLLM's own free-memory figure leaves out. The backend sizes the KV cache from what is really free (MemAvailable plus the pooled pages) and refuses when the weights alone do not fit; a reboot returns the leaked memory |
| The load times out while a first-use kernel compiles (`jit_build=started ...` in the error) | FlashInfer's first-use kernel build is slow; raise `VLLM_HEALTH_TIMEOUT`, or lower `MAX_JOBS` if the machine ran out of RAM. The backend sizes that build against a systemd memory limit too |
| `is less than desired gpu memory utilization` | Lower `vllm_gpu_memory_utilization`; a bigger card is not the fix |
| Empty replies after a tool result | The reasoning parser took the whole reply as thinking; with a parser thinking defaults to off, so check the request does not force it on |
| Port in use after a restart | A leftover `vllm serve`. The service sweeps them at startup; ones you started by hand are not |
| `/dev/shm` keeps filling | Offload regions left by a killed server |
| The KV offload directory keeps growing | vLLM never deletes from the disk tier; set `vllm_kv_offloading_disk_max_gb` or call cleanup |
| An NVMe tier but no hits | The DRAM tier cannot hold the prefix to reuse (DRAM is the gate) |

## Sleep / wake

| Symptom | Cause |
|---|---|
| Sleep returns `409` | No model is loaded, or the engine does not support it: only vLLM (load with `vllm_enable_sleep_mode`) and Strata. **The Intel (SYCL) Strata engine has no deep sleep** |
| vLLM sleep mode refused before loading | Not allowed when `VLLM_SERVER_HOST` is not loopback |
| **Wake returns `502`** | Another program took the GPU memory while it slept. The most common wake failure |
| The conversation is gone after sleep (vLLM) | Expected: vLLM's sleep drops the KV. Use Strata to keep it |
| Sleep takes a long time to return | The default `mode: "wait"` waits for running generations; use `abort` to stop at once |

## Strata

| Symptom | Cause |
|---|---|
| No `strata` in the menu | Neither `STRATA_HOME` (a Strata install with `serve/server.py`) nor an installable package is there: the first load installs Strata from the package in `vendor/` for this host's GPU (NVIDIA, or Intel on Linux and Windows), and `GET /health`'s `supported_engines` lists `strata` once either is true. For another GPU there is no Strata |
| `STRATA_ENGINE_BINARY is empty` | Required: point it at the engine of the installed package (`engine/strata`). Whether the build has deep sleep is read from the `BUILD.json` beside it |
| A Strata load that follows an upgrade runs the old engine | A later load updates a Strata that this backend installed when the build ships a newer package; one installed by hand, or with the engine pinned elsewhere, is left alone |
| Every new agent session on an Intel Strata re-reads a long system prompt | The SYCL engine keeps no conversation cache by itself; the backend adds `STRATA_SYCL_CONVERSATION_CACHE_MIB` (default 2048) when neither the run config nor `strata_extra_args` set one. `0` adds nothing |
| The desktop session logs out while loading a 50 GB model | systemd-oomd. Make sure `STRATA_UNBUFFERED_LOAD` and `STRATA_NO_ARENA_THP` are not set to 0 |
| Decode much slower than expected | `strata_vram_limit_gb` is too low; leave it unset |
| Load times out | `STRATA_HEALTH_TIMEOUT` defaults to 900 s |

## GPU selection

| Symptom | Cause |
|---|---|
| `400` *gpu_indexes is empty* | Give at least one card, or omit it; for CPU only use `device_map: "cpu"` (transformers) or `n_gpu_layers: 0` (llama_server) |
| `400` *gpu_indexes ... not found* | The indexes are those of `GET /system/resources` (`gpus[].index`), not an engine's own numbering; the message lists the GPUs this machine has |
| `400` that a card is not of this backend's environment | Every engine takes only the cards of the environment the backend was deployed with (`TRUSTA_ACCEL`: NVIDIA for `cuda`, Intel for `xpu`). Read `gpus[].engines`, `engine_issues` and `native_accel` in `GET /system/resources?mode=spec` |
| `400` that engine X runs on one vendor | transformers and vLLM use one torch build, so one vendor |
| `400` that Strata takes one GPU | `strata` accepts one card in `gpu_indexes` |
| `400` that a card is hidden by `CUDA_VISIBLE_DEVICES`, or that `ONEAPI_DEVICE_SELECTOR` already picks the devices | The service itself runs with that variable; leave `gpu_indexes` out or start the service without it |
| `400` that a card cannot be matched to llama-server's devices | Pin `llama_server_device` instead; `GET /system/llama-devices` lists the values (they are not `/system/resources` indexes) |
| `503` that llama-server's device list could not be read | llama-server is missing or does not start; install it, or pin `llama_server_device` |

## Fine-tuning

| Symptom | Cause |
|---|---|
| Killed after about 61 minutes with `cudaErrorLaunchTimeout` | The GPU also drives the display. Keep `save_steps` small, or move the display to another card |
| Out of GPU memory with plenty of DRAM left | Multimodal full fine-tuning does not fit in 16 GB and CPU offload cannot help; use LoRA |
| NVMe offload uses tens of GB of DRAM | Not a leak; adjust `DEEPSPEED_NVME_PINNED_BUDGET_GB` |
| OOM right at the start of training | Is an inference model still loaded? Training does not exclude inference; the `/training/start` response carries a `warnings` entry when one is |
| `500` *Training is already in progress* | One run at a time; stop it first (`POST /training/stop`) |
| `400` on `/training/start` about `gpu_indexes` or `num_gpus` | The same selection rules as a load; more than one card needs NVIDIA, and asking for more cards than `CUDA_VISIBLE_DEVICES` leaves visible is refused |
| `501` about DeepSpeed on Intel XPU | `use_deepspeed` and `num_gpus > 1` are refused on Intel; train on one GPU without DeepSpeed |
| Inference works on Intel but training says `ze_data was not initialized` | oneCCL needs `libze_loader.so` (the `libze-dev` package) |

## Downloads

| Symptom | Cause |
|---|---|
| Cancelled, but it keeps running for a long time | With `HF_XET_ENABLED=1` a transfer cannot be interrupted midway |
| A small model downloaded many GB | A GGUF repo without `filename` downloads every quantization |
| A mistyped model id returned `400` | The id is checked on the Hub before the task is queued: a malformed id, or one the Hub reports as missing, is refused at once (a private model also needs a Hugging Face token). When the Hub cannot be reached for the check, the task is queued and fails later |
| The task list is empty after a restart | Download tasks live in memory only |

## Chat

| Symptom | Cause |
|---|---|
| The thinking disappeared | It is in the `reasoning_content` field, not `<think>` tags |
| No thinking from the transformers engine | Expected; that path has no reasoning parser |
| Long context drops before the first response | A proxy or client timeout is too short; the wait for the first byte is the whole prefill |
| The answer stops inside the thinking | `max_tokens` is too small |
| A fine-tuned adapter seems to do nothing | The default system prompt the service injects changes the prompt; set `DEFAULT_SYSTEM_PROMPT` to an empty string |
| Qwen3.5 ignores `repetition_penalty` | On purpose: values above 1.0 become 1.0. See [Chat](../api/chat.md) |
| A request with `tools` gets `503` *Model not loaded* | No model is loaded, perhaps only for the moment (the GPU lent to another program); ask again. Without `tools` the same state is `400` |
| `400` *Tool calling is not supported by the transformers engine* | Load the model with `llama_server` or `vllm` (for vLLM also set `vllm_tool_call_parser`) |
| `400`, `413` or `422` with a message from the engine | The engine refused the request itself (a prompt longer than the context, say); the status is passed on, so shorten or fix the request. Not a service fault |
| `reasoning_effort: "medium"` once answered `500` on Qwen4 | Qwen4's template accepts `xhigh`, `high`, `low` and `off` only; the backend now maps the level onto the nearest accepted one |

## Check upstream before calling it broken

When a third-party package misbehaves, **check its issues, changelog and compatibility table
first**. vLLM 0.27.1 failing on gemma-4 and the GGUF converter's `global_head_dim` KeyError were
both known upstream issues.

## Related

- [Pitfalls found by running it](known-pitfalls.md)
- [Error model](../api/errors.md)
- [`docs/faq.en.md`](../../../docs/faq.en.md)
