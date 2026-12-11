---
title: The llama.cpp engine (llama_server)
summary: Serves GGUF through a managed llama-server; how its command line is built, which flags you may not set, slot cache, mmproj, and measured tuning.
updatedAt: 2026-12-11
---

# The llama.cpp engine (`llama_server`)

**Serves GGUF.** The backend manages a `llama-server` child process; generation goes from the
main process straight to it over HTTP.

## Two kinds of binary

| Kind | Source | How it is called |
|---|---|---|
| Standalone `llama-server` | What setup installs: built from source on Linux, llama.cpp's release zip on Windows | Arguments directly |
| Unified `llama` | Only when you point `LLAMA_SERVER_BINARY` at one (for example llama.cpp's own install script) | With the `serve` subcommand |

The arguments are the same; the backend tells them apart by file name. `LLAMA_SERVER_BINARY`
decides which one is used, and the service logs it and where the value came from at startup.

**The pinned build is llama.cpp `b12977`** (release v1.1.1, 2026-12-04), the first release that
runs Qwen4-35B-A3B; older builds refuse its GGUF (`unknown pre-tokenizer type: 'qwen4'`).
`TRUSTA_LLAMA_VERSION` (Linux) or `-LlamaVersion` (Windows) overrides it at setup. Which backend is
built follows the install's accelerator: **CUDA** for `cuda`, **Vulkan** for `xpu`
(`TRUSTA_LLAMA_BACKEND` / `-LlamaBackend` forces `cuda`, `vulkan` or `cpu`). Every engine uses only
the GPUs of the accelerator the backend was installed for, so a CUDA build is not asked to drive an
Intel card on an Intel install.

## How the command line is built

```
[binary] [serve] -m <model> --host --port -np -c -b --alias
         -lv 4 --api-key <internal key> --cors-origins <this service>
         [-ngl] [-ncmoe] [--device] [--slot-save-path] [--mmproj] [--jinja]
         [--no-host --no-repack]
         <llama_server_extra_args>
```

**`llama_server_extra_args` always goes last.** llama-server takes the last of a repeated flag, so
your values override the automatic ones.

| Added automatically | Not added when |
|---|---|
| `-ncmoe` | `n_cpu_moe` is 0 |
| `--device` | `llama_server_device` is not set |
| `--mmproj` | None was found, or you already wrote one in the extra args |
| `--jinja` | You already wrote `--jinja` or `--no-jinja` |
| `--no-host --no-repack` | `n_cpu_moe` is 0, the offload target is not an Intel integrated GPU, or you already wrote them. On an iGPU, experts kept on the CPU would otherwise land in a host buffer that is GPU memory too, so `-ncmoe` saved nothing |

`-lv 4` (verbosity) is always sent: the layer split and per-device buffer sizes that
`/inference/status` reports are read from log lines llama.cpp only prints at that level.

**`--no-mmap` and `--mlock` are rewritten.** llama.cpp v1.0 replaced them with `--load-mode`, and
`b12977` refuses the old spellings. For a binary that has `--load-mode`, the backend turns them into
it (`--no-mmap` is `none`, `--mlock` is `mmap+mlock`, both are `mlock`); an explicit `--load-mode`
wins. A binary without it gets the old flags unchanged.
### Flags you may not set

These flags belong to the service; putting them in `llama_server_extra_args` is refused before
anything starts (422): `--host`, `--port`, `--api-key`, `--cors-*`, `--ssl-*`, `--path`,
`--api-prefix`, `--slot-save-path`, `--log-file`, and a few more.

Why: llama-server accepts any origin by default, and these flags could move it off loopback, open
its CORS, or make it read and write files. For the same reason `llama_server_url` accepts only a
loopback address.

### The internal API key

The backend always starts llama-server with a key (`LLAMA_SERVER_API_KEY`; **a new random one on
every start** when unset), so that not even a web page on this machine can use that llama-server
directly.

> Side effect: a program that calls llama-server's port directly loses access whenever the backend
> restarts. Either set a fixed `LLAMA_SERVER_API_KEY`, or go through the backend's `/v1/`.

### Why `--jinja` is passed explicitly

**The thinking switch (`enable_thinking`) and the extraction of `reasoning_content` both need the
GGUF's jinja chat template.** Newer llama-server enables it by default, older ones do not, so it is
passed explicitly. Without `--jinja` there is no `reasoning_content`.

### What `--device` is for

Pinning the offload device (`llama_server_device`). For example, on a machine with both an NVIDIA
and an Intel GPU, choose `Vulkan1` to use the Intel one; otherwise Vulkan picks the NVIDIA card
first. The ids are the binary's own, listed by `GET /system/llama-devices` (`CUDA0`, `SYCL0`,
`Vulkan1`); a Vulkan build numbers every adapter in the loader's order, not nvidia-smi's.

- **A device the build does not have is refused** (400), with the list it has.
- **Left unset on an Intel install** (`TRUSTA_ACCEL=xpu`) where a Vulkan build would pick another
  card first, the backend pins the Intel card (the one with most memory) and logs it.
- **`gpu_indexes`** (the `index` values of `GET /system/resources`) maps to the `--device` ids by
  vendor and name, and several GPUs split the layers across them (llama.cpp's default). A `--device`
  in the extra args is refused alongside it, and `llama_server_device` only if it names other cards.
  A CUDA card hidden by `CUDA_VISIBLE_DEVICES` is refused.
- The memory estimate is sized against the card the load lands on.

## Slot cache: text-only conversations can be saved

| Model | `prefill_strategy` | Behaviour |
|---|---|---|
| Text-only | **`slot`** | Restore each slot's KV on load, save it on unload |
| Multimodal | `cache_prompt` | Slots untouched; prompt cache only |

The restore result is in `/inference/status` as `slot_restore_summary` (`{restored, total, slots}`).

> Measured: after a restore you must **continue the same conversation** for the cache to apply.
> Asking the same question again requires rewinding recurrent state, which a slot file has no
> checkpoint for, so the whole prefix is recomputed. See
> [three ways to hand off the GPU](../benchmarks/gpu-handoff.md).

## Reported metadata

| Field | What it is |
|---|---|
| `llama_capabilities` | What the server says it supports |
| `llama_model_meta` | Includes `n_ctx_train` (the model's own limit) |
| **`served_context_length`** | **The window this load actually got** (one slot's share: `-c` is split across the `-np` slots) |
| `prefill_strategy`, `slot_restore_summary` | See above |
| `llama_server_device`, `gpu_devices` | The `--device` this load runs on (named by you, or chosen by the backend on an Intel install) and the GPUs behind it |
| `llama_server_np`, `n_cpu_moe` | The slots and the expert layers kept on the CPU |

Put `served_context_length` next to `n_ctx_train` to see whether a limit comes from the engine or the model.

## mmproj: without it, vision does not work

The backend finds a multimodal GGUF's vision projector from `llama_server_mmproj`, the extra args,
or by looking beside the model file, one folder up, and in the model's Hugging Face cache
snapshot (BF16 first, then F16). **If one is detected but the file is missing, loading fails**
instead of silently continuing.

> For gemma-4 in production, add `--image-min-tokens 280` to the extra args (measured).

## Measured tuning

Conditions: RTX 5060 Ti 16 GB, Intel Core Ultra 5 225 (6 P-cores + 4 E-cores), Linux.

| Fact | Measured |
|---|---|
| **On hybrid CPUs, set `-t` yourself, to the P-core count** | Qwen3.5-35B-A3B Q4_K_M, `-ncmoe 20`: default 14.1 tok/s → `-t 6` 23.5 → **`-t 10` drops to 9.8**. llama.cpp splits work evenly, so E-cores become each layer's critical path. Add `-t <P-cores>` via `llama_server_extra_args` |
| **Do not feed it BF16 GGUF** | Qwen3-4B fully on GPU: BF16 49 tok/s, Q8_0 88 tok/s. Both reach about 83% of the memory-bandwidth limit; BF16 is simply twice the size |
| **Use `n_cpu_moe` when a MoE does not fit** | Expert weights go to RAM; attention and KV stay on the GPU. See [Memory estimation](../memory/estimation.md) |
| **Benchmarking llama-server outside AST: set `OMP_WAIT_POLICY=active`** | With experts on the CPU, decode inside AST is about 16% faster than standalone (47.5 vs 40.7 tok/s). The difference is OpenMP's wait policy: AST's environment happens to load PyTorch's libgomp. Keep both sides the same when comparing |

## Startup failures

The backend keeps the child's recent stderr (up to 12 lines / 2000 characters), builds a one-line
summary from the exit code, and checks whether it was an OOM rather than calling every failure one.

## Related

- [Choosing an inference engine](index.md)
- [Memory estimation](../memory/estimation.md) — how `-ngl` and `-ncmoe` are computed
- [GGUF conversion](../models/gguf-conversion.md)
- [Chat](../api/chat.md) — thinking and `reasoning_content`
