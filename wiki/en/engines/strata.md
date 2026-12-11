---
title: The Strata engine
summary: Experts of a large MoE live in DRAM, hot experts are cached on the GPU; deep sleep (NVIDIA) releases the GPU in about a second and keeps the conversation. Optional; the installer carries the package, for NVIDIA and for Intel Arc.
updatedAt: 2026-12-11
---

# The Strata engine

[Strata](https://github.com/Niko1221/Strata) is an inference server built for large MoE models.
AST uses a build with **deep sleep** added.

## The problem it solves

A MoE's experts live in **DRAM**, and **hot experts are cached on the GPU**, with the cache sized to
fill the card.

| | vLLM expert offload | Strata |
|---|---|---|
| Where experts live | Chosen with `vllm_cpu_offload_params=["experts"]` | That is the design |
| What is on the GPU | KV cache + non-expert weights | **A cache of hot experts** |
| Releasing the GPU | sleep: **KV dropped** | deep sleep: **KV and conversation kept** |

## Can it be used

Optional. **The installer carries a Strata package and installs it the first time you load a Strata
model**, so you do not set `STRATA_HOME` yourself. Which package depends on the GPU:

| GPU | Package | Deep sleep |
|---|---|---|
| NVIDIA (checked first: a PC with both gets this one, unless `TRUSTA_ACCEL=xpu` says the install was made for Intel) | CUDA | **Yes** |
| Intel Arc (Windows or Linux) | Intel (SYCL) | **No** (see below) |
| Anything else | None; the `strata` engine is not offered | |

> The package is Strata with **deep sleep** added, compiled, together with Strata's Python side;
> it does not come from Strata's own download. The backend always starts the CUDA engine with
> `--sleep-mode`, so the prebuilt engine Strata's own setup downloads (which lacks that flag)
> cannot be used.

If you run the backend from a source checkout instead, `TRUSTA_SETUP_STRATA=1` with `setup_env`
installs the package (on an NVIDIA or an Intel GPU; off by default), or `STRATA_HOME` pointing to
an installed package (holding `serve/server.py`) makes `strata` appear in `GET /health`'s
`supported_engines`; the settings are in the Strata section of
[`backend/.env.example`](../../../backend/.env.example). On Windows the install folder path may be
at most 110 characters (the install script refuses a longer one).

**Updates.** When the package the build carries is newer than the Strata the backend installed
earlier, the next load updates that install in place. Only an install the backend made itself is
touched: a hand-made install, or an engine pinned elsewhere, is left alone.

### Which GGUF files

Strata's setup accepts a fixed list of GGUF files (the first shard's file name). `GET /config/models`
marks each GGUF with `strata_supported`, and the Strata menu only offers those. Strata 0.2.28's list:

| Model | Accepted GGUF files |
|---|---|
| Qwen3.8-Flash-Next | GSQ-RCO (Q2_0, IQ2_XS, IQ3_XXS, IQ3_S), Swift 1.5 (IQ2_XS, IQ3_XXS, IQ3_S), Coder (IQ1_M), Gyro-S / Gyro-M, and Unsloth (UD-IQ1_M, UD-Q2_0, UD-IQ2_XS, UD-Q2_K_XL, UD-IQ3_XXS, UD-Q3_K_XL, UD-IQ4_XS, UD-Q4_K_XL, UD-Q5_K_XL, UD-Q6_K_XL, Q8_0) |
| Qwen4-35B-A3B | Unsloth UD-IQ3_XXS, UD-IQ4_XS, UD-Q4_K_XL, UD-Q5_K_XL, UD-Q6_K_XL, UD-Q8_K_XL |

Unsloth's UD-IQ4_XS exists as a three-shard and a four-shard set (v3.1); both are accepted. Other
quantizations are refused.

**Qwen4-35B-A3B needs its own engine build.** An engine is compiled for one model geometry, so the
package carries a second engine (the `q4_lite` shape) and the run config names it; the backend
starts that one for these models and the main engine for everything else.

**Your own Qwen4-35B-A3B GGUF** (a fine-tune, another maker's quantization) is also accepted. It
is recognised by what its header says (the model's geometry and where the per-layer embedding table
is), not by its name: one file, or two where the second holds that table alone. It is set up as a
custom build named after the files, and runs as the official build closest to it in size.

### The first load

If the GGUF has no run config yet, the first load installs the package (if needed) and runs
Strata's setup against the GGUF **where it already is**; only the expert pack, the draft layer and
the run config are generated (for Qwen4-35B-A3B, a view of the model's trunk as well). A GGUF that
is neither in the list nor a recognisable Qwen4-35B-A3B is refused before any of this. Later loads
start directly. Where Strata keeps what it derives from a model is `STRATA_DATA_DIR`.

## Intel Arc (SYCL) package

| | CUDA package | Intel Arc package |
|---|---|---|
| Deep sleep | Yes | **No**: it is built on the CUDA driver's virtual memory, which Level Zero has no equivalent of |
| `POST /inference/sleep`, `/wake` | Allowed | **409** `This Strata engine has no deep sleep…` |
| Image reader | `strata-vision` on the GPU | `strata-vision-sycl` on the GPU, `strata-vision` on the CPU as the fallback |
| `device` in the ready message | `cuda` | `sycl` |
| Conversation cache | The engine sizes it | The backend adds `--conversation-cache-mib 2048` (`STRATA_SYCL_CONVERSATION_CACHE_MIB`) unless the run config or `strata_extra_args` set it, so a new session reuses a long system prompt |

The Intel engine is built to run on **any x86-64 CPU with AVX2**, not only the one it was built on,
and a model that is sharded keeps its own file names (as a Hugging Face cache symlink does).
Both were fixed in the 0.2.11-sleep.2 packages after a build made on a newer CPU died with an
illegal-instruction error on a server CPU without those instructions.

Measured numbers: [Strata on Intel Arc](../benchmarks/strata-intel-arc.md).

> **Newer and less tested than the CUDA path.** The packages were installed and run on a laptop
> with an integrated Arc GPU (Windows) and on a PC with a discrete Arc GPU of about 32 GB (Linux), but through Strata's own launcher; the full path
> through AST's backend has not been run on an Intel machine yet. The Windows Intel engine of the first 0.2.28 package failed every request on an Arc B390 laptop; the 0.2.28-sleep.2 packages fix that and were run on that laptop under Windows and Linux (short and 2,600-token prompts, and the picture reader), again not through AST's backend. Other Intel cards and drivers have not been tried. On Windows the backend sets
> `STRATA_DOORBELL_CHECK=1` for the Intel engine by default (without it the engine stays up but
> its replies can drift).

## How a model is described: the run config

A Strata model is not described by a list of arguments but by the **run config** Strata's setup
writes (`strata-<model>.json`: engine binary, expert pack, GGUF shards, vision encoder).

```
your strata-<model>.json ──copied, this load's overrides applied──► STRATA_RUNTIME_DIR/ ──started from that copy
```

**Your file is never modified.** Without `strata_config_path`, the backend looks in `STRATA_HOME`
for the run config whose first GGUF shard is `model_path`.

## Seven load fields, and `gpu_indexes`

```
strata_config_path · strata_max_context · strata_vram_limit_gb · strata_auto_wake
strata_extra_args · strata_vision · strata_mmproj
```

| Field | Effect |
|---|---|
| `strata_extra_args` | Engine flags set over the run config's for this load, e.g. `["--resident-budget-gib", "13.3"]`. A flag replaces the run config's flag of the same name (with its values) or is added; the file is not changed. Flags this service decides (`--serve`, `--sleep-mode`, `--vision`, and the token and dump flags) are refused, and so is giving `strata_max_context` or `strata_vram_limit_gb` together with `--max-context` or `--vram-reserve-mib` |
| `strata_vision` | Image input: `true` on (adds Strata's image encoder when the run config has none), `false` off (also frees the encoder's about 1 GB of RAM), omitted as the run config has it |
| `strata_mmproj` | The image projector GGUF; omitted: the run config's, else one found beside the model's GGUF or one folder up |

The setup the backend runs uses `--vision no`, so **a model it prepared has no image encoder until a
load sets `strata_vision: true`**. Turning it on without an mmproj the backend can find is an error.

`gpu_indexes` (the `index` values of `GET /system/resources`) works for every engine; **Strata takes
exactly one GPU**, and more than one is refused. On NVIDIA it sets the run config's `gpu`, on Intel
`ONEAPI_DEVICE_SELECTOR`. A GPU of the other vendor than the install's environment is refused. Left
out, the run config's card is used.

The remaining startup flags (KV format, KV placement, speculative window, expert cache) live in the
run config; edit that file to keep a change, or use `strata_extra_args` for one load. The API stays
small, the file is rich.

### `strata_vram_limit_gb`: less is slower; leave it unset

Strata fills the GPU with its expert cache; this value is room kept for other programs.

| Available VRAM | Decode |
|---|---|
| About 15 GB | 72–84 tok/s |
| About 8 GB | 45–54 tok/s |

**Leave it unset, and `POST /inference/sleep` when another program needs the GPU.**

## Deep sleep: release the GPU in about a second, keep the conversation

Always on; it costs nothing until the first sleep.

| | vLLM sleep | Strata deep sleep |
|---|---|---|
| Weights | Moved to pinned CPU memory | The engine's VRAM is copied to pinned host RAM |
| KV cache | **Dropped** | **Kept** |

Measured (Windows, RTX 5060 Ti 16 GB, GSQ-RCO IQ3_S, two shards of about 78 GB): sleep 1.3 s,
VRAM from 15,866 to 1,498 MiB; wake 1.0 s, and the conversation continued. The endpoints are shared
with vLLM: `POST /inference/sleep`, `POST /inference/wake`; see the sleep/wake section of
[vLLM](vllm.md) for their behaviour. For Strata, `mode: "abort"` ends this service's running
generations first, and `"wait"` lets them finish. While asleep, a generation request wakes the
model first, or gets `503` when the load set `strata_auto_wake` to `false` (default `true`).

For a comparison of three ways to give up the GPU at 256K context, see
[three ways to hand off the GPU](../benchmarks/gpu-handoff.md).

### The conversation is saved and restored on the next load

On unload, and just before a sleep, the slot is saved to `STRATA_RUNTIME_DIR/slots/<model>.slot-0.bin`
and restored on the next load. An unload while asleep keeps the save made before the sleep (a save
would have to wake the engine and take back the VRAM). No saved file is not an error:
`{"restored": false, "reason": "no saved conversation"}`. How the save went is in the unload's
`slot_save_summary` (`saved`, `tokens`, or a `reason`); a refused save (for example the engine says
there is not enough RAM) does not stop the unload or the sleep.

> This is not the server-side chat history of `session_id`: what is saved here is the engine's own
> KV, not a message list.

## Per-request switches

Chat requests (`/v1/chat/completions`) may carry Strata-only fields; other engines never see them:

| Field | Effect |
|---|---|
| `strata_amx` | `true` / `false`: the AMX CPU share of prompt reading for this request; omitted: the engine's start-up setting (see [prompt reading with AMX](../benchmarks/strata-amx-prefill.md)) |
| `strata_checkpoint` | `false` marks a one-shot call (a classifier, a judge) so it does not replace the conversation checkpoint the next turn needs |
| `strata_prefix` | Where a shared prefix ends (`{"messages": K}`, `{"message": I, "chars": N}` or `{"tokens": N}`); dropped, and logged, when the messages AST sends differ from the request's up to that point |

## Environment defaults at load

```
STRATA_UNBUFFERED_LOAD=1    STRATA_NO_ARENA_THP=1          (all platforms)
STRATA_PLE_AUTO_RAM=0                                       (Windows)
STRATA_DOORBELL_CHECK=1                                     (Windows, Intel engine)
```

Applied only when you have not set them yourself. The first two are explained below; on Windows the
third keeps the engine from locking a large table in RAM, which would leave no room for the sleep
backup (every sleep answered 409), and the fourth is the Intel check described above.

The first two: The reason is a measured incident: loading a
50 GiB expert arena through the page cache kept memory pressure above systemd-oomd's 50% threshold
for long enough (69.8% measured) that **oomd logged out the whole desktop session**. Unbuffered,
with transparent huge pages off, the same load peaked at 0.2% and **read faster**
(9.1–10.0 GiB/s against 6.4).

## How it runs

Like llama-server and vLLM: the worker starts the server (listening only on
`127.0.0.1:STRATA_PORT`) and the main process talks to it over HTTP. The wait for the model to load
is capped by `STRATA_HEALTH_TIMEOUT`, 900 s by default (it reads tens of GB). On failure the last 40
lines of the server log are attached.

## Settings

| Variable | Default | Notes |
|---|---|---|
| `STRATA_HOME` | empty | Strata's install directory (holding `serve/server.py`). Empty: the installer's package is installed on the first load |
| `STRATA_INSTALL_DIR` | empty | Where that package is installed: empty means next to the project; the desktop app uses a `strata` folder in its data directory |
| `STRATA_PYTHON` | — | Interpreter for `serve/server.py`, normally Strata's own `.venv` |
| `STRATA_ENGINE_BINARY` | — | The engine build; written for you when the package is installed |
| `STRATA_VISION_BINARY` | empty | Strata's image encoder, used when a load turns image input on and the run config has none. Empty: the reader beside the engine |
| `STRATA_DATA_DIR` | empty | Where Strata keeps what it derives from a model (expert pack, draft layer): gigabytes, minutes to make again. Empty: Strata's own default, beside the install |
| `TRUSTA_ACCEL` | empty | `cuda` or `xpu`, the accelerator the install chose; decides which package a PC with both GPUs uses. Empty: detect, NVIDIA first |
| `STRATA_SYCL_CONVERSATION_CACHE_MIB` | `2048` | Intel engine only; RAM for finished conversations. `0` adds nothing |
| `STRATA_PORT` | `5002` | Loopback port |
| `STRATA_HEALTH_TIMEOUT` | `900` | Seconds to wait for the model to load |
| `STRATA_RUNTIME_DIR` | `./.cache/strata` | Run-config copies, server log, saved conversations |

## Related

- [Choosing an inference engine](index.md)
- [vLLM](vllm.md) — the other engine that can sleep
- [Strata on Intel Arc](../benchmarks/strata-intel-arc.md)
- [Prompt reading with AMX](../benchmarks/strata-amx-prefill.md)
- [Strata and vLLM on one 48 GB GPU](../benchmarks/strata-vs-vllm.md)
- [Three ways to hand off the GPU](../benchmarks/gpu-handoff.md)
