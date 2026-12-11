---
title: The transformers engine
summary: The only engine that generates inside the worker and the only one that needs no conversion, which makes it the place to check a fresh fine-tune. Includes device_map and quantization caveats.
updatedAt: 2026-12-11
---

# The transformers engine

## Its value: no conversion

| Engine | What a fine-tuning result needs |
|---|---|
| **transformers** | **A LoRA/QLoRA adapter loads from its path** (base and adapter given separately) |
| llama.cpp | Merge, then convert to GGUF |
| vLLM | Merge |

So it is the place to **check a fine-tune right away**. To judge what fine-tuning did, loading the
f16 adapter here is the cleanest test: no quantization loss and no conversion step in between.

The cost is concurrency: one forward pass at a time, no batching.

## `device_map`: the only placement control

Carried out by `accelerate`.

| Value | Result |
|---|---|
| `cuda:0` (or `cuda:N`, `xpu:N`) | Everything on that GPU |
| `auto` | accelerate splits across GPU/CPU. **The default when the field is omitted** |
| `balanced`, `balanced_low_0`, `sequential` | The other accelerate placement strategies |
| `cpu` | Everything on the CPU |
| `null` | No placement given: loads on the `cpu`, not the GPU |
| `none`, or any other string | Refused before the load starts (`422`), naming what is accepted |
| An object, e.g. `{"": 0, "cpu": "cpu"}` | Passed to accelerate as it is |

> `GET /config/offload_types` offers `cuda:0` ("No Offload", keep all in the GPU), `cpu` and `auto`.
> It used to list `none`, which transformers rejects; **to keep everything on the GPU, use
> `cuda:0`**, and to split automatically, `auto`.

`gpu_indexes` (the `index` values of `GET /system/resources`) limits the worker to those GPUs, which
must all be of one vendor (the torch build's). Inside the worker they are numbered 0..n-1, and the
GPU numbers in `max_memory` and `device_map` are then read as `/system/resources` indexes too.

### Placement is derived only when quantizing

Three conditions must all hold: **quantization is requested** (`int4`/`int8`; `nf4`/`fp4` are
accepted too, and `int4` is built as nf4 unless `fp4` is asked for),
`device_map == "auto"`, and **`max_memory` is given**. The model is then built once on the
`meta` device to measure its structure, and placed against a budget scaled for the quantized size.
Without quantization, accelerate's `"auto"` is used as-is.

### Intel GPUs load to CPU first

`accelerate` does not recognise `"xpu:N"`, so when the target is an XPU the model is loaded to the
CPU and moved afterwards.

## Windows: Hub kernels are off

transformers 5.25 loads every model with Hub kernels unless told otherwise, and those layers import
Triton, which Windows does not have (a load ended with "No module named 'triton'"). On Windows the
backend sets `USE_HUB_KERNELS=NO` when you have not, so the model runs its own layers. Linux keeps
the default.

## Placement reported after loading

| Field | Content |
|---|---|
| `device` | Main device |
| `device_map_summary` | e.g. `cuda:0:30, cpu:10` |
| `layer_lines` | Sampled layer placement |
| `memory_usage` | GPU usage |

## No `reasoning_content`

The upstream servers of the server engines split thinking into `reasoning_content`; this path has
no server-side reasoning parser, so **the field does not appear**. That is a difference between
paths, not a bug.

## Freeing memory

| Method | What it does |
|---|---|
| `POST /inference/cleanup_generation_memory` | Clears what generation left behind |
| Unload | **Ends the whole worker process**; VRAM always comes back |
| `POST /inference/force_cleanup_gpu` | Forced recovery after a worker failure |

## When to choose it

| Situation | Use it? |
|---|---|
| Just fine-tuned, want to try the adapter | ✅ Its best use |
| One user, low concurrency, an HF model | ✅ |
| Windows | ✅ |
| Serving several users | ❌ No batching |
| Model larger than the GPU | ❌ Use llama.cpp, vLLM expert offload, or Strata |

## Related

- [Choosing an inference engine](index.md)
- [Offload](../memory/offload.md)
