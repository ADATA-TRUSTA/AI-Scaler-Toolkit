---
title: 從症狀反查
summary: 看到某個症狀時先查什麼；最前面是症狀會把人帶往錯誤方向的幾個案例。
updatedAt: 2026-12-11
---

# 從症狀反查

**進入點是症狀，不是元件。** 原因的細節在各自的頁面，這裡只做「看到 X 先查 Y」。
安裝與一般使用的問題見 [`docs/faq.md`](../../../docs/faq.md)。

## 症狀會指向錯地方的幾個

| 症狀 | 看起來是 | 實際上是 |
|---|---|---|
| 「訓練失敗」，但 `output_dir` 有權重 | 訓練壞了 | **最後的 GGUF 轉換失敗**。權重已存好，不用重訓；用 `POST /config/models/convert` 手動轉。見 [GGUF 轉換](../models/gguf-conversion.md) |
| vLLM 說找不到模型，但路徑是對的 | 模型路徑錯 | **缺 GPU 編譯器**：Intel 少 `intel-ocloc`（`No such file or directory: 'ocloc'`），NVIDIA 少 `nvcc` |
| 改了設定重新載入，被拒絕了 | 設定沒被接受 | **已載入的模型不會就地重載。** `409` 會列出不同的設定；先卸載再載入。只有完全相同的請求才回 `already_loaded` |
| 微調過的模型答得比微調前差 | 微調失敗 | **thinking 被打開了**，而訓練資料沒有 think block。用 `enable_thinking: false` 再試 |
| agent 回空字串，像是 merge 失敗 | merge 壞了 | **LoRA scaling 變成 1.0**，adapter 幾乎沒作用 |

## 別台機器連不上

**先看狀態碼與訊息：**

| 回應 | 意思 | 怎麼辦 |
|---|---|---|
| `403` …*available on the computer running AI Scaler Toolkit only* | 這個路徑只限本機。網頁介面與 `/docs` 永遠如此 | 在本機開；或確認要打的是 `/v1/` |
| `403` …*the inference API (/v1/) only* | 路徑在管理 API，而 `SERVICE_REMOTE_ACCESS` 是預設的 `inference` | 要開就設 `all`，**但先讀風險說明** |
| `403` …*not enabled on this service* | `SERVICE_API_KEY` 是空的 | 在設定裡開啟遠端存取並設 key |
| `401` …*A valid API key is required* | key 不對或格式不對 | `Authorization: Bearer <key>`，只認 bearer |
| `403` …*Web pages from other sites cannot use this service* | 跨站網頁，或 `Origin` 是 `null` | 從本機提供的頁面開 |
| `403` …*must be addressed to localhost or an IP address* | `Host` 不是 localhost 也不是 IP | 用 `localhost` 或 IP 連 |
| `429`，連一下就全部被拒 | 一分鐘錯 10 次 key → 鎖 5 分鐘（對 `/health` 送錯的 key 也算）；`Retry-After` 會說明要等多久 | 等它過去，或重啟服務 |
| 經另一台機器上的反向代理開網頁介面是 `403` | 後端看到的是代理的位址，不是本機；`X-Forwarded-For` 從不被讀取 | 在本機開網頁介面。見 [放在反向代理後面](reverse-proxy.md) |
| 經同一台機器上的反向代理，不帶 key 也全開 | 後端看到的是 127.0.0.1 | 在代理做驗證。見 [放在反向代理後面](reverse-proxy.md) |

`/health` 沒有 key 時只回「它活著」，所以從別台機器看不到可用的引擎清單。

## 載入模型

| 症狀 | 原因 |
|---|---|
| `409 A model is already loaded` | 一次只能載一個，先卸載 |
| `409 A model is already being loaded` | 上一個還在載入 |
| `409 A model is being unloaded` | 等卸載完成再載入 |
| `409` 並列出 *Settings that differ from the loaded model* | 同一個模型但設定不同；先卸載 |
| `501` 與一句說明 | 平台不支援（非 Linux 上的 vLLM、vLLM 沒裝、Strata 沒設定）；那句話就是原因 |
| `400`，內容是 `gpu_indexes` 或 `llama_server_device` | 這個選擇無法照辦。見 [GPU 選擇](#gpu-選擇) |
| `ValueError: When passing device_map as a string...` | `device_map` 送了 `none`；改用 `cuda:0` 或 `auto` |
| 載入成功但在 CPU 上跑 | 省略 `device_map` 會落在 CPU |
| 多模態 GGUF 沒有視覺 | 少了 mmproj，**而且不會報錯** |
| Windows 上 transformers 載入失敗，`No module named 'triton'` | transformers 5.25 用 Hub kernels 載入模型，而它們會 import Triton，Windows 沒有。自 v0.8.1 起，後端在 Windows 上設 `USE_HUB_KERNELS=NO`，除非該變數已經有值 |
| 比顯卡大的 MoE 載不起來 | vLLM 用 `vllm_cpu_offload_params=["experts"]`；llama.cpp 用 `n_cpu_moe`；或用 [記憶體估算](../memory/estimation.md) 的 `recommend` |
| 模型載入成功，但每次生成都連不上 | llama-server 的埠號問題；確認沒有手動設定 `llama_server_url` 指到別處 |

## vLLM

| 症狀 | 查 |
|---|---|
| 選單裡沒有 vLLM | 主機不是 Linux 或沒裝；看 `GET /health` 的 `supported_engines`。setup 預設在 CUDA 與 Intel GPU 主機上安裝 vLLM；若 setup 是用 `TRUSTA_SETUP_VLLM=0` 跑的就沒有，用 `TRUSTA_SETUP_VLLM=1` 再跑一次 |
| Intel 內顯上，第一次之後的每次載入 KV cache 都變小，或被拒絕並回 *Not enough memory ... on this Intel iGPU* | 內顯與系統共用記憶體，驅動在結束後仍把一些頁面留在 pool 裡，而 vLLM 自己的可用記憶體數字沒算到。後端依實際可用的記憶體（MemAvailable 加上 pool 裡的頁面）決定 KV cache 大小，光是權重就放不下時拒絕；重開機才會還回洩漏的記憶體 |
| 載入逾時，而錯誤訊息裡有 `jit_build=started ...`（第一次使用的 kernel 正在編譯） | FlashInfer 第一次使用時才編譯 kernel，很慢；調高 `VLLM_HEALTH_TIMEOUT`，若機器因此耗盡 RAM 就調低 `MAX_JOBS`。後端決定那次編譯的規模時也會參考 systemd 的記憶體限制 |
| `is less than desired gpu memory utilization` | 調低 `vllm_gpu_memory_utilization`，不是換大卡 |
| tool 結果之後的回覆是空的 | reasoning parser 把整個回覆當成思考；有 parser 時 thinking 預設關，確認請求沒有強制打開 |
| 重啟後撞埠 | 殘留的 `vllm serve`。服務啟動時會清；手動起的不算 |
| `/dev/shm` 一直滿 | 被強制結束的 server 留下的 offload 區域 |
| KV offload 目錄越來越大 | vLLM 不會從磁碟層刪檔；設 `vllm_kv_offloading_disk_max_gb` 或呼叫 cleanup |
| 有 NVMe 層卻沒有命中 | DRAM 層放不下要重用的前綴（DRAM 層是閘門） |

## sleep／wake

| 症狀 | 原因 |
|---|---|
| sleep 回 `409` | 沒有載入模型，或這個引擎不支援：只有 vLLM（載入時開 `vllm_enable_sleep_mode`）與 Strata。**Intel（SYCL）版 Strata 引擎沒有 deep sleep** |
| vLLM 的 sleep 載入前就被拒 | `VLLM_SERVER_HOST` 不是 loopback 時不能開 sleep mode |
| **wake 回 `502`** | 睡著時別的程式拿走了 GPU 記憶體。最常見的 wake 失敗 |
| sleep 之後對話不見了（vLLM） | 正常：vLLM 的 sleep 丟掉 KV。要保住對話用 Strata |
| sleep 很久才回 | 預設 `mode: "wait"` 會等進行中的生成結束；要立刻停用 `abort` |

## Strata

| 症狀 | 原因 |
|---|---|
| 選單裡沒有 `strata` | `STRATA_HOME`（有 `serve/server.py` 的 Strata 安裝）與可安裝的套件兩者都沒有：第一次載入會依這台主機的 GPU（NVIDIA，或 Linux、Windows 上的 Intel）從 `vendor/` 的套件安裝 Strata，兩者任一成立後 `GET /health` 的 `supported_engines` 就會列出 `strata`。其他 GPU 沒有 Strata |
| `STRATA_ENGINE_BINARY is empty` | 必填，要指向已安裝套件的引擎（`engine/strata`）。該 build 有沒有 deep sleep 是讀它旁邊的 `BUILD.json` |
| 升級之後的 Strata 載入仍跑舊引擎 | 當 build 附帶較新的套件時，之後的載入會更新由這個後端安裝的 Strata；手動安裝的、或引擎被釘在別處的，不會動 |
| Intel 版 Strata 上每個新的 agent session 都重讀很長的 system prompt | SYCL 引擎自己不保留對話快取；run config 與 `strata_extra_args` 都沒設時，後端會加上 `STRATA_SYCL_CONVERSATION_CACHE_MIB`（預設 2048）。設 `0` 就不加 |
| 載入 50 GB 的模型時桌面被登出 | systemd-oomd。確認沒有把 `STRATA_UNBUFFERED_LOAD`、`STRATA_NO_ARENA_THP` 設成 0 |
| decode 比預期慢很多 | `strata_vram_limit_gb` 設太低；建議留空 |
| 載入逾時 | `STRATA_HEALTH_TIMEOUT` 預設 900 秒 |

## GPU 選擇

| 症狀 | 原因 |
|---|---|
| `400` *gpu_indexes is empty* | 至少給一張卡，或整個省略；只用 CPU 的話，transformers 用 `device_map: "cpu"`、llama_server 用 `n_gpu_layers: 0` |
| `400` *gpu_indexes ... not found* | index 是 `GET /system/resources` 的（`gpus[].index`），不是引擎自己的編號；訊息會列出這台機器有的 GPU |
| `400`，說某張卡不屬於這個後端的環境 | 每個引擎都只用後端部署環境的卡（`TRUSTA_ACCEL`：`cuda` 是 NVIDIA、`xpu` 是 Intel）。看 `GET /system/resources?mode=spec` 的 `gpus[].engines`、`engine_issues`、`native_accel` |
| `400`，說某引擎一次只用一家廠商 | transformers 與 vLLM 用同一個 torch build，所以一次一家廠商 |
| `400`，說 Strata 只能一張 | `strata` 的 `gpu_indexes` 只收一張卡 |
| `400`，說某張卡被 `CUDA_VISIBLE_DEVICES` 隱藏，或 `ONEAPI_DEVICE_SELECTOR` 已經選了裝置 | 服務本身帶著那個環境變數執行；省略 `gpu_indexes`，或不帶它啟動服務 |
| `400`，說某張卡對不上 llama-server 的裝置 | 改用 `llama_server_device`；`GET /system/llama-devices` 列出可用的值（它們不是 `/system/resources` 的 index） |
| `503`，說讀不到 llama-server 的裝置清單 | llama-server 不存在或起不來；安裝它，或直接指定 `llama_server_device` |

## 微調

| 症狀 | 原因 |
|---|---|
| 約 61 分鐘被 `cudaErrorLaunchTimeout` 中止 | 顯卡同時驅動螢幕。`save_steps` 設小，或把螢幕接到別的卡 |
| GPU 不夠但 DRAM 還很多 | 多模態 full fine-tune 在 16 GB 放不下，CPU offload 救不了；用 LoRA |
| NVMe offload 吃掉幾十 GB DRAM | 不是洩漏；調 `DEEPSPEED_NVME_PINNED_BUDGET_GB` |
| 訓練一開始就 OOM | 推論模型還載著？訓練與推論不互斥；有模型載著時，`/training/start` 的回應會帶 `warnings` |
| `500` *Training is already in progress* | 一次只能跑一個；先停掉它（`POST /training/stop`） |
| `/training/start` 回 `400`，內容是 `gpu_indexes` 或 `num_gpus` | 規則與載入的 GPU 選擇相同；多於一張卡需要 NVIDIA，要的卡數超過 `CUDA_VISIBLE_DEVICES` 留下的可見卡數也會被拒絕 |
| `501`，說 Intel XPU 上的 DeepSpeed | Intel 上 `use_deepspeed` 與 `num_gpus > 1` 都被拒絕；改用單卡、不用 DeepSpeed 訓練 |
| Intel 上推論可以，訓練報 `ze_data was not initialized` | oneCCL 需要 `libze_loader.so`（`libze-dev` 套件） |

## 下載

| 症狀 | 原因 |
|---|---|
| 按了取消，過了很久還在跑 | `HF_XET_ENABLED=1` 時傳輸無法中途中斷 |
| 小模型卻下載了好幾 GB | GGUF repo 沒給 `filename`，會抓全部量化版本 |
| 打錯 model id 回了 `400` | 任務排入之前會先到 Hub 檢查：格式不合法、或 Hub 回報不存在的 id 會立刻被拒（私有模型還需要有權限的 Hugging Face token）。檢查時連不上 Hub 的話，任務照常排入、之後才失敗 |
| 重啟後任務清單空了 | 下載任務只存在記憶體 |

## 對話

| 症狀 | 原因 |
|---|---|
| 思考過程不見了 | 在 `reasoning_content` 欄位，不是 `<think>` 標記 |
| transformers 引擎沒有思考過程 | 正常，那條路徑沒有 reasoning parser |
| 長 context 的第一個回應就斷線 | 代理或用戶端的逾時太短；等第一個 byte 就是整段 prefill |
| 答案停在思考裡 | `max_tokens` 太小 |
| 微調 adapter 好像沒有作用 | 服務注入的預設 system prompt 改變了 prompt；把 `DEFAULT_SYSTEM_PROMPT` 設成空字串 |
| Qwen3.5 的 `repetition_penalty` 沒生效 | 刻意的：>1.0 會被改成 1.0。見 [對話](../api/chat.md) |
| 帶 `tools` 的請求得到 `503` *Model not loaded* | 目前沒有載入模型，可能只是暫時（GPU 借給別的程式）；稍後再問。沒帶 `tools` 時同樣狀態是 `400` |
| `400` *Tool calling is not supported by the transformers engine* | 改用 `llama_server` 或 `vllm` 載入（vLLM 另要設 `vllm_tool_call_parser`） |
| `400`、`413` 或 `422`，訊息來自引擎 | 引擎自己拒絕了請求（例如 prompt 比 context 長）；狀態碼原樣轉出，縮短或修正請求即可。不是服務的錯 |
| Qwen4 上 `reasoning_effort: "medium"` 曾回 `500` | Qwen4 的 template 只接受 `xhigh`、`high`、`low`、`off`；後端現在會把等級對應到最接近、它接受的那一級 |

## 先查上游，再說壞掉

第三方套件出問題時，**先查它的 issue、changelog、版本相容表**。
例如 vLLM 0.27.1 載不動 gemma-4、GGUF 轉換器的 `global_head_dim` KeyError，都是上游的已知問題。

## 相關

- [跑了才發現的坑](known-pitfalls.md)
- [錯誤模型](../api/errors.md)
- [`docs/faq.md`](../../../docs/faq.md)
