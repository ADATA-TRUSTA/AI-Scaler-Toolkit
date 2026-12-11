---
title: 跑了才發現的坑
summary: 讀程式碼看不出來、跑起來才知道的事；每一條都標明是實測還是事故紀錄。
updatedAt: 2026-12-11
---

# 跑了才發現的坑

> **收錄標準：讀程式碼看不出來的事。** 每一條標明驗證程度：
> **實測**＝有量測數字；**事故**＝真實發生過、記錄了原因，但沒有保留量測數字。

## 順序錯了不會報錯

最危險的一類：沒有任何錯誤訊息。後端已經把這幾條固定下來，改程式碼時要知道。

| 坑 | 後果 |
|---|---|
| 設定 `spawn` 之前就 import 了碰 CUDA 的模組 | `fork` 複製已初始化的 CUDA context（未定義行為） |
| 在讀設定之前 import transformers | `HF_HOME` 還沒生效，模型快取落到別的地方 |
| 先載入模型才建立 DeepSpeed 設定 | ZeRO-3 在載入期的分片靜默放棄 |
| 先載入模型才開圖片訓練模式 | 多模態模型沒有 vision tower |
| CUDA 或 Level Zero 初始化之後才設 `CUDA_VISIBLE_DEVICES`／`ONEAPI_DEVICE_SELECTOR` | 它們只在第一次初始化時讀一次，之後再改沒有作用。worker 在 import torch、啟動任何引擎伺服器之前，就先套用該次載入的 GPU 選擇（微調 worker 也是先設好它的卡） |

## 硬體與長時間執行

| 坑 | 細節 | 驗證 |
|---|---|---|
| **顯卡同時驅動螢幕會中止長時間訓練** | RTX 5060 Ti 同時驅動桌面，ZeRO-3 訓練約 61 分鐘被 `cudaErrorLaunchTimeout` 中止。API 沒有 resume | 實測 |
| **省略 `device_map` 落在 CPU** | 不是 GPU | 實測 |
| **`device_map="none"` 拋 `ValueError`** | 雖然 `GET /config/offload_types` 列出了它 | 實測 |
| **多模態 full fine-tune 在 16 GB 放不下** | backward 時 OOM；DRAM 夠也沒用 | 實測 |
| **載入 50 GiB 的 Strata 模型讓桌面被登出** | page cache 讓 memory pressure 停在 oomd 的 50% 門檻之上（69.8%）。預設已改成 unbuffered，尖峰 0.2% | 實測 |
| **NVMe offload 的 DRAM 用量是真的** | swap buffer + fp32 staging，不是 page cache | 實測 |
| **最新一則 user 訊息後面的 `/think`／`/no_think` 後綴會弄壞 Strata 的快取** | 後綴只加在最新一輪，下一輪的歷史就跟快取的 prompt 對不上：Qwen3.8-Flash-Next 的第 2 輪重用 0 個 token（2,356 ms，沒有後綴時 674 ms）。後端現在只透過 `chat_template_kwargs` 切換 thinking，不動訊息文字 | 實測（記錄在程式碼裡） |
| **沒有對話快取的 Intel Strata 引擎，每個新 session 都重讀 prompt** | 上一個 session 之後的一個短請求蓋掉了快取的 prompt，每個新的 Hermes session 都重讀約 13K 個 token（Arc B390 上約 90 秒）；有 2,048 MiB 的快取時只要 37 ms。所以 `STRATA_SYCL_CONVERSATION_CACHE_MIB` 預設 2048 | 實測（記錄在程式碼裡） |
| **Strata 在生成中、或太快被卸載，會留下記憶體** | 卸載以前要等進行中的回答結束（一次 2,500 token 的回答中途卸載等了 37 秒；現在會先結束進行中的生成），再等 Strata 存好對話。50 GB 的模型曾因 worker 在 7.5 秒後被強制結束，API 已回報卸載完成，伺服器卻還佔著 49.7 GB RAM 與 15 GB VRAM；現在卸載最多等引擎 120 秒 | 事故 |
| **Intel 內顯跨 vLLM 執行會洩漏驅動記憶體** | 每次 vLLM 結束，超過約 12 GiB 的 page pool 之後會留下約 3.3 GiB，只有重開機才還得回來（kernel 7.0.0-38、Panther Lake）；之後的載入 KV cache 越來越小（三次載入在 0.9 下依序 16.6、13.6、9.8 GiB）。後端改用實際可用的記憶體來決定 KV cache 大小 | 實測（記錄在程式碼裡） |

## 量測陷阱

| 陷阱 | 說明 |
|---|---|
| **在 AST 之外量 llama-server，decode 慢約 16%** | AST 的環境剛好用到 PyTorch 附的 libgomp。單獨量時設 `OMP_WAIT_POLICY=active`；做 A/B 時兩邊要一致 |
| **ZFS 上的「冷讀」其實是 page cache** | 一次讀到 22 GB/s 的量測其實是 ARC 快取。冷讀要用 `mincore()` 驗證 |
| **`posix_fadvise(DONTNEED)` 趕不走已 mmap 的頁** | 只有真實的記憶體壓力能回收 |
| **在 Linux 上把 `/dev/shm` 的 KV 層算兩次** | 同一行程映射兩次；一份 vLLM 的 DRAM 用量曾被高估為 47.6 GB，實際約 30 GB |

## 設定存在、讀取不存在

| 設定 | 問題 | 現況 |
|---|---|---|
| `HF_HUB_DISABLE_XET` 在設定檔裡設 | `huggingface_hub` 只在 import 時讀一次 | 下載模組直接改 hub 的常數 |
| Windows 上 transformers 的 Hub kernels | transformers 5.25 除非 `USE_HUB_KERNELS` 另有指定，否則載入每個模型都用 `use_kernels=True`，而 Hub 的 layer 會 import Triton，Windows 沒有（`No module named 'triton'`） | 設定模組在 Windows 且該變數未設時設成 `USE_HUB_KERNELS=NO`（v0.8.1）；Linux 維持預設 |
| `DEFAULT_MAX_NEW_TOKENS` | 沒有任何地方讀它 | 改成 `MAX_OUTPUT_TOKENS_CAP`，預設不設 |

## 相依版本不能順手升級

| 套件 | 版本 | 為什麼 |
|---|---|---|
| `deepspeed` | 0.19.2 | 0.19.3 起 LoRA 下凍結權重不釋放。見 [實測](../benchmarks/deepspeed-lora-16gb.md) |
| `transformers`、`trl` | 刻意不追新 | 新版改 layer 名稱，依名稱的解析會靜默失效 |
| CUDA 編譯工具鏈 | 同一個 CUDA minor 一起釘 | 只釘 `nvcc` 不夠：`cicc` 與 headers 來自另外兩個套件、沒有版本下界，組錯會得到 `ptxas fatal: Unsupported .version`。**只裝了驅動、沒有系統 CUDA toolkit 的機器**（大多數）才會中，而且是下載好幾 GB 之後才失敗 |

## 部署

| 坑 | 細節 |
|---|---|
| 代理的逾時要跟上後端 | 後端的生成逾時是 1800 秒，而串流時等第一個 byte 就是 prefill |
| 同一台機器上的反向代理會讓每個請求都變成本機 | 後端取 TCP 來源位址、從不讀 `X-Forwarded-For`，所以在 127.0.0.1 的 nginx 後面不用 key 就全開；驗證要在代理做。見 [放在反向代理後面](reverse-proxy.md) |
| SSE 必須關代理緩衝 | 否則訓練 log 不即時 |
| 沒有 `.env` 時 `.env.example` 就是設定 | 服務找 `.env`，找不到就讀 `.env.example` |

## 相關

- [從症狀反查](troubleshooting.md)
- [放在反向代理後面](reverse-proxy.md)
