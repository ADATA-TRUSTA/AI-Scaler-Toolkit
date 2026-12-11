---
title: API 總覽
summary: 後端 55 條路由的分組與用途；路由清單本身在 docs/usage.md，本頁補充各組的行為與限制。
updatedAt: 2026-12-11
---

# API 總覽

完整的路由清單與命令列範例在 [`docs/usage.md`](../../../docs/usage.md#api-路由)；
互動式文件在服務的 `/docs`（只在本機開得到）。本頁補充**各組的行為與限制**。

## 基本事實

| 事實 | 說明 |
|---|---|
| 位址 | 桌面程式：`http://127.0.0.1:8571`；從原始碼執行：`SERVICE_PORT`，預設 `8000` |
| 路徑前綴 | **沒有 `/api`**，全部掛在根路徑。經反向代理時的前綴由代理加上 |
| 誰能呼叫 | 本機全開；別台機器要 key，預設只有 `/v1/`。見 [遠端存取](remote-access.md) |
| 錯誤格式 | 見 [錯誤模型](errors.md) |

## 分組

| 組 | 路徑 | 說明 |
|---|---|---|
| 服務 | `/health`、`/` | `/health` 回報可用的引擎與是否能微調；是**唯一對網路全開**的路徑（沒有 key 時只回「它活著」） |
| 對話 | `/v1/chat/completions`、`/v1/models`、`/v1/models/{model}` | OpenAI 相容。見 [對話](chat.md) |
| 推論生命週期 | `/inference/load_model`、`unload_model`、`status`、`stop_generation`… | 一次一個模型 |
| sleep／wake | `/inference/sleep`、`/inference/wake` | 放掉 GPU 但不卸載（vLLM、Strata） |
| 磁碟 KV 層 | `/inference/kv_cache/disk`、`/cleanup` | vLLM 的 NVMe KV 用量與清理 |
| 記憶體估算 | `/inference/estimate_memory`、`/inference/estimate_memory/{model_name}`、`/gguf`、`/gguf/{check,recommend,sweep,plan}` | 見 [記憶體估算](../memory/estimation.md)。`{model_name}` 也接受已登錄的本機 GGUF，並依檔案估算 |
| 模型 | `/config/models`、`/download`、`/convert`… | 下載、刪除、轉 GGUF。`GET /config/models` 的每一筆以 `model_type` 標明它屬於哪一份清單 |
| 列舉與範例 | `/config/{quantization,offload}_types`、`/config/training_methods`、`/examples/*` | |
| 訓練 | `/training/*` | Linux。見 [微調總覽](../training/index.md) |
| 文件（RAG） | `/rag/docs`、`/rag/search` | |
| 系統 | `/system/resources`、`/system/llama-devices` | CPU、RAM、GPU、磁碟；`?mode=spec|usage`。見 [系統資源](#系統資源) |

`POST /inference/chat` 已廢棄，回 `410`；請改用 `/v1/chat/completions`。

## 推論生命週期

### 一次一個模型

| 情況 | `POST /inference/load_model` 回 |
|---|---|
| 同一個模型、設定相同 | `200 {"status": "already_loaded"}` |
| 同一個模型但任一設定不同 | **`409`**，`detail` 列出不同的設定；要先卸載 |
| 不同模型 | **`409`**，要先卸載 |
| 正在載入中 | `409` |
| 有模型正在卸載 | `409`；等卸載完成 |
| 這台不支援該引擎 | `501` 與原因 |
| 引擎無法執行的 `gpu_indexes`，或不存在的 `llama_server_device` | `400` 與原因（讀不到 llama-server 的裝置清單時為 `503`） |

> **所有設定都會比對**，不是只比一張短清單；例外是模型本身的識別、llama-server 的埠號（忙碌時會被換掉）
> 與衍生的 `llama_server_extra_arg_overrides`。改了其他任何欄位的重載會回 `409`，而不是 `already_loaded`；
> 先卸載再載入。

載入失敗時，`GET /inference/status` 回 `loaded: false` 與 `loading_error`（另有 `error_type`、`is_oom`），
**復原是手動的**：重新 `load_model`，或呼叫 `POST /inference/force_cleanup_gpu`。
`GET /inference/error_details` 回 worker 記錄的錯誤（含 `is_oom` 與 traceback）。

### 選擇 GPU

`gpu_indexes`（用在 `load_model` 與 `POST /training/start`）以 `GET /system/resources` 給每張 GPU 的 `index`
來指定卡，對每個引擎都一樣。省略時由引擎自己選；空陣列會被拒絕（`400`）。服務在 API 入口就判斷，
所以引擎跑不了的選擇會直接得到說明原因的 `400`，而不是載入到一半才失敗：

| 引擎 | `gpu_indexes` 可以是 |
|---|---|
| `transformers`、`vllm` | 同一家廠商的卡，也就是它們的 torch build 所驅動的那一家。vLLM 在沒給時把 `--tensor-parallel-size` 設成張數 |
| `llama_server` | 對應到它的 `--device` id。不能與 extra args 裡的 `--device` 並用 |
| `strata` | 一張卡 |

每個引擎都只用後端部署環境的卡（`TRUSTA_ACCEL`：`cuda` 是 NVIDIA、`xpu` 是 Intel）；另一家廠商的卡要等到那個環境。
設了 `gpu_indexes` 之後，`max_memory` 與 `device_map` 裡的 GPU 編號也是 `/system/resources` 的 index。
`GET /inference/status` 的 `gpu_devices` 每個載入所用的 GPU 一筆。

### sleep／wake

只有 `vllm`（載入時要開 `vllm_enable_sleep_mode`）與 `strata` 支援；其他引擎、以及沒有載入模型時，回 `409`。
差別在 KV：vLLM 丟掉，Strata 連對話一起保住。**Intel（SYCL）版的 Strata 引擎沒有 deep sleep**
（它的 `BUILD.json` 這樣寫），所以在它上面 sleep 也是 `409`；只有 CUDA 版會 sleep。

| 請求 | 回應 |
|---|---|
| `POST /inference/sleep {"mode": "wait"}` | 等進行中的生成結束再睡 |
| `POST /inference/sleep {"mode": "abort"}` | 立刻中止再睡 |
| 引擎那邊失敗 | `502` |
| 睡著時收到生成請求 | 自動喚醒；`vllm_auto_wake`／`strata_auto_wake` 關閉時回 `503` 與 `Retry-After: 1` |

**後端不會自己決定何時睡。** 由呼叫端協調（例如 agent 要讓 GPU 給影像生成時）。
wake 可能因為 GPU 記憶體被別人佔走而失敗（`502`），要從 `/inference/status` 重讀狀態。

卸載會先結束仍在進行的生成。Strata 在 sleep 之前會先把對話存檔，再釋放 GPU，所以睡著期間卸載仍保有那份存檔。

## 模型下載

| 行為 | 說明 |
|---|---|
| `POST /config/models/download` | 先到 Hub 檢查 id：格式不合法、或 Hub 明確回報不存在的 id（沒帶 token 的私有 repo 看起來也是這樣）會**立刻回 `400`**。否則回 `task_id` 並在背景下載。若檢查時連不上 Hub，任務仍會排入，失敗會顯示在任務裡 |
| label 已存在 | `409`，除非設了 `force_download`（帶 `filename` 的 GGUF 下載不做這項檢查） |
| GGUF repo 沒給 `filename` | **會下載全部量化版本**（可能好幾 GB） |
| `POST /config/models/download/{task_id}/cancel` | 任務先轉 `cancelling`，停下後轉 `cancelled`；不在執行中的任務回 `409` |
| 下載任務 | 只存在記憶體（已結束的只留最新 50 筆），**重啟後消失** |
| `DELETE /config/models/{label}` | 帶 `?delete_files=true`：回 `202`，背景刪檔；模型先進入 `deleting`，失敗時 `delete_failed`；重複刪同一個回 `409`。不帶的話只移除登錄項目，檔案保留 |

> 開著 `HF_XET_ENABLED` 時，Xet 的傳輸無法中途中斷，取消可能要等到目前的檔案下載完。

## RAG

`/rag/*` 管理文件與搜尋；`/v1/chat/completions` 另有 `use_rag`、`rag_top_k`、`rag_query`、`rag_include_sources` 欄位。
網頁介面目前沒有 RAG 的操作畫面。
`/rag/*` 除非設了 `SERVICE_REMOTE_ACCESS=all`，否則不對別台機器開放；但 `use_rag` 會是繞過它的路，所以來自別台機器的請求會被關掉 `use_rag`（請求照常執行，當成一般推論），而不是被拒絕。

## 系統資源

`GET /system/resources` 接受 `mode`（`spec` 或 `usage`；其他值回 `400`）、`disk_path`、`calc_size` 與 `scope`。

| 參數 | 行為 |
|---|---|
| `mode=spec` | 硬體規格。**作業系統回報的每張 GPU 都會列出**，且各自標明目前環境的哪些引擎能載入它（`engines`）、其他引擎為什麼不行（`engine_issues`）、它的廠商需要哪個環境（`native_accel`）、對應的 llama-server 裝置（`llama_device`、`llama_backend`），以及能不能拿來微調（`fine_tuning`、`fine_tuning_issue`）。`gpu.environment`、`gpu.default_gpu_indexes`、`gpu.selection_rules` 提供 GPU 選擇介面需要的其餘資訊。環境在這裡是唯讀的：它由後端部署的地方決定 |
| `mode=usage` | 目前的負載與已用記憶體 |
| `scope=system`（預設） | 整台機器 |
| `scope=process` | 搭配 `mode=usage`：只算**這個服務與它的子行程**（引擎伺服器、推論 worker、訓練啟動器）持有的 DRAM 與 GPU 記憶體。回應的 key 相同；`process_source` 說明是依 `cgroup` 還是 `process_tree` 計算，並多一個 `disk.app`：服務自己的資料佔的空間（已登錄的模型、offload 層、執行期檔案、它的行程樹開著的檔案）。`scope` 不是 `system` 或 `process`：`400` |
| `calc_size=true` | 走訪 `disk_path`；作業系統的系統目錄會被拒絕（`400`） |

`GET /system/llama-devices` 列出 llama-server 提供給 `--device` 的裝置（`CUDA0`、`Vulkan1`），
也就是 `llama_server_device` 接受的值。它們**不是** `/system/resources` 的 index：Vulkan build 會把看得到的每張 adapter
都編號，NVIDIA 的也算。它會啟動執行檔來詢問，所以執行檔找不到或起不來時，結果寫在回應內容（`available: false`），
而不是 HTTP 錯誤；`?binary=` 可以詢問另一個 build。

## 相關

- [對話](chat.md)
- [錯誤模型](errors.md)
- [遠端存取與信任邊界](remote-access.md)
- [服務架構](../architecture.md)
