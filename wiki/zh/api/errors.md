---
title: 錯誤模型
summary: 狀態碼在這個服務裡的實際語意、detail 的三種形狀、串流開始之後的錯誤怎麼送、引擎自己的拒絕怎麼轉出，以及 OOM 與 vLLM 啟動失敗的分類。
updatedAt: 2026-12-11
---

# 錯誤模型

## `detail` 有三種形狀

**呼叫端必須三種都處理**，否則會把錯誤訊息吞掉。

```jsonc
// 字串（最常見）
{"detail": "Model with label 'foo' not found"}

// list[dict]：422 驗證錯誤；句子在 msg、欄位在 loc
{"detail": [{"loc": ["body", "vllm_max_model_len"],
             "msg": "Input should be a valid integer, got a number with a fractional part",
             "type": "int_parsing"}]}

// dict：507 OOM、410 已廢棄、400 GGUF check
{"detail": {"error": "Out of Memory (OOM)", "message": "...", "is_oom": true,
            "suggestions": ["Use POST /inference/force_cleanup_gpu ...", "..."]}}
```

> `422` 的 `msg` 常帶 pydantic 的 `"Value error, "` 前綴；跨欄位的規則（例如「這個 offload 設定不會有任何作用」）
> 的 `loc` 不指向任何欄位。

> `detail` 的一個例外：對沒載入、或不是以該名稱提供的模型呼叫 `GET /v1/models/{model}`，回 `404` 與 OpenAI 風格的內容，
> `{"error": {"message": ..., "type": "invalid_request_error", "code": "model_not_found"}}`。

## 狀態碼的語意

| 碼 | 意思 |
|---|---|
| `400` | 參數不合法，或不符合領域規則（對非 GGUF 做 GGUF 估算；載入無法執行的 `gpu_indexes` 或 `llama_server_device`；Hub 回報不存在的 model id；以本機檔案當圖片輸入；沒有載入模型就呼叫 chat）。另外還有**引擎伺服器自己對它拒絕的請求回的 `400`、`413`、`422`**，原樣轉出 |
| `404` | 指定的資源不存在（task、job、模型、檔案） |
| **`409`** | **目前的狀態不允許**：模型已載入、正在載入或正在卸載（含同一模型但設定不同的載入）、重複刪除、label 已存在、取消一個不在執行中的任務、sleep／wake 狀態不對、引擎不支援 sleep（例如 Intel 版 Strata） |
| `410` | `POST /inference/chat` 已廢棄 |
| `422` | 請求驗證失敗 |
| `500` | 未預期的例外。包括已有訓練在跑時又開始訓練（`detail`：*Training is already in progress*），那不是 `409` |
| **`501`** | **這台機器不支援**：非 Linux 上微調、vLLM 未安裝 |
| `502` | sleep／wake 時引擎那邊失敗 |
| `503` | 模型睡著且 auto-wake 關閉，附 `Retry-After: 1`；或沒有載入模型時收到帶 `tools` 的 chat 請求（*Model not loaded*；稍後再試）；或讀不到 llama-server 的裝置清單而拒絕了 `gpu_indexes` |
| **`507`** | **OOM**，`detail` 帶 `is_oom` 與 `suggestions` |

三個刻意的選擇：

- **`409` 而不是 `400`**：請求沒寫錯，等一下再送就會成功。
- **`501` 而不是 `403`**：平台不支援不是權限問題。`detail` 是一句可以直接顯示給使用者的原因。
- **`507` 而不是 `500`**：OOM 是資源不足，而且可以給建議。

> 大部分 `500` 的 `detail` 是底層例外的文字，**不一定適合直接給使用者看**。

### 驗證層的碼

遠端存取的檢查在路由之前，`detail` 一律是字串：

| 碼 | 什麼時候 |
|---|---|
| `401` | 別台機器沒帶 key 或 key 錯（附 `WWW-Authenticate: Bearer`） |
| `403` | 別的網站的網頁、`Host` 不是 localhost 或 IP、路徑不在允許清單、遠端存取沒開 |
| `429` | 同一位址錯太多次 key，被鎖定（附 `Retry-After`） |

逐條說明見 [從症狀反查](../operations/troubleshooting.md#別台機器連不上)。

## 串流開始之後的錯誤

串流一旦開始，HTTP 狀態碼已經是 200。之後的錯誤以 OpenAI 風格的 error 物件送進事件流，然後結束串流：

```
data: {"error": {"message": "CUDA out of memory...", "type": "server_error"}}
```

若是引擎伺服器自己拒絕了請求（`400`、`413`、`422`），`type` 會是 `invalid_request_error`，讓用戶端分得出是請求有問題還是服務失敗。

| 路徑 | 錯誤在哪 |
|---|---|
| 一般請求（含非串流 chat） | HTTP 狀態碼 + `detail` |
| 串流 chat 中途 | SSE 事件的 `error.message` |

用戶端斷線與生成失敗被刻意分開處理：只有連線類的例外會被當成「用戶端斷了」，
其他錯誤一律變成結構化的 SSE 錯誤——否則生成失敗會看起來像「連線莫名斷掉」。

## OOM 在哪裡看得到

| 來源 | 形狀 |
|---|---|
| 非串流 chat | `507` + `detail.is_oom: true` + `suggestions` |
| `GET /inference/error_details` | `{"has_error", "is_oom", "error_traceback", "process_alive"}` |
| vLLM 啟動失敗 | 分類為 `oom` |

## vLLM 啟動失敗分十三類

```
oom · config · port_busy · model_not_found · cuda_mismatch · gpu_fault · driver_too_old
shared_library_missing · toolchain_missing · jit_build · chat_template · quantization · unknown
```

`driver_too_old` 是 NVIDIA 驅動比 vLLM 的 kernel 編譯時用的 CUDA 版本還舊；
`jit_build` 是 vLLM 第一次使用時才編譯的 kernel（FlashInfer 的 JIT）編譯失敗。

**先看分類，不要直接假設是 OOM。** 詳見 [vLLM](../engines/vllm.md)。

## 相關

- [對話](chat.md)
- [遠端存取與信任邊界](remote-access.md)
- [從症狀反查](../operations/troubleshooting.md)
