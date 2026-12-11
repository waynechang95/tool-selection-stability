# 模型與後端接法

以下指令從 repo 根目錄執行，示例使用 Python 3.12。若只想核對論文數字或跑 mock，可直接用離線入口。BFCL 閉環的工具執行與判分在本機使用 BFCL checkout，模型服務僅負責根據提示詞生成呼叫。合成閉環的工具執行則由本 repo 的確定性沙盒處理。 [離線入口與資料需求](reproduction.md) · [BFCL 後端實作](../standalone/bfcl_expanded/core.py#L255)

| 實驗階段 | 模型或服務 | 設定入口 |
| --- | --- | --- |
| ToolBench A0、A2 | 本機 BM25、RRF | A0 不需要模型。A2 讀取 A0／A1 的排名。 |
| ToolBench A1 | Ollama `bge-m3:latest` | `dense.base_url`，預設 `http://127.0.0.1:11434` |
| ToolBench A3、BFCL B3 | MiniLM 交叉編碼重排 | `reranker.local_path` |
| ToolBench A4、BFCL B4R | LAYA 本機權重 | 固定英文 checkpoint；runner 直接載入權重。 |
| 合成閉環 | LAYA HTTP 服務 | suite 的 `service_url`、`expected_device` 和 `model_manifest` |
| ToolBench A5 | 本機 Decider | `--base-url`、`--model`，預設連到 `127.0.0.1:8087` |
| BFCL 128 工具閉環 | Gemma 4 31B via llama.cpp | `--base-url`、`--context`、`--bfcl`，預設連到 `127.0.0.1:8081/v1` |

## LAYA 本機權重與 HTTP 服務

論文 runner 使用 `convaiinnovations/laya` 的英文 checkpoint，revision 為 `7b928d828b7b0e022f929d9bd2e44165aa270148`。準備指定 revision 的設定，再用同一份設定下載和預檢：

```sh
LAYA_PYTHON="$(command -v python3.12)" bash standalone/laya/setup.sh
mkdir -p results/model-setup

python3.12 - <<'PY'
import json
from pathlib import Path

config = json.loads(Path("standalone/laya/configs/default.json").read_text())
config["model"]["revision"] = "7b928d828b7b0e022f929d9bd2e44165aa270148"
Path("results/model-setup/laya-pinned.json").write_text(json.dumps(config, indent=2) + "\n")
PY

bash standalone/laya/run.sh download --config results/model-setup/laya-pinned.json
bash standalone/laya/run.sh smoke --config results/model-setup/laya-pinned.json --device cpu
```

`smoke` 檢查 `choice`、`noul` 和 `score` 回應。ToolBench A4、BFCL B4R 和隨附的 harness suite 會查找歷史 manifest 檔名 `c517d8f70fb63a87.json`。指定 SHA 下載會另外產生 `4a11d0af2633e5c3.json`。在新環境可建立相容的連結，並核對舊檔名實際指向哪個 revision：

```sh
laya_models=standalone/laya/models
legacy_manifest="$laya_models/c517d8f70fb63a87.json"
if [ ! -e "$legacy_manifest" ] && [ ! -L "$legacy_manifest" ]; then
  ln -s 4a11d0af2633e5c3.json "$legacy_manifest"
fi

python3.12 - <<'PY'
import json
from pathlib import Path

manifest = json.loads(Path("standalone/laya/models/c517d8f70fb63a87.json").read_text())
expected = "7b928d828b7b0e022f929d9bd2e44165aa270148"
if manifest["resolved_revision"] != expected or not Path(manifest["path"]).is_dir():
    raise SystemExit("LAYA manifest has the wrong revision or a missing model path.")
print("Pinned LAYA manifest verified.")
PY
```

若既有 manifest 版本不符，先保存該 manifest，再將歷史檔名指到已驗證的 pinned manifest。ToolBench A4 與 BFCL B4R 完成權重設定即可。合成閉環還要在另一個終端啟動 HTTP 服務：

```sh
standalone/laya/.venv/bin/python standalone/laya/serve.py \
  --config results/model-setup/laya-pinned.json --device mps --port 8000
```

服務僅綁定 localhost，回應使用 `model: "english"`，端點是 `GET /health` 和 `POST /v1/systemone`。以下使用隨附的 smoke suite，預期裝置為 `mps`。若在 CPU 或 CUDA 啟動，複製一份 suite 到同一個 `suites/` 目錄，將 `expected_device` 改為實際裝置。若改了埠，也對應修改 `service_url`。

```sh
bash standalone/harness/setup.sh
curl -fsS http://127.0.0.1:8000/health
standalone/harness/.venv/bin/python standalone/harness/cli.py preflight \
  --suite standalone/harness/suites/laya_smoke.json
standalone/harness/.venv/bin/python standalone/harness/cli.py run \
  --suite standalone/harness/suites/laya_smoke.json
```

`preflight` 會輸出服務健康狀態、模型快照和計畫執行數。HTTP 請求使用 `model`、`state` 與 `questions`，工具選擇會讀取對應 question 的 `answers.*.probabilities`。 [完整 LAYA 請求範例](../standalone/laya/README.md#本機-http-服務) · [LangGraph 設定](../standalone/harness/suites/laya_smoke.json)

## ToolBench 的檢索與重排

### BGE-M3 和 MiniLM

先在另一個終端啟動 Ollama（已由桌面程式啟動時可沿用），再下載與檢查 embedding 模型：

```sh
ollama serve
```

```sh
ollama pull bge-m3:latest
curl -fsS http://127.0.0.1:11434/api/tags
curl -fsS http://127.0.0.1:11434/api/embed \
  -H 'Content-Type: application/json' \
  -d '{"model":"bge-m3:latest","input":["Find a weather forecast."],"truncate":false}' \
  | python3.12 -c 'import json,sys; vectors=json.load(sys.stdin)["embeddings"]; assert len(vectors)==1 and len(vectors[0])==1024; print("Embedding dimensions:", len(vectors[0]))'
```

A1 需要 `/api/tags`、`/api/version`、`/api/show` 及 `/api/embed`。即使 tag 相同，runner 仍會核對設定檔中的 digest。若下載到另一個 digest，重現原結果要先取得相符版本。 [Ollama CLI](https://docs.ollama.com/cli) · [Ollama embedding 介面](https://docs.ollama.com/api/embed) · [ToolBench 設定](../configs/strong_baseline.json)

MiniLM 使用 `cross-encoder/ms-marco-MiniLM-L6-v2`，預設 CPU、FP64、輸入上限 512 tokens。使用已安裝的 Hugging Face `hf` CLI 下載指定 snapshot：

```sh
hf download cross-encoder/ms-marco-MiniLM-L6-v2 \
  --revision ce0834f22110de6d9222af7a7a03628121708969 \
  --local-dir models/minilm-ce0834f
```

A1 的 runner 預檢也會載入 ToolBench 語料和 Python 依賴。若資料位置不同，可複製設定並修改 `source` 和 `dense.base_url`，以 `BASELINE_CONFIG` 指定該副本。預檢通過時會印出 `Ollama bge-m3:latest embedding preflight passed`。 [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) · [ToolBench 執行入口](reproduction.md#模型重跑)

```sh
BASELINE_OUTPUT=results/toolbench-review bash baseline_run.sh preflight
```

### 本機 Decider

使用支援原生 Decisions 的 llama.cpp build 和 Decider V1.3 權重。先確認 `/v1/models` 公告的 ID，然後用 `check` 送一筆 `POST /v1/systemone` 驗證二元 `choice`。現有本機 client 使用無認證 HTTP，適合綁在 loopback。若手邊沒有原實驗的 GGUF，先確認待用 GGUF 由相同模型轉出，並記下轉換版本、量化和檔案雜湊。 [Decider 原始權重](https://huggingface.co/perplexity-ai/pplx-decider-v1.3) · [llama.cpp System One 介面](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md#post-v1systemone-typesafe-compatible-system-one-api) · [Decider 預檢實作](../standalone/strong_baseline/decider_local.py#L48)

```sh
llama-server --model "/path/to/decider-v1.3.gguf" \
  --alias pplx-decider-v1.3 --host 127.0.0.1 --port 8087
```

```sh
python3.12 -m standalone.strong_baseline.decider_local check \
  --base-url http://127.0.0.1:8087 --model pplx-decider-v1.3 \
  --baseline results/strong_baseline_bge_m3 \
  --source ../ToolBench/data/test_instruction --per-group 1 \
  --output results/decider-local-review
```

`check` 需要原始 ToolBench 標籤及基線的 `manifest.json`、`queries.json`、`documents.json`、`A2.jsonl` 與 `A4.jsonl`。看到 `Native choice verified` 後，沿用相同旗標把階段改成 `a5`，會對 G1／G2／G3 各一題的 30 個候選評分，共 90 組。該次小試的設定和正式全量重跑分別使用不同輸出目錄。 [A5 逐題輸入與驗證規則](../standalone/strong_baseline/decider_local.py#L99)

## BFCL 閉環與 Gemma

128 工具閉環的封存設定標記為 Gemma 4 31B Instruct GGUF Q4_K_M，模型 ID 是 `unsloth/gemma-4-31B-it-GGUF:Q4_K_M`，context 為 32,768 tokens，保留最多 2,048 個輸出 tokens。可從 Unsloth 取得對應的 GGUF。歷史設定沒有固定 GGUF revision，重跑時應記錄實際檔案的 revision 或 SHA-256，以及 llama.cpp 版本。 [Gemma GGUF 來源](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF)

用相符的檔案與支援該模型的 llama.cpp build 啟動：

```sh
llama-server --model "/path/to/gemma-4-31b-it-q4_k_m.gguf" \
  --alias 'unsloth/gemma-4-31B-it-GGUF:Q4_K_M' \
  --host 127.0.0.1 --port 8081 --ctx-size 32768 --parallel 1
```

另開終端執行預檢。先備妥指定的 BFCL checkout 與依賴，並完成上方的 LAYA checkpoint 設定：

```sh
python3.12 -m standalone.bfcl_expanded.gemma31b_full check \
  --bfcl ../Agent/gorilla/berkeley-function-call-leaderboard \
  --base-url http://127.0.0.1:8081/v1 --context 32768 \
  --output results/bfcl-31b-review
```

`check` 核對 `GET /v1/models` 的精確模型 ID，透過 `POST /apply-template` 與 `POST /tokenize` 計算實際輸入長度，再用 `POST /v1/chat/completions` 檢查能否產生如 `[MathAPI__add(a=2, b=3)]` 的 literal calls 與結束訊號。它也檢查代表性 128 工具提示能放進 context，並完成 LAYA 重排預檢。通過後，沿用相同旗標把階段從 `check` 改為 `run` 才會執行完整批次。 [llama.cpp Server 說明](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) · [BFCL 模型設定](../configs/bfcl_expanded_pool.json) · [128 工具預檢](../standalone/bfcl_expanded/gemma31b_full.py#L90)

近期 BFCL 批次另有 E4B、逐候選 Decider 與 8K Choice。引用時應跟隨各批次所記模型與請求介面，並保留各自的 parser、context 與結案分母。 [近期 BFCL 批次](results/bfcl-recent-graph.md)

## 遠端 API 與金鑰

### 使用遠端 Gemma 服務

將上方 BFCL 指令的 `--base-url` 改成服務的 HTTPS URL，例如 `https://model.example.org/v1`。供應方要同時提供上一節的四個端點、相符的 tokenizer／chat template，以及 runner 預期的模型 ID。已驗證的 deployment 可以用同一 runner。只有 `/v1/chat/completions` 的供應方需要另外接上計數與回應適配，並重新驗證工具呼叫格式。 [BFCL 服務 client](../standalone/bfcl_expanded/run.py#L112)

若服務需要 Bearer token，runner 會讀取 `BFCL_GEMMA_API_KEY`。如果是自己管的 llama.cpp 服務，可在伺服器端配置 `LLAMA_API_KEY`，並在 client 使用同一把金鑰。模型 ID 仍以實驗設定和服務公告為準。 [llama.cpp 認證設定](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md#server-specific-params) · [本 repo 環境變數範例](../.env.example)

### 使用 OpenRouter Decisions 做 A5 小試

repo 有獨立的三題 pilot，使用 OpenRouter 上的 `perplexity/pplx-decider-v1.3:free` 和 `POST /api/alpha/decisions`。它需要與本機 A5 相同的基線工件及 ToolBench 標籤。先執行 `check` 核對本機輸入與 manifest。該階段不發 API 請求。之後有意執行遠端評分時，匯入 `OPENROUTER_API_KEY`，沿用旗標把 `check` 改成 `run`，最多評分 90 組。供應方模型可用性與限額以執行當下為準。 [OpenRouter 模型與 API](https://openrouter.ai/perplexity/pplx-decider-v1.3:free) · [OpenRouter 認證](https://openrouter.ai/docs/api/reference/authentication) · [pilot 實作](../standalone/strong_baseline/decider.py#L242)

```sh
python3.12 -m standalone.strong_baseline.decider check \
  --baseline results/strong_baseline_bge_m3 \
  --source ../ToolBench/data/test_instruction \
  --output results/decider-api-pilot
```

### 設定與使用建議

這些 runner 直接讀取環境變數。可以從密碼管理器注入金鑰，或在 repo 根目錄建立本機 `.env`，填入需要的變數後，於啟動 runner 的同一個 shell 匯入：

```sh
cp -n .env.example .env
chmod 600 .env
# 在本機編輯 .env，填入此次使用的金鑰
set -a
. ./.env
set +a
```

- **先預檢，再送小批次。** 核對端點、模型 ID、回應格式和用量欄位。遠端端點使用 HTTPS，為試跑使用單獨金鑰和可用的支出上限。遇到限流時依供應方回覆等待。 [OpenRouter 限額說明](https://openrouter.ai/docs/api/reference/limits)
- **先確認會送出哪些內容。** 遠端打分會送查詢與工具文件，閉環生成還可能包含歷史與工具回應。使用允許交由供應方處理的資料。共享前查核 raw request／response 及日誌，金鑰只放在本機環境。
- **部署改動另開輸出目錄。** 記下模型版本、量化、服務端版本、context 和 tokenizer。若更換模型、供應方或回應格式，將結果標為新的實驗批次，以便保留可比較的論文結果。
