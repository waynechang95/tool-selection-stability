# 獨立 Laya Pipeline

本目錄可獨立複製與執行，不匯入 `src/tool_stability/`，也不修改既有 pipeline。它提供地端模型安裝、下載、三種決策型別驗證，以及具有確定性 observation 的多步沙盒實驗。

## 快速開始

從 repository 根目錄執行：

```bash
# 1. 建立獨立環境，安裝 laya==0.4.26 與其依賴
bash standalone/laya/setup.sh

# 2. 下載設定指定的 checkpoint，保存實際 commit SHA
bash standalone/laya/run.sh download

# 3. 驗證真實模型的 choice、noul、score 回應格式
bash standalone/laya/run.sh smoke --device cpu

# 4. 執行 3 個任務 × none/fixed/margin 三組比較
bash standalone/laya/run.sh run --device cpu
```

首次安裝與下載需要網路、套件來源及 Hugging Face 存取。`smoke`／`run` 只載入已下載的本地 checkpoint，開啟 Hugging Face／Transformers offline 模式；無法載入時直接失敗，沒有 mock fallback。

建議 Python 3.12；setup 優先使用可用的 `python3.12`。可明確指定 interpreter：

```bash
LAYA_PYTHON=/path/to/python3.12 bash standalone/laya/setup.sh
bash standalone/laya/run.sh doctor
bash standalone/laya/run.sh run --device mps --limit 1
```

`doctor` 顯示版本與裝置可用性。MPS 需要 PyTorch 支援；NVIDIA 主機可用 `--device cuda`。要求的裝置不可用時停止，不自動改用 CPU。CUDA 套件版本需依主機驅動與 PyTorch 安裝指引選擇。

## 本機 HTTP 服務

安裝與 download 完成後，可將同一份英文權重常駐於 localhost：

```bash
standalone/laya/.venv/bin/python standalone/laya/serve.py --device mps --port 8000
curl http://127.0.0.1:8000/health
```

沒有 MPS 時明確改用 `--device cpu`。服務只綁定 `127.0.0.1`，使用官方 HTTP app，關閉 Vega 與其他 checkpoint 註冊；請求指定 `model: "english"`。目前只支援英文 checkpoint，不提供中文能力保證。

```bash
curl http://127.0.0.1:8000/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{"model":"english","state":"I was charged twice. Please refund the duplicate.","questions":{"team":{"type":"choice","instructions":"Which team handles this request?","criteria":{"billing":"Payments and refunds","technical":"Software bugs"}}}}'
```

上方指令以前景模式啟動服務，按 Ctrl-C 停止。論文使用的固定 revision，以及如何讓 ToolBench、BFCL 和 LangGraph 找到同一份權重，見 [模型與後端接法](../../docs/model-backends.md#laya-本機權重與-http-服務)。

獨立實驗 CLI 仍直接載入權重，不會自動改走 HTTP；兩者可各自使用，但同時執行會多占一份模型記憶體。

## 設定與模型版本

預設設定是 `configs/default.json`。CLI 的 `--config` 路徑相對於呼叫時工作目錄；設定內的 `dataset` 路徑相對於本目錄，亦接受絕對路徑。

```bash
bash standalone/laya/run.sh download --config standalone/laya/configs/default.json
bash standalone/laya/run.sh run --config standalone/laya/configs/default.json \
  --output /tmp/laya-experiment-001
```

- `model.repo`：Hugging Face 模型 repository。
- `model.revision`：下載來源，預設 `main`；正式比較應改成完整 commit SHA。
- `model.subfolder`：預設 `null` 為英文 checkpoint；可指定 `multilingual` 或 `typed-decisions`，需重新 download。
- `model.device`／`seed`：裝置與 PyTorch seed；CLI 可覆寫裝置。
- `max_steps`：每次任務步數上限。
- `policies`：`none`、`fixed`、`margin`；每種最多一組。

`download` 先解析 revision，再以確定 SHA 下載模型、encoder 與 tokenizer。Manifest 位於 `models/`，依 repo／requested revision／subfolder 區分。再次 download 同一設定可能更新 `main` 指向；既有結果仍保存當時 SHA。套件完整解析版本保存於 `requirements.resolved.txt`，可在同平台新環境使用 `pip install -r requirements.resolved.txt` 重建。

## 沙盒與比較規則

`data/tasks.jsonl` 每行一個任務：`id`、`goal`、`initial`、`target`、`tools`。每個工具定義 `description`、`requires` 與 `adds`。

Executor 只更新記憶體中的事實集合，不執行 shell、不呼叫真實退款或其他外部 API。所有組別共用前置條件過濾，模型只從合法候選選擇。目標事實不送入模型；是否完成由 executor 判定，達標即停止。

已執行的工具仍可被選取，因此可測無進展重複；步數用盡則判定失敗。這是測流程與行為的小型 synthetic sandbox，尚非 BFCL／StableToolBench 或真實任務成功率證據。

- `none`：最高原始機率，平手按工具名稱排序。
- `fixed`：上一工具仍合法時，在其原始機率加 `strength`。
- `margin`：最佳工具與上一工具的原始機率差不超過 `margin` 時維持上一工具。

本實作的 margin 使用原始機率差，與既有 framework 的正規化 margin 定義不同；結果不可直接混算。未加入 graph、微調、模型停止閘門或語意 judge，以保持獨立初版的比較範圍清楚。

## 輸出與驗證

### 使用常駐服務執行成本 pilot

```bash
standalone/laya/.venv/bin/python standalone/laya/run_pilot.py
```

這個歷史 pilot 需要事先準備 `results/service/runtime.json` 才能呼叫既有服務。首次試跑合成閉環可從 [LangGraph smoke suite](../../docs/model-backends.md#laya-本機權重與-http-服務) 開始。歷史 pilot 預設執行 3 題 × 3 種候選順序 × 7 組設定，記錄逐步軌跡、模型回報 tokens、HTTP 延遲及每 0.5 秒的服務 RSS／CPU 取樣；每次建立新 `results/pilot_*` 目錄，包含 `metadata.json`、`warmup.json`、`trajectories.jsonl`、`resources.jsonl`、`cost.json` 與 `summary.json`。異常時保存已完成結果，三次請求／契約失敗即停止。


每次執行建立新目錄，拒絕覆寫既有結果。預設位於 `results/`：

- `metadata.json`：實際模型 SHA、裝置、版本、設定、資料雜湊、任務 ID 與完成／失敗狀態。
- `smoke.json`：三種問題與真實回應；通過代表介面契約有效，不代表語意準確率達標。
- `trajectories.jsonl`：每步狀態、候選、原始回應、調整分數、動作、observation 與推論耗時。
- `summary.json`／`summary.tsv`：成功率、步數、切換率、無進展呼叫、往返次數及推論 p50／p95。

實驗前 smoke 已暖機；推論耗時含 adapter 呼叫與解析，不含載入與 smoke。初版是單次執行，未提供統計信賴區間或校準評估。重複相同確定性任務不能當成獨立樣本。

不安裝模型也能執行流程測試：

```bash
python3 -m unittest discover -s standalone/laya/tests -v
bash -n standalone/laya/setup.sh standalone/laya/run.sh
```

測試替身只存在於測試內，CLI 沒有替身 backend。測試涵蓋完成驗證、observation、前置條件、重複失敗、慣性、資料設定與回應解析；真實權重仍須另外執行 smoke。

### 本次建置的驗證狀態

- 8 項獨立測試通過，包含 CLI 匯出、禁止覆寫與失敗狀態紀錄。
- Shell 語法檢查與 CLI help／doctor 通過。
- 2026-11-06：網路權限開放後成功安裝 `laya[serve]==0.4.26`；Python 3.12.11、torch 2.15.0、transformers 5.22.1，完整版本見 `requirements.resolved.txt`。
- 英文模型 revision：`7b928d828b7b0e022f929d9bd2e44165aa270148`。真實權重已在 MPS 載入，三種決策型別 smoke 通過。
- 完成 3 任務 × 3 policies 真實沙盒執行；各組成功率均為 0，表示流程已通但模型在這些任務上仍未完成目標，不能把介面成功當成決策品質。
- 已啟動 localhost HTTP 服務，`/health` 確認實際裝置 MPS、無 CPU fallback；`/v1/systemone` 真實請求成功回傳 billing 決策。
- 權重載入時官方 runtime 對 `choice:11+` temperature 發出修正警告，該項信心未校準。正式比較需保留警告並重新評估校準品質。

## 參考

- [官方 Laya 程式庫](https://github.com/NandhaKishorM/laya)
- [官方載入與推論實作](https://github.com/NandhaKishorM/laya/blob/main/laya/agent.py)
- [模型卡與已知限制](https://huggingface.co/convaiinnovations/laya)
