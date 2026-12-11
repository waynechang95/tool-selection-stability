# 核對與重現

所有指令從 repo 根目錄執行。各主實驗的條件、分母及判讀範圍見 [README 結果索引](../README.md#論文結果與證據)。

## 先離線核對

需要 Python 3.10 或更新版本，使用標準函式庫即可。

```sh
python3 scripts/verify_results.py
```

指令要求每個實際讀取的工件都有雜湊，並將重算統計和已封存的摘要對照論文大綱及批次報表所列的參考值。整數以精確值比較，比例容許 0.005 個百分點的顯示誤差。 [參考值與各組來源](../artifacts/expected-results.json)只核對單組時，可將結果頁的英文檔名（不含副檔名）傳給指令，例如 `python3 scripts/verify_results.py bfcl-graph-fixed-state`。這個入口使用保存的逐題結果與精簡成本，不載入模型。各 manifest 的 `source_sha256` 是歷史輸入的雜湊，可在取得原始批次後驗證；`artifact_sha256` 則對應本 repo 內提供的工件。

可另跑一個無模型服務的選擇示例。

```sh
python3 scripts/run_laya_pipeline.py --dataset synthetic --backend mock --limit 2 --output results/mock-smoke.json
```

這會產生 JSON 軌跡和 TSV 摘要。RQ4 實驗的環境事實與閉環驗證由獨立沙盒執行，入口見下方。

## 模型重跑

完整重跑需要外部資料、模型及歷史輸入。先依 [模型與後端接法](model-backends.md) 準備指定 checkpoint、啟動服務並執行預檢。以下 CLI 可用 `--help` 查看旗標。請以全新輸出目錄跑各階段，既有 runner 會依 manifest 判斷能否續跑。

| 實驗 | 入口 | 另外需要 |
| --- | --- | --- |
| ToolBench A0–A4 | `bash baseline_run.sh resume` | 原始 ToolBench `G1/G2/G3_instruction.json`、Ollama BGE-M3、指定 MiniLM snapshot、LAYA checkpoint 和本機 ML 依賴。以 `BASELINE_CONFIG` 指定調整過的設定副本，以 `BASELINE_PYTHON` 指向裝有套件的 Python。 |
| ToolBench A5 | `python3 -m standalone.strong_baseline.decider_local a5 --baseline <A0–A4 輸出> --source <ToolBench 指令資料夾> --output <A5 輸出>` | 原始 ToolBench 標籤、已生成的 A0–A4 產物，以及本機 llama.cpp Decider。服務端點與模型識別可用 `--base-url`、`--model` 指定。 |
| BFCL 公開圖 | `python3 scripts/build_bfcl_schema_graph.py --docs <BFCL 的 multi_turn_func_doc> --output data/tool_graphs/bfcl_public_schema_v1` | 八份公開函式文件的相同版本。建圖不讀任務、答案和歷史 Neo4j 工件。 |
| BFCL 固定狀態 | `python3 -m standalone.bfcl_expanded.graph_fixed_state --bfcl <BFCL checkout>`，接著執行 `python3 -m standalone.bfcl_expanded.graph_rank_gate` | 外部 BFCL checkout、公開圖、`results/bfcl_b1_graph_baseline_20261122/` 的凍結 B1 快照，以及其 manifest 指定的原始 B1 批次。原始快照需從研究紀錄取得。 |
| BFCL 128 池閉環 | `python3 -m standalone.bfcl_expanded.gemma31b_full check --bfcl <BFCL checkout> --output <閉環輸出>`。預檢通過後，在同一目錄以 `run` 階段執行。 | BFCL 後端及 checker、Gemma 4 31B 的 llama.cpp 服務，及指定的 LAYA checkpoint。服務端點用 `--base-url` 指定。 |
| 合成工作流 | [LAYA 服務](../standalone/laya/README.md) · [LangGraph 閉環](../standalone/harness/README.md) | LAYA 服務與 LangGraph 專用 Python 環境。兩種閉環狀態表示分別使用 `laya_pilot.json` 與 `laya_narrative_development.json`。固定狀態診斷使用 `standalone/harness/diagnostics.py`。 |

模型位置依各機器設定。預設的 MiniLM 相對路徑是 `models/minilm-ce0834f`，並在 [ToolBench 設定](../configs/strong_baseline.json) 和 [BFCL 設定](../configs/bfcl_expanded_pool.json) 保留各自的模型識別與版本。LAYA 下載和 checkpoint 路徑見其 README。完整重跑仍受模型部署、硬體、套件、資料版本和未保存的歷史細節影響，成本以原始環境紀錄解讀。

12/06、12/09 與 12/11 的精簡工件可直接離線核對。完整重播需取得原研究工作區的對應 runner、批次檔案及 BFCL 資料。各工件 manifest 的歷史路徑用於定位與核對來源。 [近期圖比較](results/bfcl-recent-graph.md) · [序列先導](results/bfcl-history-sequence.md)

## 程式與資料位置

- `src/tool_stability/` 提供共用慣性方法、評估程式與 mock 選擇流程。
- `standalone/` 保留論文實際使用的 runner 及其相互依賴。
- `scripts/` 提供離線查證、資料整理、建圖與啟動工具。
- `configs/` 記錄候選預算、模型識別、資料入口及需依機器調整的路徑。
- `artifacts/` 保存主結果、合成基準與近期補充結果的精簡工件。後續新跑的產物寫到 `results/`。

外部來源為 [ToolBench](https://github.com/OpenBMB/ToolBench)、[BFCL](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard) 及對應的模型供應方。外部資料、模型與完整請求紀錄由各來源個別取得，重新分發前請核對其適用授權及使用條件。
