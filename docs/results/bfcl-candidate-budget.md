# BFCL 閉環候選預算

**RQ3 · 論文 §4.3 · 任務成功與成本**

200 個 multi-turn 開發題，三個方法共用 128 工具池及封存的 Gemma 4 31B Instruct 生成設定。每題各臂重置後端，使用自身的互動歷史。確認成功以 200 個計畫題為分母，未結案另列。Gemma token 和請求時間涵蓋所有已記錄嘗試，包括重跑。累計請求時間描述這一批的模型呼叫，部署端到端延遲仍需受控量測。

| 方法 | 結案／計畫 | 確認成功／計畫 | Gemma 輸入 token | Gemma 累計請求 |
| --- | ---: | ---: | ---: | ---: |
| 全部 128 工具 | 195/200 | 156/200 | 47,266,604 | 8.75 小時 |
| BM25 top-10 | 198/200 | 36/200 | 4,363,085 | 10.15 小時 |
| BM25 top-30 ＋ LAYA → top-10 | 197/200 | 2/200 | 2,582,053 | 10.53 小時 |

全池與 BM25 top-10 的 193 個共同結案中，33 題皆成功、122 題僅全池成功、3 題僅 BM25 成功、35 題皆失敗，另有 7 題未配對。LAYA 逐工具重排另外累計約 3.88 小時。

三臂共同結案為 190 題，依表列順序各成功 154、36、2 題。本批模型識別以封存 manifest 的 `gemma-4-31B-it` 為準。 [模型識別](../../artifacts/bfcl-candidate-budget/manifest.json) · [近期閉環補充](bfcl-recent-graph.md)

```sh
python3 scripts/verify_results.py bfcl-candidate-budget
```

`episodes.jsonl` 每列對應一個計畫工作，成功欄在未結案時為空。每次請求的成本已按工作聚合。 [逐題狀態與成本](../../artifacts/bfcl-candidate-budget/episodes.jsonl) · [來源與雜湊](../../artifacts/bfcl-candidate-budget/manifest.json) · [128 工具閉環 runner](../../standalone/bfcl_expanded/gemma31b_full.py) · [閉環設定](../../configs/bfcl_expanded_pool.json)
