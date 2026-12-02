# ToolBench 初始檢索與重排

**RQ1 · 論文 §4.1 · 初始候選品質**

500 題開發題組（G1／G2／G3 各 200／200／100 題），共用 2,024 個 API。A0 用 BM25，A1 用 BGE-M3 exact cosine，A2 融合兩路各前 50 名（RRF，常數 60）。A3 MiniLM、A4 LAYA 和 A5 本機 Decider 均使用 A2 前 30 名，交付前十名。評分以整題參考 API 為準。

| 比較 | Recall@10 | 前十名找齊 |
| --- | ---: | ---: |
| A0 BM25 | 60.56% | 202/500 |
| A2 RRF | 70.63% | 251/500 |
| A5 Decider | 77.52% | 310/500 |

A2 前 30 名找齊 330/500 題，其中 310 題在 A5 前十名仍找齊。Recall@10 是每題找回比例的平均，All@10 是整題找齊的比例。此比較衡量排名，適用範圍為目前的開發題組與工具池。

```sh
python3 scripts/verify_results.py toolbench-retrieval
```

`queries.jsonl` 每列一題，包含分組、參考 API 數、A2 前 30 命中數和各方法原先計算的逐題分數。查證指令從這些資料重算整體聚合。重建原始排名需另外取得 ToolBench 資料與模型。 [逐題資料](../../artifacts/toolbench-retrieval/queries.jsonl) · [來源與雜湊](../../artifacts/toolbench-retrieval/manifest.json) · [基線 runner](../../standalone/strong_baseline/run.py) · [Decider runner](../../standalone/strong_baseline/decider_local.py) · [基線設定](../../configs/strong_baseline.json)
