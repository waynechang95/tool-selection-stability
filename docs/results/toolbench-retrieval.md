# ToolBench 初始檢索與重排

**RQ1 · 論文 §4.1 · 初始候選品質**

500 題開發題組（G1／G2／G3 各 200／200／100 題），共用 2,024 個 API。A0 用 BM25，A1 用 BGE-M3 exact cosine，A2 融合兩路各前 50 名（RRF，常數 60）。A3 MiniLM、A4 LAYA 和 A5 本機 Decider 均使用 A2 前 30 名。A6 以本機 Decider 評分整個工具池。各組交付前十名，以整題參考 API 評分。

| 比較 | Recall@10 | nDCG@10 | 前十名找齊 |
| --- | ---: | ---: | ---: |
| A0 BM25 | 60.56% | 54.79% | 202/500 |
| A1 BGE-M3 | 66.34% | 57.92% | 222/500 |
| A2 RRF | 70.63% | 62.46% | 251/500 |
| A3 MiniLM | 63.93% | 54.86% | 202/500 |
| A4 LAYA | 67.35% | 52.30% | 233/500 |
| A5 Decider top-30 | 77.52% | 70.74% | 310/500 |
| A6 Decider 全池 | 79.61% | 69.65% | 322/500 |

A2 前 30 名找齊 330/500 題，其中 310 題在 A5 前十名仍找齊。A6 相對 A5 的 Recall@10 提高 2.09 個百分點、找齊題數淨增 12 題，nDCG@10 下降 1.09 個百分點。A6 已完成 500/500 題配對，更新了大綱 §4.1 的早期進度快照。本節衡量排名，適用範圍為目前的開發題組與工具池。

| Decider 評分範圍 | 評分筆數 | 輸入 token 合計 |
| --- | ---: | ---: |
| A5 top-30 | 15,000 | 3,313,078 |
| A6 全池 | 1,012,000 | 199,464,480 |

A6 封存成本包含共享的 A5 評分，依全池完整評分工作量計。 [封存模型用量](../../artifacts/toolbench-retrieval/full-pool-cost.json)

```sh
python3 scripts/verify_results.py toolbench-retrieval
```

`rankings.jsonl` 保存每題的參考工具、A2 top-30 與 A5／A6 top-10。工具 ID 在同一題內一致匿名，供逐題比較。查證程式從這些排名重算 A2、A5、A6 指標，其餘方法從封存逐題分數重算整體聚合。 [逐題排名](../../artifacts/toolbench-retrieval/rankings.jsonl) · [逐題分數](../../artifacts/toolbench-retrieval/queries.jsonl) · [來源與雜湊](../../artifacts/toolbench-retrieval/manifest.json) · [A6 runner](../../standalone/strong_baseline/a6_full.py)
