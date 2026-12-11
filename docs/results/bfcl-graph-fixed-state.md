# BFCL 固定狀態與圖替換

**RQ2 · 論文 §4.2 · 補回、擠出與閉環成敗**

固定狀態比較使用相同參考歷史、工具池、BM25 排名與候選數 K=10。共 1,334 個回合起點，其中 32 池有 597 個可評回合，64 池有 731 個。空參考集合不納入計分。補回與擠出按回合累計參考工具數；All@10 先對每題的可評回合取平均，再跨題平均。

| 圖替換規則 | 32 池補回／擠出 | 64 池補回／擠出 |
| --- | ---: | ---: |
| 最多三個 | 4／10 | 6／14 |
| 一個、無原排名門檻 | 3／5 | 4／8 |
| 一個、原排名第 11–15 | 3／4 | 4／3 |

保守規則的 All@10 在 32 池從 66.18% 變成 65.96%，在 64 池從 60.44% 變成 60.79%。另有 12 題與 40 題開發閉環比較，兩臂各成功 3 題與 6 題，兩組均未觀察到成敗翻轉。12 題診斷刻意納入先前替換影響參考覆蓋的案例，40 題依後端組合與回合長短抽樣。

公開圖以八份 BFCL 函式文件構建，128 個節點、33 條有向邊。欄位語意與型別相容提供候選線索，實際呼叫還要符合當步參數與任務需求。較早從答案抽取的共現與序列圖屬於歷史探索，本頁的 graph-on 比較使用公開 schema 圖。 [建圖程式](../../scripts/build_bfcl_schema_graph.py) · [建圖來源、規則與雜湊](../../artifacts/bfcl-graph-fixed-state/manifest.json)

```sh
python3 scripts/verify_results.py bfcl-graph-fixed-state
```

12/06 的 128 工具池 Decider 比較與 12/09 的閉環結果見 [近期圖比較](bfcl-recent-graph.md)。

固定狀態工件包含每回合的參考工具與各策略交付的十個工具。閉環工件採各診斷批次最終配對結果。 [逐回合資料](../../artifacts/bfcl-graph-fixed-state/states.jsonl) · [12 題配對](../../artifacts/bfcl-graph-fixed-state/closed-loop-12.jsonl) · [40 題配對](../../artifacts/bfcl-graph-fixed-state/closed-loop-40.jsonl) · [回合重播](../../standalone/bfcl_expanded/graph_fixed_state.py) · [替換規則](../../standalone/bfcl_expanded/graph_rank_gate.py)
