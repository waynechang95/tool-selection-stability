# 合成工作流與呼叫慣性

**RQ4 · 論文 §4.4 · 狀態表示與必要切換**

三個獨立工作流各採三種候選排列。每種狀態表示比較無慣性、固定加分 0.10／0.20／0.35 及原始機率差門檻 0.05／0.15／0.25，至多執行六步。每組九次執行含同一工作流的重複觀測。

| 自然語言表示 | 成功／執行 | 平均步數 |
| --- | ---: | ---: |
| 無慣性 | 7/9 | 4.00 |
| 機率差門檻 0.05 | 7/9 | 4.56 |
| 固定加分 0.35 | 1/9 | 5.89 |

較強的沿用偏好在這三個工作流中會拖延必要切換。另有九個固定狀態的診斷，單次選擇若縮短剩餘最短完成距離即計命中。原始 JSON、加已完成動作的 JSON 與自然語言表示分別命中 39/72、42/72、54/72。模板在同三個工作流上挑選與測試，結果屬描述性比較。

```sh
python3 scripts/verify_results.py synthetic-inertia
```

重算輸出含各策略成功數、步數、切換率及無進展呼叫數。 [閉環逐次執行](../../artifacts/synthetic-inertia/episodes.jsonl) · [固定狀態決策](../../artifacts/synthetic-inertia/fixed-state-decisions.jsonl) · [來源與雜湊](../../artifacts/synthetic-inertia/manifest.json) · [慣性與沙盒](../../standalone/laya/experiment.py) · [閉環 harness](../../standalone/harness/worker.py)
