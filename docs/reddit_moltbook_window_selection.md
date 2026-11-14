# Reddit 與 Moltbook 比較時間段選擇紀錄

紀錄日期：2026-06-04

## 目前狀態

- 本次分析使用本機現有 Moltbook artifacts，不再重新下載或重跑 Moltbook pipeline。
- 目前 Moltbook link prediction summary 位於 `data/processed/link_prediction_summary.json`。
- 原本 Reddit Reply artifacts 是 2008 全年 window，已先備份。
- 之後曾重跑 `2008-01-15` 至 `2008-03-20` 的短 window，也已在改跑完整月份前備份。
- 目前正式採用的是完整月份 window：`2008-03-01` 至 `2008-05-01`，也就是完整的 2008 年 3 月與 4 月。

## 備份

原本 Reddit Reply 2008 全年 artifacts 已備份至：

```text
data/backup/reddit_reply_20260604-002308/
```

其中包含：

- `reddit_reply/`：原本 `data/processed/reddit_reply/` 的完整備份。
- `comparison_metrics.csv`：重跑前的比較表備份。
- `reddit_rerun_stdout.log` / `reddit_rerun_stderr.log`：本次重跑 log。

`2008-01-15` 至 `2008-03-20` 的前一版短 window artifacts 已備份至：

```text
data/backup/reddit_reply_before_full_month_20260604-011449/
```

其中包含前一版 `reddit_reply/`、`comparison_metrics.csv`，以及本次完整月份重跑 log `reddit_full_month_rerun.log`。

## Link Prediction 比較原則

讓 Reddit 與 Moltbook 的數量接近是合理方法，但應該對齊「link prediction 實際使用的有效樣本數」，而不是只對齊 raw interaction events。

建議優先順序：

1. `test_new_edges` / `evaluation_rows`：最重要，直接影響測試集規模與評估穩定性。
2. `train_edges`：次重要，影響訓練圖的結構資訊量。
3. `candidate_count`：可作為候選空間大小參考。
4. raw interaction events：僅作背景參考，不應作為主要配對依據。

原因：Reddit 全年 raw events 看似可與 Moltbook 接近，但 link prediction 中的有效新邊與 evaluation rows 會明顯大於 Moltbook，導致比較不公平。

## 本次採用 Reddit Window

本次重跑使用完整月份：

```powershell
$env:SNA_REDDIT_REPLY_START="2008-03-01T00:00:00+00:00"
$env:SNA_REDDIT_REPLY_END="2008-05-01T00:00:00+00:00"
```

此 window 為 61 天，起點包含、終點排除，涵蓋完整的 2008 年 3 月與 4 月。

重跑後對齊結果：

| Dataset / Window | train_edges | test_new_edges | evaluation_rows |
|---|---:|---:|---:|
| Moltbook 本機目前 summary | 634,439 | 61,736 | 123,472 |
| Reddit 2008-03-01 至 2008-05-01 | 283,300 | 59,646 | 119,292 |

此選擇讓 `test_new_edges` 與 `evaluation_rows` 保持接近 Moltbook，且時間段是完整月份。與 Moltbook 的 `test_new_edges` 差 2,090 筆，約 3.4%；`evaluation_rows` 差 4,180 筆，約 3.4%。缺點是 Reddit 的 `train_edges` 較少。若改用較長 Reddit window 讓 `train_edges` 接近，`test_new_edges` 會明顯高於 Moltbook，因此目前以此 window 作為較合理的完整月份折衷。

## 社群偵測時間段

若社群偵測要和 link prediction 放在同一套 Moltbook vs Reddit 比較框架中，建議 Reddit 使用與 link prediction 相同的 window，且最好使用 training graph 做社群偵測，以避免 future edges 洩漏進網路結構。

若社群偵測只是描述 Moltbook 本身的整體社群結構，則不需要另外為 Moltbook 挑時間段；可以使用 aggregate `social_graph_train.csv`，並在報告中把它和 temporal link prediction control 分開說明。

## 本次 Reddit 重跑結果

`data/processed/reddit_reply/link_prediction_summary.json`：

```text
events_extracted: 479,245
train_events: 383,396
test_events: 95,849
train_edges: 283,300
test_new_edges: 59,646
candidate_count: 1,089,446
evaluation_rows: 119,292
```

`data/processed/reddit_reply/link_metrics.json`：

```text
roc_auc: 0.6645109511
precision_at_k: 1.0
recall_at_k: 0.0016765584
map: 0.7159634066
```
