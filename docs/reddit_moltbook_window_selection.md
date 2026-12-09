# Reddit and Moltbook Comparison Window Selection

Recorded on June 4, 2026.

> This page preserves the historical window-selection record. Local artifacts checked on December 9, 2026 contain 634,437 Moltbook training edges, compared with 634,439 in the historical table below. Current portfolio values and source identities are documented in the [data version record](data_version.md) and [results snapshot](results_snapshot.json).

## Status at the Time of Selection

- The analysis reused existing local Moltbook artifacts, including `data/processed/link_prediction_summary.json`.
- The original Reddit Reply analysis covered the full year of 2008 and was backed up.
- An intermediate run used January 15 through March 20, 2008. Its artifacts were backed up before switching to complete months.
- The selected window covers March and April 2008, starting on March 1 and ending on May 1.

## Local Backups

The original full-year Reddit artifacts were backed up under the following directory.

```text
data/backup/reddit_reply_20260604-002308/
```

It contains the original `reddit_reply/` artifacts, `comparison_metrics.csv`, and rerun logs `reddit_rerun_stdout.log` and `reddit_rerun_stderr.log`.

The intermediate January 15 to March 20 window was backed up under the following directory.

```text
data/backup/reddit_reply_before_full_month_20260604-011449/
```

It contains the preceding `reddit_reply/` artifacts, `comparison_metrics.csv`, and `reddit_full_month_rerun.log`. Backup locations refer to the local development workspace.

## Comparison Criteria

Window selection prioritized effective temporal link prediction sample sizes in the following order.

1. `test_new_edges` and `evaluation_rows`, which determine evaluation-set size.
2. `train_edges`, which affects the structural information available to the model.
3. `candidate_count`, which describes the prediction candidate space.
4. Raw interaction event count, used as background context.

A full-year Reddit window could have a similar raw event count while producing substantially more new test links and evaluation examples. Matching evaluation sizes addresses that difference, although other dataset differences remain.

## Selected Window

```powershell
$env:SNA_REDDIT_REPLY_START="2008-03-01T00:00:00+00:00"
$env:SNA_REDDIT_REPLY_END="2008-05-01T00:00:00+00:00"
```

The interval is 61 days, includes its start, and excludes its end. It covers the complete months of March and April 2008.

| Dataset / window | train_edges | test_new_edges | evaluation_rows |
|---|---:|---:|---:|
| Moltbook historical local summary | 634,439 | 61,736 | 123,472 |
| Reddit, March 1 to May 1, 2008 | 283,300 | 59,646 | 119,292 |

The selected Reddit window differs from Moltbook by 2,090 new test links and 4,180 evaluation examples, approximately 3.4% in each case. Reddit has fewer training edges. A longer window would bring training size closer while increasing the new test-link count. The selected interval balances evaluation size with an interpretable complete-month window.

## Community Detection Scope

For community detection used as a feature in temporal prediction, a shared time window and training-only graph help avoid using future edges. Descriptive community analysis can summarize a selected window's aggregate structure, provided its temporal scope is stated.

The current Moltbook descriptive analysis uses aggregate `social_graph_train.csv`. The current Reddit pipeline builds a descriptive aggregate graph from the selected reply window. These descriptive results have their own scope alongside the temporal link prediction evaluation.

## Recorded Reddit Results

The historical summary from `data/processed/reddit_reply/link_prediction_summary.json` reported the following values.

```text
events_extracted: 479,245
train_events: 383,396
test_events: 95,849
train_edges: 283,300
test_new_edges: 59,646
candidate_count: 1,089,446
evaluation_rows: 119,292
```

The historical `data/processed/reddit_reply/link_metrics.json` contained these metrics.

```text
roc_auc: 0.6645109511
precision_at_k: 1.0
recall_at_k: 0.0016765584
map: 0.7159634066
```
