# Data Version and Reproducibility

The portfolio uses archived local datasets and previously generated analysis artifacts. This documentation was assembled on December 9, 2026. That date identifies the documentation review. The source CSVs and analysis artifacts predate it.

| Date field | Available evidence |
|---|---|
| Moltbook source CSV modification dates | June 1, 2026, from local filesystem metadata |
| Original download date and upstream revision | Unrecorded |
| Original analysis execution dates | Unrecorded. Displayed metric artifacts have local modification dates in June 2026 |
| Documentation review date | December 9, 2026 |

Portfolio metrics refer to these archived artifacts. Downloading current upstream data may change row counts and results.

## Source Identification

Moltbook data comes from `takschdube/moltbook-dataset`, which declares CC BY 4.0. The Reddit comparison uses Austin R. Benson's `temporal-reddit-reply`. Source links and references are provided in the README.

Historical downloads did not record the Hugging Face revision, actual download time, complete execution environment, or original Reddit archive version. Unknown provenance fields in the manifest are represented as `null` where available. Local Moltbook CSV modification times fall on June 1, 2026. These timestamps provide filesystem traces rather than verified download dates.

`data_manifest.json` identifies seven source CSVs, two interaction event tables, and the analysis artifacts used in the portfolio. Entries include SHA-256, file size, UTC modification time, and CSV row counts and columns where applicable. Use these identities to check local files against the snapshot. Obtain source data from the original providers.

| Moltbook CSV | Local data rows |
|---|---:|
| posts_train.csv | 390,762 |
| social_graph_train.csv | 785,344 |
| agents_train.csv | 53,441 |
| submolts_train.csv | 31,950 |
| reply_graph_train.csv | 75,071 |
| submolt_stats_train.csv | 4,778 |
| activity_timeline_train.csv | 126 |

Rows were counted with a CSV parser, excluding the header. Moltbook contains 3,130,488 interaction events and Reddit contains 479,245. After pipeline normalization, the Moltbook aggregate graph contains 46,746 nodes and 775,087 edges. Raw edge-table rows and normalized graph edges have different definitions.

## Temporal Split and Evaluation Settings

### Observed Event Period

The stored Moltbook interaction event table spans January 28 through June 1, 2026 in UTC. Its earliest timestamp is `2026-01-28T01:18:36.923113+00:00`, and its latest is `2026-06-01T05:15:11.894000+00:00`. This period describes the extracted events in the local table.

Activity is concentrated near the beginning of that period. Of the 3,130,488 events, 2,618,297 (83.6%) occur before `2026-02-08T00:00:00+00:00`, covering events through the end of February 7 UTC.

| Moltbook partition | First event (UTC) | Last event (UTC) | Elapsed time |
|---|---|---|---:|
| Training, first 80% of events | 2026-01-28 01:18:36.923113 | 2026-02-07 13:48:59.518497 | 10.5 days |
| Test, remaining 20% of events | 2026-02-07 13:48:59.564093 | 2026-06-01 05:15:11.894000 | 113.6 days |

Elapsed times are measured between each partition's first and last event. The 80/20 split balances event counts across unequal observation durations. The test period extends into a longer, less active portion of the record, so interpretation should account for temporal concentration and possible changes in activity over time.

### Evaluation Sample Sizes

| Setting | Moltbook | Reddit Reply |
|---|---:|---:|
| Training events | 2,504,390 | 383,396 |
| Test events | 626,098 | 95,849 |
| Training graph edges | 634,437 | 283,300 |
| New test links | 61,736 | 59,646 |
| Excluded cold-start new links | 93,504 | 7,430 |
| Evaluation examples | 123,472 | 119,292 |
| Scored candidates | 1,774,601 | 1,089,446 |

- Events are sorted by time, with the first 80% used for training and the remaining 20% for testing. The recorded cutoff is the first test event timestamp, `2026-02-07T13:48:59.564093+00:00` for Moltbook and `2008-04-19T02:17:04+00:00` for Reddit.
- The split is based on event count. Identical timestamps can occur on both sides of the split.
- Test positives are future links absent from the training graph whose endpoints both occur in that graph.
- Stored summaries record a negative-to-positive ratio of 1:1 and a hard-negative fraction of 0. Precision and recall use K=100, consistent with the current pipeline.
- The prediction candidate list and sampled evaluation set have different scopes. Precision@100 describes the sampled evaluation ranking.
- The current model and sampling code defaults to seed 42, with seed+1 for test negatives. Historical summaries do not independently record seeds or candidate limits, so current defaults cannot establish every historical runtime setting.
- The Reddit window is `[2008-03-01T00:00:00+00:00, 2008-05-01T00:00:00+00:00)`.

The implementation defines `map` as the mean precision at positive-example positions across the complete evaluation ranking. Portfolio artifacts retain the MAP field name and use this global-ranking definition.

## Community and Small-World Settings

Community analysis uses the aggregate graph, with Leiden as the primary method, seed 42, and resolution 1.0. Small-world analysis treats the graph as undirected and unweighted. It uses the largest connected component of 46,714 nodes, 4,096 clustering samples, 512 BFS sources, and seed 42.

The community figure selects the 600 strongest non-self-loop edges from the raw edge table, producing 398 displayed nodes. Colors use full-graph Leiden labels and nodes use integer display identifiers. Selection favors frequent interactions. Spatial distances come from the layout algorithm. The right panel covers all 30 full-graph community sizes.

Each small-world reference model has one stored realization. Standard errors describe node or BFS sampling uncertainty and do not capture variability across repeated model realizations. A degree-preserving null model was not evaluated.

## Reproduce the Figures

`results_snapshot.json` contains stored metrics, baseline comparisons, community sizes, and the displayed subgraph's node positions, community labels, and edges. Its SHA-256 is included in the manifest.

```powershell
conda run -n ml-env python scripts/generate_portfolio_figures.py
```

This command regenerates all three figures from the repository snapshot. Reproducing the complete analysis requires the source CSVs and event tables identified in the manifest, together with the historical execution environment. Commit `86e4124c0f6454ae7dac901b681cb628e0ed926a` is a reference for the organized release code. The actual code revision used to generate historical artifacts was not recorded.

For future runs, record the source revision, download time in UTC, environment versions, actual runtime parameters, and code commit in a new manifest so each result has an identifiable version.
