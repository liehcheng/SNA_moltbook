# Usage Guide

[Back to the portfolio overview](../README.md)

## Install

Use Python 3.12. Run these commands from the repository root in PowerShell:

```powershell
conda create -n ml-env python=3.12
conda activate ml-env
python -m pip install -r requirements.txt
```

## Download data

```powershell
conda run -n ml-env python download_dataset.py
```

The standard CSV files are written under `data/raw/`. The pipeline also checks
the legacy `data/` root as a compatibility fallback, so older local snapshots
still load.

For temporal link prediction, build interaction events from the `posts_full`
subset. This subset is nested and can fail with normal Arrow conversion, so the
project streams it and writes only the event table needed for modeling:

```powershell
$env:DOWNLOAD_POSTS_FULL="1"
conda run -n ml-env python download_dataset.py
Remove-Item Env:DOWNLOAD_POSTS_FULL
```

## Run the pipeline

```powershell
conda run -n ml-env python -m src.pipeline.run
```

Pipeline dataset modes:

```powershell
# Moltbook only (default)
$env:SNA_DATASET="moltbook"
conda run -n ml-env python -m src.pipeline.run

# Reddit Reply comparison dataset only (March–April 2008 by default)
$env:SNA_DATASET="reddit"
$env:SNA_BUILD_REDDIT="1"
conda run -n ml-env python -m src.pipeline.run

# Moltbook + Reddit + comparison_metrics.csv (also downloads Reddit if needed)
$env:SNA_DATASET="all"
$env:SNA_BUILD_REDDIT="1"
conda run -n ml-env python -m src.pipeline.run
Remove-Item Env:SNA_DATASET, Env:SNA_BUILD_REDDIT
```

## Run the dashboard

```powershell
conda run -n ml-env streamlit run app.py
```

## Run the tests

```powershell
conda run -n ml-env python -m pytest -q tests
```

The tests use small synthetic fixtures and do not require dataset downloads.

## Project layout

- `src/pipeline/` - modular pipeline code
- `scripts/` - standalone analysis and figure generation scripts
- `tests/` - pytest suite
- `docs/` - supporting methodology and module documentation
- `data/raw/` - downloaded source data
- `data/processed/` - prepared pipeline artifacts used by the dashboard and notebooks
- `data/reddit_reply/` - local Reddit Reply archive and extracted raw files
- `data/reports/` - locally generated charts and text reports

See [data/README.md](../data/README.md) for inputs and generated files.

## Link Prediction

The pipeline includes a temporal link prediction module that predicts future social connections based on past interactions.

Strict temporal link prediction uses `data/processed/interaction_events.csv`,
which is extracted from `posts_full` comments and replies. The aggregate
`social_graph_train.csv` and `reply_graph_train.csv` files are still used for
descriptive SNA, but they do not contain edge timestamps and are not used for
the temporal train/test split.

### Artifacts

Located in `data/processed/`:
- `edges_train.csv`: Training set edges (past).
- `edges_test.csv`: Test set edges (future).
- `link_scores.csv`: All predicted link scores.
- `link_metrics.json`: Performance metrics (ROC AUC, Precision@K, etc.).
- `top_k_predictions.csv`: Top-K most likely new connections.
- `interaction_events.csv`: Timestamped commenter/replier interactions from `posts_full`.
- `link_prediction_summary.json`: Cutoff, split sizes, cold-start drops, candidate counts, and model status.
- `baseline_metrics.csv`: Heuristic baseline and XGBoost metric comparison.
- `feature_importance.csv`: XGBoost feature importances when model training is available.
- `community_summary.csv`: Primary Leiden community size, edge balance, density, PageRank, and representative node.
- `community_metrics.json`: Primary method, seed, resolution, modularity, coverage, performance, largest community, and singleton count.
- `community_method_metrics.csv`: Louvain, Leiden, and Label Propagation method comparison.
- `community_assignments.csv`: Node-level community labels for each detection method.
- `community_stability.csv`: Louvain and Leiden multi-seed ARI/NMI stability metrics.
- `top_community_nodes.csv`: Top PageRank nodes within each primary Leiden community.
- `small_world_metrics.json`: Small-world metrics and course-model comparisons against Erdos-Renyi, Barabasi-Albert, and Watts-Strogatz graphs.

### Pipeline Configuration

You can skip the expensive XGBoost training step by setting an environment variable:

```powershell
$env:SNA_SKIP_XGB="1"
conda run -n ml-env python -m src.pipeline.run
```

Negative sampling uses the original 1:1 random non-edge setting by default. To
run the stricter 3:1 mixed hard-negative setting, set:

```powershell
$env:SNA_NEGATIVE_RATIO="3"
$env:SNA_HARD_NEGATIVE_FRACTION="0.5"
conda run -n ml-env python -m src.pipeline.run
```

### Dashboard

The **Link Prediction** tab displays model performance metrics and allows exploring the top predicted links using a **Top-K slider**.

## Community Detection

The aggregate Moltbook social graph is used for descriptive community detection.
This is separate from temporal link prediction: `social_graph_train.csv`
describes the overall social structure, while link prediction uses timestamped
interaction events and a temporal train/test split.

The pipeline now runs three weighted community detection methods:

- **Leiden** is the primary reported method. It is designed to improve on
  Louvain by avoiding poorly connected communities and is commonly used for
  large network analysis.
- **Louvain** is retained as the modularity-optimization baseline.
- **Label Propagation** is included as a fast stochastic reference method.

Leiden requires `igraph` and `leidenalg`, both listed in `requirements.txt`.
The dashboard's **Community Detection** tab shows the primary Leiden result,
method comparison metrics, a method selector for community distributions and
top PageRank nodes, and multi-seed stability metrics for Louvain and Leiden.

## Optional Analysis Modules

Advanced report-support modules are disabled by default and can be generated
without changing the core pipeline outputs:

```powershell
$env:SNA_EXTRA_MODULES="all"
conda run -n ml-env python -m src.pipeline.run
```

Use a comma-separated list to run only selected modules, for example:

```powershell
$env:SNA_EXTRA_MODULES="advanced_link_prediction,community_quality"
```

Artifacts are written under `data/processed/modules/` and displayed in the
dashboard's **Advanced Modules** tab when present. See
[Optional analysis modules](optional_analysis_modules.md) for module-specific outputs and scalability
controls.

These artifacts are report-support diagnostics. The primary temporal link
prediction result remains the core `link_metrics.json` / `baseline_metrics.csv`
output shown in the dashboard's **Link Prediction** tab.

When `SNA_DATASET=all`, module outputs are grouped by dataset:

- `data/processed/modules/moltbook/<module_name>/`
- `data/processed/modules/reddit_reply/<module_name>/`

Moltbook can run all four modules. Reddit Reply runs only the comparable
`advanced_link_prediction` and `community_quality` modules; influence
maximization and generative model comparison remain Moltbook-only.

## Small-World Analysis

The Moltbook aggregate social graph can be tested for small-world structure with:

```powershell
conda run -n ml-env python -B scripts\analyze_small_world.py --samples 512 --clustering-samples 4096
```

The script writes `data/processed/small_world_metrics.json`. It treats the
aggregate social graph as an undirected, unweighted graph, evaluates metrics on
the largest connected component, estimates path length from sampled BFS sources,
and compares Moltbook with course network models: an Erdos-Renyi random graph,
a Barabasi-Albert preferential attachment graph, and a Watts-Strogatz
small-world graph.

Current results support the small-world property when compared with the random
graph model: Moltbook has much higher clustering while keeping short sampled
average path lengths. The preferential attachment and Watts-Strogatz models are
included as course-model references for interpreting hub formation and
high-clustering short-path structure.

## Reddit Reply Comparison Dataset

The project can run the temporal Reddit Reply network as a comparison dataset. This
dataset is a user-to-user reply network: an edge `(i, j, t)` means user `i`
commented on user `j`'s post or comment at time `t`. By default, the pipeline
uses the full-month 2008-03-01 through 2008-05-01 window because its
`test_new_edges` and `evaluation_rows` are close to Moltbook.
See [how the comparison window was selected](reddit_moltbook_window_selection.md).

Reddit Reply artifacts are written under `data/processed/reddit_reply/` and use
the same schema as Moltbook link prediction artifacts. When Moltbook and Reddit
Reply artifacts are both available, the pipeline writes
`data/processed/comparison_metrics.csv` for dashboard and notebook comparisons.
The Reddit Reply branch also aggregates the selected reply window into an
undirected weighted graph and runs the same Leiden, Louvain, and Label
Propagation community detection workflow under `data/processed/reddit_reply/`.
When both datasets have community artifacts, the pipeline writes
`data/processed/community_comparison_metrics.csv` with method-level community
metrics for Moltbook and Reddit Reply.

If automatic Google Drive download fails, download the archive from the
[dataset page](https://www.cs.cornell.edu/~arb/data/temporal-reddit-reply/) and place it at:

```text
data/reddit_reply/temporal-reddit-reply.tar.gz
```

Default Reddit Reply window:

```powershell
$env:SNA_REDDIT_REPLY_START="2008-03-01T00:00:00+00:00"
$env:SNA_REDDIT_REPLY_END="2008-05-01T00:00:00+00:00"
```

The window is half-open: `SNA_REDDIT_REPLY_START` is included and
`SNA_REDDIT_REPLY_END` is excluded. You can customize the UTC time window with
the same variables. If you prefer a relative window, set
`SNA_REDDIT_REPLY_START` and `SNA_REDDIT_REPLY_DAYS`:

```powershell
$env:SNA_REDDIT_REPLY_START="2008-03-01"
$env:SNA_REDDIT_REPLY_DAYS="61"
```

## Data and References

The primary source is [takschdube/moltbook-dataset](https://huggingface.co/datasets/takschdube/moltbook-dataset)
(CC BY 4.0). The comparison dataset is Austin R. Benson's
[temporal-reddit-reply](https://www.cs.cornell.edu/~arb/data/temporal-reddit-reply/).
Download the datasets from their original sources; they are not bundled here.
The Moltbook dataset license applies to the dataset.

The Reddit source page requests citations to Liu, Benson, and Charikar (2019), *Sampling Methods for Counting Temporal Motifs*, Hessel, Tan, and Lee (2016), *Science, AskScience, and BadScience: On the Coexistence of Highly Related Communities*, and Jason Baumgartner's Pushshift data source. [Reddit Reply dataset](https://www.cs.cornell.edu/~arb/data/temporal-reddit-reply/)
