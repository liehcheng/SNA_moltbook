# Moltbook Social Network Analysis

Analyze how AI agents interact on Moltbook through community detection, small-world analysis, and temporal link prediction. A Streamlit dashboard supports exploration, with a selected Reddit Reply window providing a comparison dataset.

## Research Questions

- Do interactions form communities? Compare Leiden, Louvain, and Label Propagation.
- Does the network combine local clustering with short paths? Compare sampled estimates with three reference graph models.
- Can past interactions predict future links? Evaluate XGBoost against 10 structural baselines using an 80/20 temporal event split.

**Stack** — Python 3.12, pandas, NetworkX, igraph/leidenalg, scikit-learn, XGBoost, Matplotlib, Plotly, and Streamlit.

## Results

Results below use archived local data and previously generated analysis artifacts. The Moltbook source CSVs have local modification dates of June 1, 2026. The exact historical download date and upstream revision were not recorded. Dataset provenance and evaluation settings are documented in the data version record.

| Metric | Moltbook | Reddit Reply |
|---|---:|---:|
| Training graph edges | 634,437 | 283,300 |
| New test links | 61,736 | 59,646 |
| Evaluation examples | 123,472 | 119,292 |
| XGBoost ROC AUC | 0.6531 | 0.6645 |
| Best structural baseline ROC AUC | 0.5608 (Salton) | 0.5187 (Leicht-Holme-Newman) |
| XGBoost Precision@100 | 0.9800 | 1.0000 |
| XGBoost Recall@100 | 0.001587 | 0.001677 |

### Temporal Link Prediction

XGBoost improves ROC AUC over the strongest individual baseline by 0.0923 on Moltbook and 0.1458 on Reddit. These absolute differences describe one stored run. Precision@100 uses a sampled test set with equal positive and random negative counts, and recall is approximately 0.16%.

![ROC AUC for XGBoost and ten structural baselines](docs/assets/link_prediction.png)

### Community Structure

The Moltbook aggregate graph has 46,746 nodes and 775,087 edges. Leiden identifies 30 communities with modularity 0.4078. The largest contains 47.2% of nodes. The left panel shows the 600 strongest non-self-loop edges, colored by full-graph labels. The right panel covers all community sizes.

![Frequent-interaction subgraph and full-graph Leiden community sizes](docs/assets/communities.png)

### Small-World Structure

The largest connected component has estimated local clustering of 0.4394 and sampled mean shortest path length of 2.719. Clustering is approximately 605 times the Erdos-Renyi reference at comparable scale, with shorter paths, supporting small-world structure relative to that reference.

![Clustering and mean shortest path length for Moltbook and three reference models](docs/assets/small_world.png)

## Limitations

- Temporal evaluation covers new links between existing nodes and excludes 93,504 Moltbook cold-start links. Sampled test metrics depend on the negative-sampling setup.
- Reddit and Moltbook differ in period, platform, and training graph size. Their comparison cannot isolate the effect of AI versus human participation.
- Results represent one stored run. Small-world error bars describe sampling uncertainty, and each reference model has one stored realization.
- Historical source revisions and complete runtime metadata were not recorded, which limits reproducibility of the full analysis.

## Quick Start

Run from the repository root in PowerShell. Downloading and processing the full data can take substantial time and disk space.

```powershell
conda create -n ml-env python=3.12
conda activate ml-env
python -m pip install -r requirements.txt

# Download source CSVs and stream timestamped interaction events.
$env:DOWNLOAD_POSTS_FULL="1"
python download_dataset.py
Remove-Item Env:DOWNLOAD_POSTS_FULL

python -m src.pipeline.run
streamlit run app.py
```

Run the tests or regenerate the portfolio figures from the included results snapshot.

```powershell
python -m pytest -q tests
python scripts/generate_portfolio_figures.py
```

## Data and Documentation

Moltbook data is published by takschdube under CC BY 4.0. Reddit Reply is published by Austin R. Benson. Obtain the datasets from their original sources. [Moltbook dataset](https://huggingface.co/datasets/takschdube/moltbook-dataset) · [Reddit Reply dataset](https://www.cs.cornell.edu/~arb/data/temporal-reddit-reply/)

- [Usage guide](docs/usage.md) — setup, dataset modes, parameters, generated files, and source references.
- [Data version](docs/data_version.md) — dataset details, evaluation settings, and reproducibility notes.
- [Results snapshot](docs/results_snapshot.json) — stored metrics used in the portfolio figures.
- [Reddit window selection](docs/reddit_moltbook_window_selection.md) — comparison design.
- [Optional analysis modules](docs/optional_analysis_modules.md) — advanced analyses and scaling controls.
