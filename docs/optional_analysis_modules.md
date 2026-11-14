# Optional Analysis Modules

This project keeps advanced SNA extensions modular so they can be generated as
artifacts first and selectively promoted into the final report later.

## Running modules

Optional modules are disabled by default:

```powershell
$env:SNA_EXTRA_MODULES="none"
conda run -n ml-env python -m src.pipeline.run
```

Run every optional module:

```powershell
$env:SNA_EXTRA_MODULES="all"
conda run -n ml-env python -m src.pipeline.run
```

Run selected modules:

```powershell
$env:SNA_EXTRA_MODULES="advanced_link_prediction,community_quality"
conda run -n ml-env python -m src.pipeline.run
```

Resume only optional modules from existing core artifacts:

```powershell
$env:SNA_ONLY_OPTIONAL_MODULES="1"
$env:SNA_EXTRA_MODULES="community_quality,influence_maximization,generative_models"
conda run -n ml-env python -m src.pipeline.run
```

Artifacts are written under:

```text
data/processed/modules/<dataset_name>/<module_name>/
```

Each module writes `summary.json`, `metrics.csv`, and module-specific CSVs.
For `SNA_DATASET=all`, Moltbook artifacts use `moltbook` and Reddit Reply
artifacts use `reddit_reply` as the dataset folder.
By default, a module with an existing `summary.json` whose status is `ready`
is skipped during resume. Set `SNA_FORCE_MODULES=1` to recompute existing
module artifacts.

## Module guide

| Module | Dataset scope | Main artifacts | Report use |
|---|---|---|---|
| `advanced_link_prediction` | Moltbook and Reddit Reply | `feature_importance.csv`, `ablation_metrics.csv` | Use only as diagnostic evidence; do not replace the core temporal link prediction results unless an advanced trained model clearly improves over the core XGBoost/baselines. |
| `influence_maximization` | Moltbook only | `seed_sets.csv`, `baseline_seed_comparison.csv` | Use to discuss which agents would be good diffusion seeds under Independent Cascade or Linear Threshold assumptions. |
| `community_quality` | Moltbook and Reddit Reply | `community_quality.csv`, `resolution_sweep.csv` | Use to explain whether detected communities are well separated, bridge-heavy, or sensitive to resolution. |
| `generative_models` | Moltbook only | `model_comparison.csv`, `degree_distribution_comparison.csv` | Use to compare Moltbook against ER, Barabasi-Albert, Watts-Strogatz, and degree-preserving null models. |

## Scalability controls

The modules use approximate, capped analysis by default.

| Environment variable | Default | Purpose |
|---|---:|---|
| `SNA_ONLY_OPTIONAL_MODULES` | `0` | Skip core graph, community, and link-prediction recomputation; run optional modules from existing artifacts. |
| `SNA_FORCE_MODULES` | `0` | Recompute optional modules even when a ready `summary.json` already exists. |
| `SNA_ADVANCED_LP_FAST` | `1` | Skip structural baseline recomputation and expensive truncated Katz path scoring inside the optional advanced module. Set `0` for full structural + advanced comparison. |
| `SNA_ADVANCED_LP_MAX_TRAIN_POSITIVES` | `50000` | Maximum positive training edges scored by advanced link prediction. Matching negatives are sampled after this cap. |
| `SNA_ADVANCED_LP_MAX_TEST_POSITIVES` | `20000` | Maximum positive test edges scored by advanced link prediction. Matching negatives are sampled after this cap. |
| `SNA_INFLUENCE_FAST` | `1` | Run greedy seed selection only for Independent Cascade; Linear Threshold remains in baseline comparison. Set `0` for full greedy IC + LT. |
| `SNA_INFLUENCE_NODE_CAP` | `2000` | Degree-ranked subgraph size for influence analysis. |
| `SNA_INFLUENCE_CANDIDATE_POOL` | `40` | Candidate seeds considered by greedy influence search. |
| `SNA_INFLUENCE_SEED_COUNT` | `5` | Number of selected influence seeds. |
| `SNA_INFLUENCE_SIMULATIONS` | `5` | Monte Carlo simulations per seed set. |
| `SNA_COMMUNITY_RESOLUTIONS` | `0.5,0.75,1.0,1.25,1.5` | Leiden/Louvain resolution sweep values. |
| `SNA_GENERATIVE_NODE_CAP` | `5000` | Degree-ranked subgraph size for generated-model comparisons. |
| `SNA_GENERATIVE_PATH_SAMPLES` | `32` | BFS sources for sampled path length. |
| `SNA_GENERATIVE_SWAPS` | `10000` | Maximum double-edge swaps for the degree-preserving graph. |

## Reporting recommendations

- Treat these modules as optional evidence, not replacements for the core
  small-world, temporal link prediction, community detection, and Reddit
  comparison sections.
- Prefer including a module in the report only if it changes the interpretation
  or explains a core result more clearly.
- For temporal/link-prediction interpretation, keep the core temporal link
  prediction artifacts (`link_metrics.json`, `baseline_metrics.csv`,
  `feature_importance.csv`) as the primary report source. Treat
  `advanced_link_prediction` as an optional ablation/diagnostic module; a low
  capped heuristic score is a negative result, not a replacement for the core
  XGBoost result.
- For influence maximization, describe the cascade assumptions clearly; seed
  quality depends on the Independent Cascade / Linear Threshold model rather
  than observed real diffusion.
