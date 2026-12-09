# Data Directory

Raw datasets and generated results are local files. The download and analysis
scripts create the required directories when run.

- `raw/` stores source CSVs from the [Moltbook dataset](https://huggingface.co/datasets/takschdube/moltbook-dataset) (CC BY 4.0).
- `processed/` stores pipeline outputs used by the dashboard and notebooks.
- `reddit_reply/` stores the [Reddit Reply](https://www.cs.cornell.edu/~arb/data/temporal-reddit-reply/) archive and any extracted files.
- `reports/` stores generated charts and summaries from legacy analysis scripts.

The pipeline loaders prefer `data/raw/` and fall back to legacy CSVs directly
under `data/` for compatibility.
Follow the [setup instructions](../docs/usage.md#download-data) to rebuild the inputs.

The portfolio uses a recorded local snapshot. See [data version and evaluation settings](../docs/data_version.md)
and the [file manifest](../docs/data_manifest.json) for row counts and SHA-256 hashes.
