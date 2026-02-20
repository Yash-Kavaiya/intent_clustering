# Intent Clustering Toolkit

Intent discovery toolkit for clustering healthcare support utterances into Dialogflow CX-ready intent candidates.

This repository includes:
- A fast baseline pipeline using TF-IDF + MiniBatchKMeans
- A production pipeline using embeddings with HDBSCAN/KMeans
- Synthetic insurance-style sample data generation
- CSV + HTML reporting for cluster analysis

## Repository Layout

```text
intent-clustering/
  cluster_utterances_to_intents.py           # Baseline clustering entrypoint (wrapper)
  README.md
  requirements.txt                           # Root dependency entrypoint
  src/
    intent_clustering/
      baseline_clustering.py                 # TF-IDF + KMeans pipeline
      embedding_clustering.py                # Embeddings + HDBSCAN/KMeans pipeline
      sample_generator.py                    # Sample dataset generator
      text_utils.py                          # Shared text/column helpers
  prod/
    cluster_intents_embeddings_prod.py       # Production clustering entrypoint (wrapper)
    generate_sample_1000.py                  # Sample generator entrypoint (sample_1000.csv)
    generate_insurance_sample_1000.py        # Sample generator entrypoint (insurance_sample_1000.csv)
    requirements.txt
    RUN.md
```

## Prerequisites

- Python 3.10+
- `pip` (or `uv`/`pipx`, if preferred)
- No API key needed for default local Hugging Face embeddings

## Setup

```powershell
cd <your-path>\intent-clustering
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Only if you explicitly choose `--provider openai`:

```powershell
$env:OPENAI_API_KEY="your_key_here"
```

## Input Data Format

Expected CSV schema (default):
- Column 1 (`index 0`): utterance text
- Column 2 (`index 1`): semantic tag

You can also pass explicit column names with `--utterance-col` and `--tag-col`.

## Quick Start

### 1) Generate a sample dataset

```powershell
python .\prod\generate_insurance_sample_1000.py
```

Default output:
- `prod/insurance_sample_1000.csv`

Custom output/size:

```powershell
python .\prod\generate_insurance_sample_1000.py --rows 5000 --seed 7 --output .\prod\my_sample.csv
```

### 2) Run baseline clustering (fast, local)

```powershell
python .\cluster_utterances_to_intents.py `
  --input .\prod\insurance_sample_1000.csv `
  --output .\prod\baseline_clustered.csv
```

Outputs:
- `baseline_clustered.csv`
- `baseline_clustered_summary.csv`

### 3) Run production clustering (higher quality)

Local model setup:

```powershell
python .\prod\cluster_intents_embeddings_prod.py `
  --input .\prod\insurance_sample_1000.csv `
  --output-dir .\prod\output_sample_1000 `
  --provider huggingface `
  --embedding-model BAAI/bge-base-en-v1.5 `
  --clusterer kmeans
```

OpenAI + HDBSCAN setup:

```powershell
python .\prod\cluster_intents_embeddings_prod.py `
  --input .\prod\insurance_sample_1000.csv `
  --output-dir .\prod\output_openai `
  --provider openai `
  --embedding-model text-embedding-3-large `
  --clusterer hdbscan
```

## Main Outputs (Production Pipeline)

In `--output-dir`:
- `clustered_detailed.csv`
- `cluster_summary.csv`
- `dialogflow_cx_intent_seed.csv`
- `run_report.json`
- `run_report.html`

## Important Parameters

General:
- `--utterance-col`: column index or name for utterances
- `--tag-col`: column index or name for semantic tags
- `--random-state`: reproducibility seed

Baseline pipeline:
- `--target-cluster-size`: approximate rows per cluster
- `--min-rows-for-clustering`: if smaller, keep a single cluster
- `--max-k-per-tag`: upper bound for clusters per tag

Production pipeline:
- `--provider`: `huggingface` (default), `sentence-transformers` (alias), or `openai`
- `--embedding-model`: model identifier for the selected provider
- `--clusterer`: `hdbscan` or `kmeans`
- `--use-umap`: optional dimensionality reduction before clustering
- `--training-phrases-per-intent`: max exported phrases per intent

## Troubleshooting

`OPENAI_API_KEY is not set`:
- Set the env var before running with `--provider openai`.

`HDBSCAN unavailable/failed`:
- Install dependencies from `requirements.txt`.
- Pipeline auto-falls back to KMeans when HDBSCAN fails.

## Development Notes

- Core logic lives under `src/intent_clustering`.
- Files in root/`prod` are stable CLI wrappers for compatibility.
- To inspect options:

```powershell
python .\cluster_utterances_to_intents.py --help
python .\prod\cluster_intents_embeddings_prod.py --help
python .\prod\generate_insurance_sample_1000.py --help
```
