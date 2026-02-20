For complete setup and usage, see:

- `../README.md`

Quick run:

```powershell
python .\prod\cluster_intents_embeddings_prod.py `
  --input .\prod\sample_1000.csv `
  --output-dir .\prod\output_sample_1000 `
  --provider huggingface `
  --embedding-model BAAI/bge-base-en-v1.5 `
  --clusterer kmeans
```
