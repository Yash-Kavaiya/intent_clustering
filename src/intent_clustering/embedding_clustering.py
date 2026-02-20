from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm

from .text_utils import clean_text, parse_column_spec, resolve_col, slug

DEFAULT_HF_EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"


def embed_openai(texts: List[str], model: str, batch_size: int = 256) -> np.ndarray:
    from openai import OpenAI

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set for provider=openai")

    client = OpenAI()
    all_vecs: List[List[float]] = []
    for i in tqdm(range(0, len(texts), batch_size), desc=f"Embedding ({model})", unit="batch"):
        batch = texts[i : i + batch_size]
        resp = client.embeddings.create(model=model, input=batch)
        all_vecs.extend([x.embedding for x in resp.data])

    arr = np.asarray(all_vecs, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    arr = arr / np.clip(norms, 1e-12, None)
    return arr


def embed_sentence_transformers(
    texts: List[str],
    model: str,
    batch_size: int = 256,
    device: str | None = None,
) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    st_model = SentenceTransformer(model, device=device)
    vecs = st_model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    return vecs.astype(np.float32)


def reduce_dimensionality_umap(X: np.ndarray, n_components: int, random_state: int) -> np.ndarray:
    import umap

    reducer = umap.UMAP(
        n_components=n_components,
        n_neighbors=30,
        min_dist=0.0,
        metric="cosine",
        random_state=random_state,
        transform_seed=random_state,
    )
    return reducer.fit_transform(X)


def cluster_hdbscan(X: np.ndarray, min_cluster_size: int, min_samples: int) -> Tuple[np.ndarray, np.ndarray]:
    import hdbscan

    model = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",
        cluster_selection_method="eom",
        core_dist_n_jobs=-1,
    )
    labels = model.fit_predict(X).astype(int)
    probs = getattr(model, "probabilities_", np.ones(len(labels), dtype=np.float32))
    return labels, np.asarray(probs, dtype=np.float32)


def cluster_kmeans(X: np.ndarray, target_cluster_size: int, max_k: int, random_state: int) -> Tuple[np.ndarray, np.ndarray]:
    n = len(X)
    if n <= 1:
        return np.zeros(n, dtype=int), np.ones(n, dtype=np.float32)

    k = int(math.ceil(n / max(1, target_cluster_size)))
    k = max(2, min(k, max_k, n))

    model = MiniBatchKMeans(
        n_clusters=k,
        random_state=random_state,
        batch_size=min(8192, max(1024, n // 5 + 1)),
        n_init="auto",
    )
    labels = model.fit_predict(X).astype(int)
    probs = np.ones(n, dtype=np.float32)
    return labels, probs


def top_keywords(texts: List[str], top_n: int = 6) -> List[str]:
    if not texts:
        return []
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_df=0.95, max_features=20000)
    X = vec.fit_transform(texts)
    mean_vec = np.asarray(X.mean(axis=0)).ravel()
    terms = vec.get_feature_names_out()
    idx = mean_vec.argsort()[-top_n:][::-1]
    return [terms[i] for i in idx if mean_vec[i] > 0]


def make_intent_name(tag: str, keywords: List[str]) -> str:
    head = slug(tag, 36)
    tail = "_".join(slug(k, 18) for k in keywords[:3]) if keywords else "general"
    return f"{head}__{tail}"[:80]


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Embedding-based clustering for Dialogflow CX intent discovery")
    ap.add_argument("--input", required=True, help="Input CSV path")
    ap.add_argument("--output-dir", required=True, help="Output folder")
    ap.add_argument("--utterance-col", default="0", help="Utterance column index/name (default 0)")
    ap.add_argument("--tag-col", default="1", help="Semantic tag column index/name (default 1)")

    ap.add_argument(
        "--provider",
        choices=["openai", "huggingface", "sentence-transformers"],
        default="huggingface",
    )
    ap.add_argument("--embedding-model", default=DEFAULT_HF_EMBEDDING_MODEL)
    ap.add_argument("--device", default=None, help="huggingface/sentence-transformers device (cpu/cuda/mps)")
    ap.add_argument("--embedding-batch-size", type=int, default=256)

    ap.add_argument("--clusterer", choices=["hdbscan", "kmeans"], default="kmeans")
    ap.add_argument("--target-cluster-size", type=int, default=1200, help="Used by kmeans")
    ap.add_argument("--max-k-per-tag", type=int, default=30, help="Used by kmeans")

    ap.add_argument("--min-rows-for-clustering", type=int, default=40)
    ap.add_argument("--min-cluster-size", type=int, default=15, help="Used by hdbscan")
    ap.add_argument("--min-cluster-frac", type=float, default=0.01, help="Used by hdbscan")
    ap.add_argument("--min-samples", type=int, default=5, help="Used by hdbscan")

    ap.add_argument("--use-umap", action="store_true", help="Enable UMAP before clustering (if installed)")
    ap.add_argument("--umap-components", type=int, default=25)

    ap.add_argument("--top-keywords", type=int, default=6)
    ap.add_argument("--training-phrases-per-intent", type=int, default=30)
    ap.add_argument("--random-state", type=int, default=42)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    start = time.time()
    provider = "huggingface" if args.provider == "sentence-transformers" else args.provider

    input_path = Path(args.input)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    detailed_csv = out_dir / "clustered_detailed.csv"
    summary_csv = out_dir / "cluster_summary.csv"
    seed_csv = out_dir / "dialogflow_cx_intent_seed.csv"
    report_json = out_dir / "run_report.json"
    report_html = out_dir / "run_report.html"

    print(f"[1/7] Reading: {input_path}")
    df = pd.read_csv(input_path, low_memory=False)

    utt_col = resolve_col(df, parse_column_spec(str(args.utterance_col)))
    tag_col = resolve_col(df, parse_column_spec(str(args.tag_col)))

    work = df[[utt_col, tag_col]].copy()
    work.columns = ["utterance", "semantic_tag"]
    work["utterance"] = work["utterance"].astype(str)
    work["semantic_tag"] = work["semantic_tag"].astype(str).fillna("unknown")
    work["clean_utterance"] = work["utterance"].map(clean_text)
    work = work[work["clean_utterance"].str.len() > 0].reset_index(drop=True)

    work["cluster_local"] = -1
    work["cluster_global"] = ""
    work["intent_candidate"] = ""
    work["cluster_prob"] = 0.0
    work["is_noise"] = False

    print(f"Rows after cleaning: {len(work):,}")

    summary_rows: List[dict] = []
    seed_rows: List[dict] = []
    global_counter = 1

    tag_counts = work["semantic_tag"].value_counts().rename_axis("semantic_tag").reset_index(name="rows")
    print(f"[2/7] Processing {len(tag_counts)} semantic tags")

    for _, tg in tag_counts.iterrows():
        tag = tg["semantic_tag"]
        idx = work.index[work["semantic_tag"] == tag].to_numpy()
        sub = work.loc[idx, ["utterance", "clean_utterance"]].copy().reset_index(drop=True)

        unique_texts = sub["clean_utterance"].drop_duplicates().tolist()
        n_unique = len(unique_texts)
        print(f"\nTag={tag!r} rows={len(sub):,} unique={n_unique:,}")

        if n_unique < args.min_rows_for_clustering:
            labels_unique = np.zeros(n_unique, dtype=int)
            probs_unique = np.ones(n_unique, dtype=np.float32)
            used_clusterer = "single-cluster"
            reduced_dim = 0
        else:
            print("  [3/7] Embedding...")
            if provider == "openai":
                emb = embed_openai(unique_texts, model=args.embedding_model, batch_size=args.embedding_batch_size)
            else:
                emb = embed_sentence_transformers(
                    unique_texts,
                    model=args.embedding_model,
                    batch_size=args.embedding_batch_size,
                    device=args.device,
                )

            X = emb
            reduced_dim = emb.shape[1]
            if args.use_umap:
                print("  [4/7] UMAP reduction...")
                try:
                    X = reduce_dimensionality_umap(emb, args.umap_components, args.random_state)
                    reduced_dim = X.shape[1]
                except Exception as exc:
                    print(f"  [warn] UMAP unavailable/failed -> continuing without UMAP ({exc})")
                    X = emb
                    reduced_dim = emb.shape[1]

            if args.clusterer == "hdbscan":
                print("  [5/7] Clustering with HDBSCAN...")
                min_cluster_size = max(args.min_cluster_size, int(math.ceil(n_unique * args.min_cluster_frac)))
                min_cluster_size = min(min_cluster_size, max(2, n_unique))
                try:
                    labels_unique, probs_unique = cluster_hdbscan(
                        X,
                        min_cluster_size=min_cluster_size,
                        min_samples=args.min_samples,
                    )
                    used_clusterer = "hdbscan"
                except Exception as exc:
                    print(f"  [warn] HDBSCAN unavailable/failed -> fallback KMeans ({exc})")
                    labels_unique, probs_unique = cluster_kmeans(
                        X,
                        target_cluster_size=args.target_cluster_size,
                        max_k=args.max_k_per_tag,
                        random_state=args.random_state,
                    )
                    used_clusterer = "kmeans-fallback"
            else:
                print("  [5/7] Clustering with KMeans...")
                labels_unique, probs_unique = cluster_kmeans(
                    X,
                    target_cluster_size=args.target_cluster_size,
                    max_k=args.max_k_per_tag,
                    random_state=args.random_state,
                )
                used_clusterer = "kmeans"

        map_df = pd.DataFrame(
            {
                "clean_utterance": unique_texts,
                "cluster_local": labels_unique,
                "cluster_prob": probs_unique,
            }
        )
        mapped = sub.merge(map_df, on="clean_utterance", how="left")

        work.loc[idx, "cluster_local"] = mapped["cluster_local"].values
        work.loc[idx, "cluster_prob"] = mapped["cluster_prob"].values

        local_labels = sorted(set(int(x) for x in mapped["cluster_local"].unique()))
        for lbl in local_labels:
            m = mapped["cluster_local"] == lbl
            cdf = mapped.loc[m]
            csize = int(m.sum())

            is_noise = bool(lbl == -1)
            kws = top_keywords(cdf["clean_utterance"].tolist(), top_n=args.top_keywords)

            if is_noise:
                g_id = f"NOISE_{slug(tag, 24)}"
                intent_name = f"{slug(tag, 36)}__noise"
            else:
                g_id = f"C{global_counter:05d}"
                global_counter += 1
                intent_name = make_intent_name(tag, kws)

            local_idx = idx[m.to_numpy()]
            work.loc[local_idx, "cluster_global"] = g_id
            work.loc[local_idx, "intent_candidate"] = intent_name
            work.loc[local_idx, "is_noise"] = is_noise

            samples = cdf["utterance"].drop_duplicates().head(3).tolist()
            summary_rows.append(
                {
                    "cluster_global": g_id,
                    "semantic_tag": tag,
                    "cluster_local": int(lbl),
                    "intent_candidate": intent_name,
                    "cluster_size": csize,
                    "is_noise": is_noise,
                    "avg_cluster_prob": float(cdf["cluster_prob"].mean()),
                    "top_keywords": ", ".join(kws),
                    "sample_1": samples[0] if len(samples) > 0 else "",
                    "sample_2": samples[1] if len(samples) > 1 else "",
                    "sample_3": samples[2] if len(samples) > 2 else "",
                    "reduced_dim": reduced_dim,
                    "clusterer_used": used_clusterer,
                }
            )

            if not is_noise:
                phrases = cdf["utterance"].drop_duplicates().head(args.training_phrases_per_intent).tolist()
                for phrase in phrases:
                    seed_rows.append(
                        {
                            "intent_display_name": intent_name,
                            "training_phrase": phrase,
                            "semantic_tag": tag,
                            "cluster_global": g_id,
                        }
                    )

    print("\n[6/7] Writing outputs...")
    detailed = work[
        [
            "utterance",
            "semantic_tag",
            "clean_utterance",
            "cluster_global",
            "cluster_local",
            "intent_candidate",
            "cluster_prob",
            "is_noise",
        ]
    ].copy().sort_values(["semantic_tag", "cluster_global"]).reset_index(drop=True)

    summary = pd.DataFrame(summary_rows)
    if not summary.empty:
        summary = summary.sort_values(["semantic_tag", "is_noise", "cluster_size"], ascending=[True, True, False])

    seeds = pd.DataFrame(seed_rows)
    if not seeds.empty:
        seeds = seeds.sort_values(["intent_display_name", "training_phrase"])

    detailed.to_csv(detailed_csv, index=False, encoding="utf-8")
    summary.to_csv(summary_csv, index=False, encoding="utf-8")
    seeds.to_csv(seed_csv, index=False, encoding="utf-8")

    total_clusters = int(summary[~summary["is_noise"]].shape[0]) if not summary.empty else 0
    total_noise_rows = int(detailed["is_noise"].sum()) if not detailed.empty else 0
    noise_ratio = float(total_noise_rows / max(1, len(detailed)))

    by_tag = (
        detailed.groupby("semantic_tag")
        .agg(rows=("utterance", "count"), noise_rows=("is_noise", "sum"))
        .reset_index()
    )
    by_tag["noise_ratio"] = by_tag["noise_rows"] / by_tag["rows"].clip(lower=1)

    metrics: Dict[str, object] = {
        "input_file": str(input_path),
        "output_dir": str(out_dir),
        "provider": provider,
        "embedding_model": args.embedding_model,
        "clusterer_requested": args.clusterer,
        "use_umap": bool(args.use_umap),
        "total_rows": int(len(detailed)),
        "semantic_tags": int(detailed["semantic_tag"].nunique()) if len(detailed) else 0,
        "total_clusters_non_noise": total_clusters,
        "total_noise_rows": total_noise_rows,
        "noise_ratio": noise_ratio,
        "runtime_seconds": round(time.time() - start, 2),
    }

    with report_json.open("w", encoding="utf-8") as file:
        json.dump({"metrics": metrics, "by_tag": by_tag.to_dict(orient="records")}, file, indent=2)

    top_clusters = (
        summary[~summary["is_noise"]].sort_values("cluster_size", ascending=False).head(50)
        if not summary.empty
        else pd.DataFrame()
    )

    html = [
        "<html><head><meta charset='utf-8'><title>Intent Clustering Report</title>",
        "<style>body{font-family:Arial;padding:24px} table{border-collapse:collapse;margin:12px 0} th,td{border:1px solid #ddd;padding:8px} th{background:#f3f3f3}</style>",
        "</head><body>",
        "<h1>Intent Clustering Report</h1>",
        "<h2>Run Metrics</h2><table>",
    ]
    for key, value in metrics.items():
        html.append(f"<tr><th>{key}</th><td>{value}</td></tr>")
    html.append("</table>")
    html.append("<h2>Noise Ratio by Semantic Tag</h2>")
    html.append(by_tag.to_html(index=False))
    html.append("<h2>Top Clusters</h2>")
    html.append(
        top_clusters[
            [
                "cluster_global",
                "semantic_tag",
                "intent_candidate",
                "cluster_size",
                "top_keywords",
                "sample_1",
                "clusterer_used",
            ]
        ].to_html(index=False)
        if not top_clusters.empty
        else "<p>No clusters.</p>"
    )
    html.append("</body></html>")

    with report_html.open("w", encoding="utf-8") as file:
        file.write("\n".join(html))

    print(f"[7/7] Done in {metrics['runtime_seconds']}s")
    print(f"Detailed CSV : {detailed_csv}")
    print(f"Summary CSV  : {summary_csv}")
    print(f"Seed CSV     : {seed_csv}")
    print(f"Report JSON  : {report_json}")
    print(f"Report HTML  : {report_html}")
    return 0
