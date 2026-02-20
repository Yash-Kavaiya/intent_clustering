from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from .text_utils import clean_text, parse_column_spec, resolve_col, slug


def build_cluster_name(tag: str, keywords: list[str]) -> str:
    keep = [slug(k, 20) for k in keywords if k and len(k) > 1]
    tail = "_".join(keep[:3]) if keep else "general"
    return f"{slug(tag, 40)}__{tail}"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="TF-IDF + MiniBatchKMeans clustering for utterance intent discovery.",
    )
    ap.add_argument("--input", required=True, help="Input CSV path")
    ap.add_argument("--output", default=None, help="Output detailed CSV path")
    ap.add_argument("--utterance-col", default="0", help="Utterance column name or index (default: 0)")
    ap.add_argument("--tag-col", default="1", help="Semantic tag column name or index (default: 1)")

    ap.add_argument(
        "--target-cluster-size",
        type=int,
        default=1200,
        help="Approx rows per cluster within each semantic tag",
    )
    ap.add_argument(
        "--min-rows-for-clustering",
        type=int,
        default=80,
        help="Below this, keep a single cluster per tag",
    )
    ap.add_argument("--max-k-per-tag", type=int, default=20, help="Upper bound clusters per semantic tag")

    ap.add_argument("--max-features", type=int, default=25000)
    ap.add_argument("--min-df", type=int, default=2)
    ap.add_argument("--max-df", type=float, default=0.95)
    ap.add_argument("--top-keywords", type=int, default=5)
    ap.add_argument("--random-state", type=int, default=42)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input not found: {input_path}")

    output_path = Path(args.output) if args.output else input_path.with_name(f"{input_path.stem}_clustered.csv")
    summary_path = output_path.with_name(f"{output_path.stem}_summary.csv")

    print(f"Reading CSV: {input_path}")
    df = pd.read_csv(input_path, low_memory=False)

    utterance_col = resolve_col(df, parse_column_spec(str(args.utterance_col)))
    tag_col = resolve_col(df, parse_column_spec(str(args.tag_col)))

    work = df[[utterance_col, tag_col]].copy()
    work.columns = ["utterance", "semantic_tag"]

    work["utterance"] = work["utterance"].astype(str)
    work["semantic_tag"] = work["semantic_tag"].astype(str).fillna("unknown")
    work["clean_utterance"] = work["utterance"].map(clean_text)
    work = work[work["clean_utterance"].str.len() > 0].reset_index(drop=True)

    print(f"Rows after cleaning: {len(work):,}")

    print("Vectorizing text with TF-IDF...")
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=args.max_features,
        min_df=args.min_df,
        max_df=args.max_df,
        sublinear_tf=True,
    )
    X = vectorizer.fit_transform(work["clean_utterance"])
    terms = vectorizer.get_feature_names_out()

    tags = work["semantic_tag"].fillna("unknown")
    work["cluster_local"] = -1
    work["cluster_global"] = ""
    work["intent_candidate"] = ""

    summary_rows = []
    global_counter = 1

    tag_counts = tags.value_counts().reset_index()
    tag_counts.columns = ["semantic_tag", "count"]

    print(f"Processing {len(tag_counts)} semantic tags...")

    for _, row in tag_counts.iterrows():
        tag = row["semantic_tag"]
        idx = np.where(tags.values == tag)[0]
        n = len(idx)
        X_tag = X[idx]

        if n < args.min_rows_for_clustering:
            labels = np.zeros(n, dtype=int)
        else:
            k = int(np.ceil(n / max(1, args.target_cluster_size)))
            k = max(2, min(k, args.max_k_per_tag, n))
            model = MiniBatchKMeans(
                n_clusters=k,
                random_state=args.random_state,
                batch_size=min(8192, max(1024, n // 5 + 1)),
                n_init="auto",
            )
            labels = model.fit_predict(X_tag)

        work.loc[idx, "cluster_local"] = labels

        for c in sorted(np.unique(labels)):
            mask = labels == c
            cluster_indices = idx[mask]
            cluster_size = int(mask.sum())

            cluster_mat = X_tag[mask]
            mean_vec = np.asarray(cluster_mat.mean(axis=0)).ravel()
            top_ix = mean_vec.argsort()[-args.top_keywords :][::-1]
            keywords = [terms[i] for i in top_ix if mean_vec[i] > 0]

            intent_name = build_cluster_name(tag, keywords)
            global_id = f"C{global_counter:04d}"
            global_counter += 1

            work.loc[cluster_indices, "cluster_global"] = global_id
            work.loc[cluster_indices, "intent_candidate"] = intent_name

            sample = work.loc[cluster_indices, "utterance"].iloc[0]
            summary_rows.append(
                {
                    "cluster_global": global_id,
                    "semantic_tag": tag,
                    "cluster_local": int(c),
                    "intent_candidate": intent_name,
                    "cluster_size": cluster_size,
                    "top_keywords": ", ".join(keywords[:5]),
                    "sample_utterance": sample,
                }
            )

    summary = pd.DataFrame(summary_rows).sort_values(["semantic_tag", "cluster_size"], ascending=[True, False])

    out = work[["utterance", "semantic_tag", "cluster_global", "cluster_local", "intent_candidate"]].copy()
    out = out.sort_values(["semantic_tag", "cluster_global"]).reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False, encoding="utf-8")
    summary.to_csv(summary_path, index=False, encoding="utf-8")

    print(f"Saved detailed CSV: {output_path}")
    print(f"Saved summary CSV : {summary_path}")
    print(f"Total clusters    : {len(summary):,}")
    return 0

