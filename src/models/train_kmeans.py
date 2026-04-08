from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.artifacts import save_json
from src.config import EMBEDDINGS_DIR, MODELS_DIR, PROCESSED_DIR
from src.features.clustering import cluster_assignments_and_distances, save_kmeans, train_kmeans
from src.features.embeddings import load_vectors


def build_cluster_labels(df: pd.DataFrame, top_n_terms: int = 5) -> dict[str, str]:
    labels: dict[str, str] = {}
    for cluster_id, group in df.groupby("cluster_id"):
        texts = group["clean_text"].fillna("").tolist()
        if not texts:
            labels[str(int(cluster_id))] = "unknown"
            continue

        vec = TfidfVectorizer(max_features=5000)
        tfidf = vec.fit_transform(texts)
        if tfidf.shape[1] == 0:
            labels[str(int(cluster_id))] = "unknown"
            continue

        mean_scores = np.asarray(tfidf.mean(axis=0)).ravel()
        top_idx = np.argsort(-mean_scores)[:top_n_terms]
        terms = np.array(vec.get_feature_names_out())[top_idx]
        labels[str(int(cluster_id))] = ", ".join(terms.tolist()) if len(terms) else "unknown"

    return labels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train KMeans on Doc2Vec vectors")
    parser.add_argument("--vectors", default=str(EMBEDDINGS_DIR / "doc2vec_vectors.npy"))
    parser.add_argument("--index", default=str(EMBEDDINGS_DIR / "doc2vec_index.csv"))
    parser.add_argument("--metadata", default=str(PROCESSED_DIR / "papers_clean.csv"))
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()

    vectors = load_vectors(path=args.vectors, mmap_mode=None)
    model = train_kmeans(vectors)
    save_kmeans(model)

    cluster_ids, distances = cluster_assignments_and_distances(vectors, model)

    index_df = pd.read_csv(args.index)
    enriched = index_df.copy()
    enriched["cluster_id"] = cluster_ids
    enriched["cluster_distance"] = distances

    metadata = pd.read_csv(args.metadata)
    merged = metadata.merge(enriched, on="arxiv_id", how="left")
    merged.to_csv(PROCESSED_DIR / "papers_with_clusters.csv", index=False)

    cluster_labels = build_cluster_labels(merged)
    save_json(MODELS_DIR / "cluster_labels.json", cluster_labels)

    np.save(EMBEDDINGS_DIR / "cluster_distances.npy", distances)
    logging.info("Trained KMeans and saved cluster metadata")


if __name__ == "__main__":
    main()
