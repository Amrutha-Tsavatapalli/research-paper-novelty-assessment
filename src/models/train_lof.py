from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from src.config import EMBEDDINGS_DIR, PROCESSED_DIR
from src.features.anomaly import save_lof, train_lof, transform_lof_raw_score
from src.features.embeddings import load_vectors
from src.scoring.novelty_score import save_novelty_stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train LOF and compute novelty normalization stats")
    parser.add_argument("--vectors", default=str(EMBEDDINGS_DIR / "doc2vec_vectors.npy"))
    parser.add_argument("--cluster-csv", default=str(PROCESSED_DIR / "papers_with_clusters.csv"))
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()

    vectors = load_vectors(path=args.vectors, mmap_mode=None)
    lof = train_lof(vectors)
    save_lof(lof)

    raw = lof.score_samples(vectors)
    lof_scores = np.asarray([transform_lof_raw_score(float(v)) for v in raw], dtype=np.float32)
    np.save(EMBEDDINGS_DIR / "lof_scores.npy", lof_scores)

    cluster_df = pd.read_csv(args.cluster_csv)
    cluster_distances = cluster_df["cluster_distance"].fillna(0.0).values.astype(np.float32)
    save_novelty_stats(cluster_distance=cluster_distances, lof_score=lof_scores)

    cluster_df["lof_score"] = lof_scores
    cluster_df.to_csv(PROCESSED_DIR / "papers_with_features.csv", index=False)

    logging.info("Trained LOF, saved scores, and saved novelty normalization stats")


if __name__ == "__main__":
    main()
