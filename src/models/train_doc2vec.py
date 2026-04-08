from __future__ import annotations

import argparse
import logging

import pandas as pd

from src.config import PROCESSED_DIR, ensure_directories
from src.features.embeddings import infer_corpus_vectors, save_vectors, train_doc2vec
from src.features.lexical import train_and_save_from_dataframe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Doc2Vec and export embeddings")
    parser.add_argument("--input", default=str(PROCESSED_DIR / "papers_clean.csv"))
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ensure_directories()
    args = parse_args()

    df = pd.read_csv(args.input)
    if args.limit:
        df = df.head(args.limit).copy()

    model = train_doc2vec(df)
    vectors = infer_corpus_vectors(df, model)
    save_vectors(vectors, df["arxiv_id"])

    train_and_save_from_dataframe(df)

    logging.info("Saved Doc2Vec model and %s vectors", len(vectors))


if __name__ == "__main__":
    main()
