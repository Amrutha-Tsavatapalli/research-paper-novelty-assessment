from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import EMBEDDINGS_DIR, PROCESSED_DIR
from src.features.embeddings import infer_new_paper, load_vectors


INDEX_PATH = EMBEDDINGS_DIR / "doc2vec_index.csv"
METADATA_PATH = PROCESSED_DIR / "papers_clean.csv"


class SimilarPaperRetriever:
    def __init__(self, vectors_path: Path | None = None, index_path: Path | None = None, metadata_path: Path | None = None) -> None:
        self.vectors_path = vectors_path or (EMBEDDINGS_DIR / "doc2vec_vectors.npy")
        self.index_path = index_path or INDEX_PATH
        self.metadata_path = metadata_path or METADATA_PATH

        self.vectors = load_vectors(self.vectors_path, mmap_mode="r")
        self.index_df = pd.read_csv(self.index_path)
        self.meta_df = pd.read_csv(self.metadata_path, usecols=["arxiv_id", "title"])
        self.lookup = self.meta_df.drop_duplicates("arxiv_id").set_index("arxiv_id")

        norms = np.linalg.norm(self.vectors, axis=1)
        self._safe_norms = np.where(norms == 0, 1e-12, norms)

    def query_by_vector(self, vector: np.ndarray, top_k: int = 5) -> list[dict]:
        query_norm = np.linalg.norm(vector)
        if query_norm == 0:
            query_norm = 1e-12

        sims = np.dot(self.vectors, vector) / (self._safe_norms * query_norm)
        top_idx = np.argsort(-sims)[:top_k]

        results = []
        for idx in top_idx:
            arxiv_id = str(self.index_df.iloc[idx]["arxiv_id"])
            title = ""
            if arxiv_id in self.lookup.index:
                title = str(self.lookup.loc[arxiv_id]["title"])
            results.append(
                {
                    "arxiv_id": arxiv_id,
                    "title": title,
                    "similarity": round(float(sims[idx]), 4),
                }
            )

        return results


def get_similar_papers(abstract: str, top_k: int = 5) -> list[dict]:
    retriever = SimilarPaperRetriever()
    vector = infer_new_paper(abstract)
    return retriever.query_by_vector(vector, top_k=top_k)
