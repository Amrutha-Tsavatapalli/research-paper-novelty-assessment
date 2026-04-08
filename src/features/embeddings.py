from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from gensim.models.doc2vec import Doc2Vec, TaggedDocument

from src.config import EMBEDDINGS_DIR, MODELS_DIR, SETTINGS
from src.data.preprocess import preprocess_abstract


DOC2VEC_MODEL_PATH = MODELS_DIR / "doc2vec.model"
DOC2VEC_VECTORS_PATH = EMBEDDINGS_DIR / "doc2vec_vectors.npy"
DOC2VEC_INDEX_PATH = EMBEDDINGS_DIR / "doc2vec_index.csv"


@dataclass
class Doc2VecConfig:
    vector_size: int = SETTINGS.doc2vec_vector_size
    window: int = SETTINGS.doc2vec_window
    min_count: int = SETTINGS.doc2vec_min_count
    epochs: int = SETTINGS.doc2vec_epochs
    dm: int = 1


def _build_documents(df: pd.DataFrame) -> list[TaggedDocument]:
    docs: list[TaggedDocument] = []
    for _, row in df.iterrows():
        tokens = _parse_tokens(row.get("tokens", []))
        if not tokens:
            continue
        docs.append(TaggedDocument(words=tokens, tags=[str(row["arxiv_id"])]))
    return docs


def _parse_tokens(value: object) -> list[str]:
    if isinstance(value, list):
        return [str(tok) for tok in value if str(tok)]
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        if text.startswith("[") and text.endswith("]"):
            try:
                parsed = ast.literal_eval(text)
                if isinstance(parsed, list):
                    return [str(tok) for tok in parsed if str(tok)]
            except (ValueError, SyntaxError):
                pass
        return [tok for tok in text.split() if tok]
    return []


def train_doc2vec(df: pd.DataFrame, model_path: Path = DOC2VEC_MODEL_PATH, config: Doc2VecConfig | None = None) -> Doc2Vec:
    config = config or Doc2VecConfig()
    docs = _build_documents(df)
    model = Doc2Vec(
        vector_size=config.vector_size,
        window=config.window,
        min_count=config.min_count,
        epochs=config.epochs,
        dm=config.dm,
        workers=4,
    )
    model.build_vocab(docs)
    model.train(docs, total_examples=model.corpus_count, epochs=model.epochs)
    model.save(str(model_path))
    return model


def infer_corpus_vectors(df: pd.DataFrame, model: Doc2Vec) -> np.ndarray:
    vectors = []
    for _, row in df.iterrows():
        tokens = _parse_tokens(row.get("tokens", []))
        if not tokens:
            vectors.append(np.zeros(model.vector_size, dtype=np.float32))
            continue
        vectors.append(model.infer_vector(tokens))
    return np.asarray(vectors, dtype=np.float32)


def save_vectors(vectors: np.ndarray, ids: pd.Series, vectors_path: Path = DOC2VEC_VECTORS_PATH, index_path: Path = DOC2VEC_INDEX_PATH) -> None:
    vectors_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(vectors_path, vectors)
    pd.DataFrame({"arxiv_id": ids.astype(str)}).to_csv(index_path, index=False)


def load_doc2vec_model(path: Path = DOC2VEC_MODEL_PATH) -> Doc2Vec:
    return Doc2Vec.load(str(path))


def load_vectors(path: Path = DOC2VEC_VECTORS_PATH, mmap_mode: str | None = "r") -> np.ndarray:
    return np.load(path, mmap_mode=mmap_mode)


def infer_new_paper(abstract: str, model: Doc2Vec | None = None) -> np.ndarray:
    local_model = model or load_doc2vec_model()
    tokens = preprocess_abstract(abstract)
    if not tokens:
        return np.zeros(local_model.vector_size, dtype=np.float32)
    return np.asarray(local_model.infer_vector(tokens), dtype=np.float32)
