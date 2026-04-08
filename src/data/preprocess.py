from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path
from typing import Iterable

import pandas as pd
import spacy
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from src.config import PROCESSED_DIR, RAW_DIR, ensure_directories

try:
    STOPWORDS = set(stopwords.words("english"))
except LookupError:
    import nltk

    nltk.download("stopwords")
    nltk.download("punkt")
    STOPWORDS = set(stopwords.words("english"))


_NLP = None


def get_nlp():
    global _NLP
    if _NLP is None:
        try:
            _NLP = spacy.load("en_core_web_sm", disable=["ner", "parser"])
        except OSError as exc:
            raise RuntimeError(
                "spaCy model en_core_web_sm is missing. Run: python -m spacy download en_core_web_sm"
            ) from exc
    return _NLP


def clean_text(text: str) -> str:
    text = (text or "").lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocess_abstract(text: str) -> list[str]:
    cleaned = clean_text(text)
    if not cleaned:
        return []

    tokens = [tok for tok in word_tokenize(cleaned) if tok not in STOPWORDS and len(tok) > 2]
    if not tokens:
        return []

    doc = get_nlp()(" ".join(tokens))
    lemmas = [token.lemma_ for token in doc if token.lemma_ and token.lemma_ not in STOPWORDS and len(token.lemma_) > 2]
    return lemmas


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result["tokens"] = result["abstract"].fillna("").map(preprocess_abstract)
    result["clean_text"] = result["tokens"].map(lambda t: " ".join(t))
    result["abstract_length"] = result["tokens"].map(len)
    result["author_count"] = result["authors"].fillna("").map(lambda x: len([a for a in str(x).split("|") if a]))
    return result


def save_processed(df: pd.DataFrame, output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess paper abstracts")
    parser.add_argument("--input", type=Path, default=PROCESSED_DIR / "papers_with_citations.csv")
    parser.add_argument("--fallback-input", type=Path, default=RAW_DIR / "arxiv_papers.csv")
    parser.add_argument("--output", type=Path, default=PROCESSED_DIR / "papers_clean.csv")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def load_input(preferred: Path, fallback: Path) -> pd.DataFrame:
    if preferred.exists():
        return pd.read_csv(preferred)
    return pd.read_csv(fallback)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ensure_directories()
    args = parse_args()

    df = load_input(args.input, args.fallback_input)
    if args.limit:
        df = df.head(args.limit).copy()

    processed = preprocess_dataframe(df)
    save_processed(processed, args.output)

    logging.info("Saved %s cleaned records to %s", len(processed), args.output)


if __name__ == "__main__":
    main()
