from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

from src.config import PROCESSED_DIR, RAW_DIR, ensure_directories

SEMANTIC_SCHOLAR_URL = "https://api.semanticscholar.org/graph/v1/paper/arXiv:{arxiv_id}?fields=citationCount"
OPENALEX_URL = "https://api.openalex.org/works"


def is_older_than_two_years(published_date: str) -> bool:
    try:
        published = datetime.fromisoformat(published_date.replace("Z", "+00:00"))
    except ValueError:
        return False

    now = datetime.now(timezone.utc)
    delta_days = (now - published).days
    return delta_days >= 730


def request_with_retry(url: str, params: Optional[dict] = None, timeout: int = 20, retries: int = 4) -> requests.Response:
    for attempt in range(retries):
        try:
            response = requests.get(url, params=params, timeout=timeout)
            if response.status_code == 200:
                return response
            if response.status_code in (429, 500, 502, 503, 504):
                delay = min(2 ** attempt, 30)
                time.sleep(delay)
                continue
            response.raise_for_status()
        except requests.RequestException as exc:
            delay = min(2 ** attempt, 30)
            logging.warning("Request failed: %s. Retry in %ss", exc, delay)
            time.sleep(delay)

    raise RuntimeError(f"Request failed after retries: {url}")


def fetch_semantic_scholar_citations(arxiv_id: str) -> Optional[int]:
    try:
        response = request_with_retry(SEMANTIC_SCHOLAR_URL.format(arxiv_id=arxiv_id))
        data = response.json()
        count = data.get("citationCount")
        return int(count) if count is not None else None
    except Exception:
        return None


def fetch_openalex_citations(title: str) -> Optional[int]:
    if not title:
        return None

    params = {
        "search": title,
        "per-page": 1,
    }
    try:
        response = request_with_retry(OPENALEX_URL, params=params)
        data = response.json()
        results = data.get("results", [])
        if not results:
            return None
        return int(results[0].get("cited_by_count", 0))
    except Exception:
        return None


def merge_citations(
    input_csv: Path,
    output_csv: Path,
    limit: Optional[int] = None,
) -> pd.DataFrame:
    papers = pd.read_csv(input_csv)
    if limit is not None:
        papers = papers.head(limit).copy()

    citation_counts: list[Optional[int]] = []
    providers: list[str] = []

    for idx, row in papers.iterrows():
        if not is_older_than_two_years(str(row.get("published_date", ""))):
            citation_counts.append(None)
            providers.append("not_eligible")
            continue

        arxiv_id = str(row.get("arxiv_id", "")).strip()
        title = str(row.get("title", "")).strip()

        count = fetch_semantic_scholar_citations(arxiv_id)
        provider = "semantic_scholar"

        if count is None:
            count = fetch_openalex_citations(title)
            provider = "openalex" if count is not None else "unavailable"

        citation_counts.append(count)
        providers.append(provider)

        if (idx + 1) % 100 == 0:
            logging.info("Processed citations for %s papers", idx + 1)
            time.sleep(0.2)

    papers["citation_count"] = citation_counts
    papers["citation_provider"] = providers

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    papers.to_csv(output_csv, index=False)
    return papers


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch citation counts for arXiv papers")
    parser.add_argument("--input", type=Path, default=RAW_DIR / "arxiv_papers.csv")
    parser.add_argument("--output", type=Path, default=PROCESSED_DIR / "papers_with_citations.csv")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ensure_directories()
    args = parse_args()
    merged = merge_citations(input_csv=args.input, output_csv=args.output, limit=args.limit)
    logging.info("Saved citations for %s rows to %s", len(merged), args.output)


if __name__ == "__main__":
    main()
