from __future__ import annotations

import argparse
import csv
import logging
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import requests

from src.config import RAW_DIR, ensure_directories

ARXIV_API_URL = "http://export.arxiv.org/api/query"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


@dataclass
class PaperRecord:
    arxiv_id: str
    title: str
    abstract: str
    authors: str
    categories: str
    published_date: str


class ArxivFetcher:
    def __init__(
        self,
        categories: list[str],
        year_start: int,
        year_end: int,
        batch_size: int = 100,
        max_retries: int = 5,
        request_timeout: int = 30,
    ) -> None:
        self.categories = categories
        self.year_start = year_start
        self.year_end = year_end
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.request_timeout = request_timeout

    def _build_query(self) -> str:
        category_query = " OR ".join([f"cat:{cat}" for cat in self.categories])
        date_query = f"submittedDate:[{self.year_start}01010000 TO {self.year_end}12312359]"
        return f"({category_query}) AND {date_query}"

    def _request_with_retry(self, start: int, max_results: int) -> requests.Response:
        params = {
            "search_query": self._build_query(),
            "start": start,
            "max_results": max_results,
            "sortBy": "submittedDate",
            "sortOrder": "ascending",
        }

        for attempt in range(self.max_retries):
            try:
                response = requests.get(ARXIV_API_URL, params=params, timeout=self.request_timeout)
                if response.status_code == 200:
                    return response
                if response.status_code in (429, 500, 502, 503, 504):
                    wait_seconds = min(2 ** attempt, 60)
                    logging.warning("arXiv API status=%s. Retry in %ss", response.status_code, wait_seconds)
                    time.sleep(wait_seconds)
                    continue
                response.raise_for_status()
            except requests.RequestException as exc:
                wait_seconds = min(2 ** attempt, 60)
                logging.warning("arXiv request failed: %s. Retry in %ss", exc, wait_seconds)
                time.sleep(wait_seconds)

        raise RuntimeError(f"Failed to fetch arXiv batch start={start} after retries")

    @staticmethod
    def _extract_arxiv_id(id_url: str) -> str:
        return id_url.rsplit("/", 1)[-1]

    def _parse_entries(self, xml_text: str) -> list[PaperRecord]:
        root = ET.fromstring(xml_text)
        entries = root.findall("atom:entry", ATOM_NS)

        records: list[PaperRecord] = []
        for entry in entries:
            id_text = entry.findtext("atom:id", default="", namespaces=ATOM_NS).strip()
            title = entry.findtext("atom:title", default="", namespaces=ATOM_NS).replace("\n", " ").strip()
            abstract = entry.findtext("atom:summary", default="", namespaces=ATOM_NS).replace("\n", " ").strip()
            published = entry.findtext("atom:published", default="", namespaces=ATOM_NS).strip()

            author_names = [
                a.findtext("atom:name", default="", namespaces=ATOM_NS).strip()
                for a in entry.findall("atom:author", ATOM_NS)
            ]
            categories = [c.attrib.get("term", "").strip() for c in entry.findall("atom:category", ATOM_NS)]

            if not id_text or not abstract:
                continue

            records.append(
                PaperRecord(
                    arxiv_id=self._extract_arxiv_id(id_text),
                    title=title,
                    abstract=abstract,
                    authors="|".join([a for a in author_names if a]),
                    categories="|".join([c for c in categories if c]),
                    published_date=published,
                )
            )

        return records

    def fetch(self, target_count: int) -> list[PaperRecord]:
        records: list[PaperRecord] = []
        start = 0

        while len(records) < target_count:
            response = self._request_with_retry(start=start, max_results=self.batch_size)
            batch = self._parse_entries(response.text)
            if not batch:
                logging.info("No more arXiv records returned at start=%s", start)
                break

            records.extend(batch)
            start += self.batch_size
            logging.info("Fetched %s/%s records", min(len(records), target_count), target_count)

            # Respect arXiv API guidance to avoid aggressive polling.
            time.sleep(3)

        return records[:target_count]


def save_records(records: Iterable[PaperRecord], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=["arxiv_id", "title", "abstract", "authors", "categories", "published_date"],
        )
        writer.writeheader()
        for row in records:
            writer.writerow(row.__dict__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch arXiv papers in batches")
    parser.add_argument("--target-count", type=int, default=1_000, help="Number of papers to fetch")
    parser.add_argument("--batch-size", type=int, default=100, help="API batch size")
    parser.add_argument("--categories", nargs="+", default=["cs.LG", "cs.AI"], help="arXiv categories")
    parser.add_argument("--year-start", type=int, default=2014)
    parser.add_argument("--year-end", type=int, default=datetime.now().year)
    parser.add_argument(
        "--output",
        type=Path,
        default=RAW_DIR / "arxiv_papers.csv",
        help="CSV output path",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ensure_directories()
    args = parse_args()

    fetcher = ArxivFetcher(
        categories=args.categories,
        year_start=args.year_start,
        year_end=args.year_end,
        batch_size=args.batch_size,
    )
    records = fetcher.fetch(target_count=args.target_count)
    save_records(records, args.output)

    logging.info("Saved %s records to %s", len(records), args.output)


if __name__ == "__main__":
    main()
