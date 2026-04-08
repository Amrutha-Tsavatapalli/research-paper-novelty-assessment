# 🔬 Research Paper Novelty Assessment System

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com)
[![Docker](https://img.shields.io/badge/Docker-Ready-blue.svg)](https://docker.com)

**End-to-end ML system for research paper novelty scoring and citation impact prediction.**

🎯 **Live Demo**: Assess any research paper's novelty in seconds!  
📊 **Trained Models**: Doc2Vec + K-Means + LOF + XGBoost pipeline  
🌐 **Web Interface**: Interactive dashboard with real-time scoring  
🚀 **Production Ready**: Docker deployment with FastAPI backend

## What it does

- Fetches arXiv papers (`cs.LG`, `cs.AI`) with retry/backoff handling
- Fetches citation counts from Semantic Scholar with OpenAlex fallback
- Preprocesses abstracts (tokenization, stopword removal, lemmatization)
- Trains Doc2Vec embeddings, K-means clusters, LOF anomaly model, and TF-IDF lexical rarity model
- Combines features into a novelty score (`0-100`)
- Trains XGBoost to predict citations
- Serves `/assess` and `/health` APIs via FastAPI
- Includes a lightweight frontend dashboard

## Project layout

- `src/data/`: data ingestion and preprocessing
- `src/features/`: embedding, clustering, anomaly, lexical features
- `src/models/`: training entrypoints
- `src/scoring/`: novelty score computation
- `src/retrieval/`: similar papers retrieval
- `src/api/`: FastAPI app and routes
- `frontend/`: single-page client
- `tests/`: unit/API tests

## Setup

```bash
python -m venv .venv
. .venv/Scripts/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Recommended execution order (critical)

Doc2Vec must be trained before K-means, LOF, retrieval, and XGBoost.

### 1) Validate on 1,000 papers first

```bash
python -m src.data.fetch_arxiv --target-count 1000 --batch-size 100
python -m src.data.fetch_citations --limit 1000
python -m src.data.preprocess --limit 1000
python -m src.models.train_doc2vec --limit 1000
python -m src.models.train_kmeans
python -m src.models.train_lof
python -m src.models.train_xgboost
```

### 2) Start API and frontend

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Open `frontend/index.html` in a browser (or serve it with any static server).

### 3) Scale to full 100K corpus

```bash
python -m src.data.fetch_arxiv --target-count 100000 --batch-size 100
python -m src.data.fetch_citations
python -m src.data.preprocess
python -m src.models.train_doc2vec
python -m src.models.train_kmeans
python -m src.models.train_lof
python -m src.models.train_xgboost
```

Note: arXiv collection for 100K is rate-limited and can take several hours.

## API

### GET /health

Returns model load status.

### POST /assess

Request body:

```json
{
  "abstract": "string, min 100 chars",
  "title": "optional string",
  "year": 2022,
  "authors": ["A", "B"]
}
```

Response includes:

- `novelty_score` (0-100)
- `novelty_breakdown`
- `predicted_citations`
- `confidence_interval`
- `similar_papers` (top-5)
- `cluster_id` + `cluster_label`

## Docker

```bash
docker-compose up --build
```

- API: `http://localhost:8000`
- Frontend: `http://localhost:3000`

## Tests

```bash
pytest -q
```
