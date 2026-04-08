import numpy as np
from fastapi.testclient import TestClient

from src.api.main import app
from src.api.state import state


class DummyDoc2Vec:
    vector_size = 4

    def infer_vector(self, tokens):
        return np.array([0.2, 0.1, 0.4, 0.3], dtype=np.float32)


class DummyKMeans:
    cluster_centers_ = np.array([[0.1, 0.1, 0.1, 0.1], [0.2, 0.1, 0.4, 0.3]], dtype=np.float32)

    def predict(self, X):
        return np.array([1 for _ in range(len(X))])


class DummyLOF:
    def score_samples(self, X):
        return np.array([-1.3 for _ in range(len(X))], dtype=np.float32)


class DummyTFIDF:
    def transform(self, texts):
        class _Dense:
            def toarray(self_inner):
                return np.array([[0.0, 0.1, 0.0, 0.2, 0.4]], dtype=np.float32)

        return _Dense()


class DummyCitationModel:
    def predict(self, X):
        return np.array([np.log1p(12.0)], dtype=np.float32)


class DummyRetriever:
    def query_by_vector(self, vector, top_k=5):
        return [{"arxiv_id": "1234.5678", "title": "Sample", "similarity": 0.98}]


def setup_module(module):
    state.doc2vec = DummyDoc2Vec()
    state.kmeans = DummyKMeans()
    state.lof = DummyLOF()
    state.tfidf = DummyTFIDF()
    state.tfidf_stats = {"min": 0.0, "max": 0.5}
    state.novelty_stats = {
        "cluster_distance": {"p1": 0.0, "p99": 1.0},
        "lof_score": {"p1": 0.0, "p99": 2.0},
    }
    state.citation_model = DummyCitationModel()
    state.citation_aux = {"residual_p25": -0.2, "residual_p75": 0.2}
    state.retriever = DummyRetriever()
    state.cluster_labels = {"1": "optimization, learning, transformer"}


def test_assess_endpoint() -> None:
    client = TestClient(app)
    payload = {
        "abstract": "This work introduces a transformer-based approach for scalable probabilistic modeling with uncertainty quantification over long-context optimization tasks.",
        "title": "Demo",
        "year": 2022,
        "authors": ["A", "B", "C"],
    }
    response = client.post("/assess", json=payload)
    assert response.status_code == 200

    body = response.json()
    assert 0.0 <= body["novelty_score"] <= 100.0
    assert body["predicted_citations"] >= 0
    assert len(body["similar_papers"]) >= 1
