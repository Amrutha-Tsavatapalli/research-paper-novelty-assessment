from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import make_scorer, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

from src.artifacts import save_json, save_pickle
from src.config import MODELS_DIR, PROCESSED_DIR
from src.features.lexical import get_rare_term_score
from src.scoring.novelty_score import NoveltyWeights, load_novelty_stats, normalize_percentile


XGBOOST_MODEL_PATH = MODELS_DIR / "xgboost_citation.pkl"
XGBOOST_AUX_PATH = MODELS_DIR / "xgboost_aux.json"


def build_training_frame(df: pd.DataFrame) -> pd.DataFrame:
    stats = load_novelty_stats()
    weights = NoveltyWeights()

    frame = df.copy()
    frame["rare_term_score"] = frame["abstract"].fillna("").map(get_rare_term_score)
    frame["cluster_distance_norm"] = frame["cluster_distance"].fillna(0.0).map(
        lambda x: normalize_percentile(
            float(x),
            stats["cluster_distance"]["p1"],
            stats["cluster_distance"]["p99"],
        )
    )
    frame["lof_norm"] = frame["lof_score"].fillna(0.0).map(
        lambda x: normalize_percentile(float(x), stats["lof_score"]["p1"], stats["lof_score"]["p99"])
    )
    frame["novelty_score"] = (
        (weights.alpha * frame["cluster_distance_norm"])
        + (weights.beta * frame["lof_norm"])
        + (weights.gamma * frame["rare_term_score"])
    ) * 100.0

    frame["year"] = pd.to_datetime(frame["published_date"], errors="coerce").dt.year.fillna(2020).astype(int)
    frame = frame[frame["citation_count"].notna()].copy()
    frame["target"] = np.log1p(frame["citation_count"].astype(float))
    return frame


def train_model(frame: pd.DataFrame) -> tuple[Pipeline, dict[str, float], np.ndarray]:
    feature_cols = [
        "novelty_score",
        "cluster_distance",
        "lof_score",
        "rare_term_score",
        "abstract_length",
        "author_count",
        "year",
        "cluster_id",
    ]

    X = frame[feature_cols]
    y = frame["target"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cluster_id", OneHotEncoder(handle_unknown="ignore"), ["cluster_id"]),
        ],
        remainder="passthrough",
    )

    model = XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=4,
    )

    pipeline = Pipeline([("pre", preprocessor), ("model", model)])

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring={
            "rmse": make_scorer(lambda yt, yp: root_mean_squared_error(yt, yp), greater_is_better=False),
            "r2": make_scorer(r2_score),
        },
    )

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    pipeline.fit(X_train, y_train)

    pred = pipeline.predict(X_test)
    residuals = y_test.to_numpy() - pred

    metrics = {
        "cv_rmse_mean": float(-np.mean(scores["test_rmse"])),
        "cv_r2_mean": float(np.mean(scores["test_r2"])),
    }
    return pipeline, metrics, residuals


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train XGBoost citation regressor")
    parser.add_argument("--input", default=str(PROCESSED_DIR / "papers_with_features.csv"))
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()

    df = pd.read_csv(args.input)
    frame = build_training_frame(df)

    pipeline, metrics, residuals = train_model(frame)

    save_pickle(XGBOOST_MODEL_PATH, pipeline)
    save_json(
        XGBOOST_AUX_PATH,
        {
            "residual_p25": float(np.percentile(residuals, 25)),
            "residual_p75": float(np.percentile(residuals, 75)),
            **metrics,
        },
    )

    logging.info("XGBoost CV RMSE: %.4f", metrics["cv_rmse_mean"])
    logging.info("XGBoost CV R2: %.4f", metrics["cv_r2_mean"])
    logging.info("Saved XGBoost model to %s", XGBOOST_MODEL_PATH)


if __name__ == "__main__":
    main()
