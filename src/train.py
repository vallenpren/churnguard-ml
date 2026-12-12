"""Model training, 5-fold cross-validation, threshold tuning, and artifact persistence."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import (
    CV_FOLDS,
    METRICS_PATH,
    MODEL_PATH,
    RANDOM_STATE,
    RAW_DATA_PATH,
    RAW_FEATURE_COLUMNS,
    TARGET_COL,
    TEST_SIZE,
    TEST_SPLIT_PATH,
    TRAIN_SPLIT_PATH,
)
from src.preprocess import FeatureEngineer, build_preprocessor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _build_candidate_models(scale_pos_weight: float) -> dict[str, Any]:
    """Instantiate candidate classifiers configured for imbalanced classification."""
    return {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=10,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=3,
            min_child_weight=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def _make_pipeline(classifier: Any) -> Pipeline:
    return Pipeline(
        steps=[
            ("feature_engineer", FeatureEngineer()),
            ("preprocessor", build_preprocessor()),
            ("classifier", classifier),
        ]
    )


def _compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
    }


def optimize_decision_threshold(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    min_recall: float = 0.60,
) -> tuple[float, dict[str, float]]:
    """Find the F1-optimal probability threshold along the Precision-Recall curve.

    Uses a recall floor (`min_recall`) when feasible so churn retention campaigns
    catch a strong share of actual churners without sacrificing precision.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    # precision_recall_curve returns len(thresholds) == len(precisions) - 1
    precisions_t = precisions[:-1]
    recalls_t = recalls[:-1]

    f1_scores = np.divide(
        2 * precisions_t * recalls_t,
        precisions_t + recalls_t,
        out=np.zeros_like(precisions_t),
        where=(precisions_t + recalls_t) > 0,
    )

    valid_mask = recalls_t >= min_recall
    if np.any(valid_mask):
        candidate_indices = np.where(valid_mask)[0]
        best_idx = candidate_indices[int(np.argmax(f1_scores[candidate_indices]))]
    else:
        best_idx = int(np.argmax(f1_scores))

    optimal_threshold = round(float(thresholds[best_idx]), 4)
    oof_stats = {
        "oof_precision": round(float(precisions_t[best_idx]), 4),
        "oof_recall": round(float(recalls_t[best_idx]), 4),
        "oof_f1": round(float(f1_scores[best_idx]), 4),
    }
    return optimal_threshold, oof_stats


def train_and_evaluate(
    data_path: Path = RAW_DATA_PATH,
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
) -> dict[str, Any]:
    """Train, cross-validate, optimize threshold, and save the best churn pipeline."""
    data_path = Path(data_path)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {data_path}. Run `python -m src.generate_data` first."
        )

    df = pd.read_csv(data_path)
    X = df[RAW_FEATURE_COLUMNS].copy()
    y = df[TARGET_COL].astype(int).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    # Persist processed splits for reproducibility and notebook inspection
    TRAIN_SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([X_train, y_train], axis=1).to_csv(TRAIN_SPLIT_PATH, index=False)
    pd.concat([X_test, y_test], axis=1).to_csv(TEST_SPLIT_PATH, index=False)

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = round(float(neg_count / max(pos_count, 1)), 4)
    logger.info(
        "Dataset split -> Train: %d rows (churn: %.2f%%), Test: %d rows (churn: %.2f%%), scale_pos_weight: %.4f",
        len(X_train),
        y_train.mean() * 100.0,
        len(X_test),
        y_test.mean() * 100.0,
        scale_pos_weight,
    )

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
    }

    candidates = _build_candidate_models(scale_pos_weight=scale_pos_weight)
    models_summary: dict[str, Any] = {}
    fitted_pipelines: dict[str, Pipeline] = {}

    for model_name, estimator in candidates.items():
        logger.info("Evaluating %s with Stratified %d-Fold CV...", model_name, CV_FOLDS)
        pipeline = _make_pipeline(estimator)

        cv_results = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
        )

        cv_metrics = {
            metric_key: round(float(np.mean(cv_results[f"test_{metric_key}"])), 4)
            for metric_key in scoring
        }
        cv_std = {
            metric_key: round(float(np.std(cv_results[f"test_{metric_key}"])), 4)
            for metric_key in scoring
        }

        pipeline.fit(X_train, y_train)
        y_test_prob = pipeline.predict_proba(X_test)[:, 1]
        test_metrics = _compute_classification_metrics(y_test, y_test_prob, threshold=0.5)

        models_summary[model_name] = {
            "cv_metrics": cv_metrics,
            "cv_std": cv_std,
            "test_metrics": test_metrics,
        }
        fitted_pipelines[model_name] = pipeline

        logger.info(
            "%s -> CV PR-AUC: %.4f | CV ROC-AUC: %.4f | Test PR-AUC: %.4f | Test F1@0.5: %.4f",
            model_name,
            cv_metrics["pr_auc"],
            cv_metrics["roc_auc"],
            test_metrics["pr_auc"],
            test_metrics["f1"],
        )

    # Select best model based on CV PR-AUC (primary metric for imbalanced churn), tie-broken by CV ROC-AUC
    best_model_name = max(
        models_summary.keys(),
        key=lambda name: (
            models_summary[name]["cv_metrics"]["pr_auc"],
            models_summary[name]["cv_metrics"]["roc_auc"],
        ),
    )
    best_pipeline = fitted_pipelines[best_model_name]

    # Optimize decision threshold using out-of-fold probabilities on training set (zero test leakage)
    logger.info("Optimizing decision threshold for best model: %s", best_model_name)
    oof_pipeline = _make_pipeline(_build_candidate_models(scale_pos_weight)[best_model_name])
    oof_probs = cross_val_predict(
        oof_pipeline,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]

    optimal_threshold, oof_threshold_metrics = optimize_decision_threshold(y_train, oof_probs)

    best_test_probs = best_pipeline.predict_proba(X_test)[:, 1]
    best_test_metrics_optimal = _compute_classification_metrics(
        y_test, best_test_probs, threshold=optimal_threshold
    )
    best_test_preds = (best_test_probs >= optimal_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, best_test_preds).ravel()

    logger.info(
        "Best Model: %s | Optimal Threshold: %.4f | Test F1@opt: %.4f | Test Recall@opt: %.4f | Test Precision@opt: %.4f",
        best_model_name,
        optimal_threshold,
        best_test_metrics_optimal["f1"],
        best_test_metrics_optimal["recall"],
        best_test_metrics_optimal["precision"],
    )

    model_path = Path(model_path)
    metrics_path = Path(metrics_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_pipeline, model_path)

    metrics_payload: dict[str, Any] = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "total_rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "churn_rate": round(float(y.mean()), 4),
            "scale_pos_weight": scale_pos_weight,
            "cv_folds": CV_FOLDS,
        },
        "selection_criterion": "Stratified 5-Fold CV PR-AUC",
        "best_model": best_model_name,
        "optimal_threshold": optimal_threshold,
        "threshold_optimization": {
            "strategy": "Out-of-fold Precision-Recall curve F1 maximization (recall >= 0.60)",
            **oof_threshold_metrics,
        },
        "best_model_test_at_optimal_threshold": {
            **best_test_metrics_optimal,
            "confusion_matrix": {
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            },
        },
        "models": models_summary,
    }

    with metrics_path.open("w", encoding="utf-8") as fh:
        json.dump(metrics_payload, fh, indent=2)

    logger.info("Saved best pipeline -> %s", model_path)
    logger.info("Saved evaluation metrics -> %s", metrics_path)
    return metrics_payload


if __name__ == "__main__":
    train_and_evaluate()
