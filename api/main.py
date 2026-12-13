"""FastAPI REST service for ChurnGuard."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    CustomerInput,
    HealthResponse,
    PredictionResponse,
)
from src.predict import ChurnPredictor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the trained churn pipeline and metadata once during API startup."""
    logger.info("Starting ChurnGuard API and loading ChurnPredictor artifacts...")
    app.state.predictor = ChurnPredictor()
    logger.info(
        "Loaded model '%s' (optimal threshold=%.4f, explainer=%s)",
        app.state.predictor.best_model_name,
        app.state.predictor.optimal_threshold,
        app.state.predictor.explainer_type,
    )
    yield
    logger.info("Shutting down ChurnGuard API...")


app = FastAPI(
    title="ChurnGuard API",
    description=(
        "Customer Churn Prediction & Retention Engine REST API powered by "
        "scikit-learn, XGBoost, and SHAP explainability."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_predictor(request: Request) -> ChurnPredictor:
    predictor: ChurnPredictor | None = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Model predictor is not initialized.",
        )
    return predictor


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(request: Request) -> HealthResponse:
    """Return service health status and active ML model metadata."""
    predictor = _get_predictor(request)
    return HealthResponse(
        status="ok",
        model_name=predictor.best_model_name,
        optimal_threshold=predictor.optimal_threshold,
        model_loaded=True,
    )


@app.get("/metrics", tags=["Model Evaluation"])
def get_metrics(request: Request) -> dict[str, Any]:
    """Return full evaluation metrics and model comparison from models/metrics.json."""
    predictor = _get_predictor(request)
    return predictor.metrics


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict_single(payload: CustomerInput, request: Request) -> PredictionResponse:
    """Predict churn probability, risk tier, top SHAP drivers, and retention action."""
    predictor = _get_predictor(request)
    result = predictor.predict_one(payload.model_dump())
    return PredictionResponse(**result)


@app.post("/predict-batch", response_model=BatchPredictionResponse, tags=["Inference"])
def predict_batch(
    payload: BatchPredictionRequest,
    request: Request,
) -> BatchPredictionResponse:
    """Run batch churn predictions and return risk-tier summary counts."""
    predictor = _get_predictor(request)
    customer_dicts = [customer.model_dump() for customer in payload.customers]
    predictions = predictor.predict_batch(customer_dicts)

    tier_counts = {"Low Risk": 0, "Medium Risk": 0, "High Risk": 0}
    total_prob = 0.0
    for pred in predictions:
        tier_counts[pred["risk_tier"]] = tier_counts.get(pred["risk_tier"], 0) + 1
        total_prob += pred["churn_probability"]

    avg_prob = round(total_prob / len(predictions), 4)
    return BatchPredictionResponse(
        total_customers=len(predictions),
        average_churn_probability=avg_prob,
        risk_tier_summary=tier_counts,
        predictions=[PredictionResponse(**pred) for pred in predictions],
    )
