"""Pydantic v2 request and response schemas for ChurnGuard API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class CustomerInput(BaseModel):
    """Single customer feature payload for churn inference."""

    tenure_months: int = Field(
        ...,
        ge=1,
        le=72,
        description="Lama berlangganan pelanggan dalam bulan (1-72).",
    )
    monthly_charges: float = Field(
        ...,
        ge=20.0,
        le=150.0,
        description="Tagihan bulanan pelanggan dalam USD (20-150).",
    )
    total_charges: float = Field(
        ...,
        ge=0.0,
        description="Total akumulasi tagihan pelanggan (>= 0).",
    )
    contract_type: Literal["Month-to-month", "One year", "Two year"] = Field(
        ...,
        description="Jenis kontrak berlangganan pelanggan.",
    )
    payment_method: Literal[
        "Manual transfer", "Credit card", "Auto-debit", "E-wallet"
    ] = Field(
        ...,
        description="Metode pembayaran utama pelanggan.",
    )
    support_tickets: int = Field(
        ...,
        ge=0,
        le=10,
        description="Jumlah tiket keluhan ke customer support (0-10).",
    )
    login_freq_last_30d: int = Field(
        ...,
        ge=0,
        le=30,
        description="Frekuensi login pelanggan dalam 30 hari terakhir (0-30).",
    )
    days_since_last_activity: int = Field(
        ...,
        ge=0,
        le=60,
        description="Jumlah hari sejak aktivitas terakhir pelanggan (0-60).",
    )
    has_discount: int = Field(
        ...,
        ge=0,
        le=1,
        description="Status promo/diskon aktif (0 = Tidak, 1 = Ya).",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "tenure_months": 5,
                "monthly_charges": 112.5,
                "total_charges": 562.5,
                "contract_type": "Month-to-month",
                "payment_method": "Manual transfer",
                "support_tickets": 5,
                "login_freq_last_30d": 3,
                "days_since_last_activity": 28,
                "has_discount": 0,
            }
        }
    )


class RiskFactor(BaseModel):
    """Individual SHAP feature attribution for a customer prediction."""

    feature: str = Field(..., description="Nama fitur kanonik.")
    display_name: str = Field(..., description="Label fitur beserta nilai aktual pelanggan.")
    shap_value: float = Field(..., description="Nilai kontribusi SHAP bertanda (+/-).")
    direction: Literal["+", "-"] = Field(
        ...,
        description="'+' menaikkan risiko churn, '-' menurunkan risiko churn.",
    )
    impact_label: str = Field(
        ...,
        description="Deskripsi arah dampak terhadap risiko churn.",
    )


class PredictionResponse(BaseModel):
    """Single customer churn prediction with SHAP explainability and retention action."""

    churn_probability: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Probabilitas churn pelanggan (0-1).",
    )
    predicted_churn: bool = Field(
        ...,
        description="Keputusan biner churn berdasarkan optimal decision threshold.",
    )
    risk_tier: Literal["Low Risk", "Medium Risk", "High Risk"] = Field(
        ...,
        description="Kategori risiko: Low (<0.35), Medium (0.35-0.65), High (>=0.65).",
    )
    threshold_used: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Decision threshold optimal yang digunakan model aktif.",
    )
    top_risk_factors: list[RiskFactor] = Field(
        ...,
        min_length=1,
        max_length=3,
        description="3 fitur dengan kontribusi SHAP absolut terbesar.",
    )
    recommended_action: str = Field(
        ...,
        description="Rekomendasi aksi retensi spesifik berbasis faktor risiko teratas.",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "churn_probability": 0.8421,
                "predicted_churn": True,
                "risk_tier": "High Risk",
                "threshold_used": 0.512,
                "top_risk_factors": [
                    {
                        "feature": "support_tickets",
                        "display_name": "Jumlah Tiket Keluhan (5)",
                        "shap_value": 0.8921,
                        "direction": "+",
                        "impact_label": "Menaikkan risiko",
                    },
                    {
                        "feature": "contract_type",
                        "display_name": "Jenis Kontrak (Month-to-month)",
                        "shap_value": 0.6412,
                        "direction": "+",
                        "impact_label": "Menaikkan risiko",
                    },
                    {
                        "feature": "engagement_drop_flag",
                        "display_name": "Indikator Penurunan Aktivitas (Ya)",
                        "shap_value": 0.4835,
                        "direction": "+",
                        "impact_label": "Menaikkan risiko",
                    },
                ],
                "recommended_action": "Eskalasi prioritas ke tim Customer Support senior dalam 24 jam...",
            }
        }
    )


class BatchPredictionRequest(BaseModel):
    """Batch request wrapping a list of customers."""

    customers: list[CustomerInput] = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="Daftar pelanggan yang akan diprediksi secara massal.",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "customers": [
                    {
                        "tenure_months": 5,
                        "monthly_charges": 112.5,
                        "total_charges": 562.5,
                        "contract_type": "Month-to-month",
                        "payment_method": "Manual transfer",
                        "support_tickets": 5,
                        "login_freq_last_30d": 3,
                        "days_since_last_activity": 28,
                        "has_discount": 0,
                    },
                    {
                        "tenure_months": 54,
                        "monthly_charges": 62.0,
                        "total_charges": 3180.0,
                        "contract_type": "Two year",
                        "payment_method": "Auto-debit",
                        "support_tickets": 0,
                        "login_freq_last_30d": 22,
                        "days_since_last_activity": 2,
                        "has_discount": 1,
                    },
                ]
            }
        }
    )


class BatchPredictionResponse(BaseModel):
    """Batch prediction output with risk-tier aggregation."""

    total_customers: int = Field(..., ge=1)
    average_churn_probability: float = Field(..., ge=0.0, le=1.0)
    risk_tier_summary: dict[str, int] = Field(
        ...,
        description="Ringkasan jumlah pelanggan pada setiap risk tier.",
    )
    predictions: list[PredictionResponse]

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "total_customers": 2,
                "average_churn_probability": 0.4512,
                "risk_tier_summary": {
                    "Low Risk": 1,
                    "Medium Risk": 0,
                    "High Risk": 1,
                },
                "predictions": [],
            }
        }
    )


class HealthResponse(BaseModel):
    """Health check response describing service & active model readiness."""

    status: str
    model_name: str
    optimal_threshold: float
    model_loaded: bool
