"""Inference engine with SHAP local explainability and retention action mapping."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src.config import (
    CATEGORICAL_FEATURES,
    FEATURE_LABELS,
    HIGH_RISK_THRESHOLD,
    LOW_RISK_THRESHOLD,
    METRICS_PATH,
    MODEL_PATH,
    RAW_FEATURE_COLUMNS,
    TRAIN_SPLIT_PATH,
)

logger = logging.getLogger(__name__)

TREE_MODEL_TYPES = (XGBClassifier, RandomForestClassifier, GradientBoostingClassifier)


def classify_risk_tier(probability: float) -> str:
    """Map churn probability to business risk tier."""
    if probability < LOW_RISK_THRESHOLD:
        return "Low Risk"
    if probability < HIGH_RISK_THRESHOLD:
        return "Medium Risk"
    return "High Risk"


def _format_feature_display(feature: str, raw_value: Any) -> str:
    """Create readable Indonesian feature label with the customer's concrete value."""
    label = FEATURE_LABELS.get(feature, feature)
    if feature == "has_discount":
        val_str = "Ya" if int(raw_value) == 1 else "Tidak"
    elif feature == "engagement_drop_flag":
        val_str = "Ya" if int(raw_value) == 1 else "Tidak"
    elif feature in ("monthly_charges", "total_charges", "avg_monthly_spend"):
        val_str = f"${float(raw_value):,.2f}"
    elif feature == "complaint_rate":
        val_str = f"{float(raw_value):.2f}/bln"
    elif isinstance(raw_value, (int, np.integer)):
        val_str = str(int(raw_value))
    elif isinstance(raw_value, (float, np.floating)):
        val_str = f"{float(raw_value):.2f}"
    else:
        val_str = str(raw_value)
    return f"{label} ({val_str})"


def _map_recommended_action(
    risk_tier: str,
    grouped_shap: dict[str, float],
    row_engineered: dict[str, Any],
) -> str:
    """Map the dominant churn risk driver to a targeted retention playbook."""
    positive_drivers = sorted(
        [(feat, val) for feat, val in grouped_shap.items() if val > 0],
        key=lambda item: item[1],
        reverse=True,
    )

    if risk_tier == "Low Risk":
        if positive_drivers and positive_drivers[0][1] >= 0.25:
            top_feat = positive_drivers[0][0]
            if top_feat in ("support_tickets", "complaint_rate"):
                return (
                    "Risiko rendah, namun pantau kualitas layanan dengan survei kepuasan "
                    "singkat pasca-tiket keluhan untuk menjaga loyalitas."
                )
        return (
            "Pelanggan berada pada kondisi stabil. Pertahankan keterikatan melalui "
            "program loyalitas, apresiasi pelanggan, atau penawaran upsell fitur relevan."
        )

    primary_driver = (
        positive_drivers[0][0]
        if positive_drivers
        else max(grouped_shap.items(), key=lambda item: abs(item[1]))[0]
    )

    if primary_driver in ("support_tickets", "complaint_rate"):
        tickets = int(row_engineered.get("support_tickets", 0))
        return (
            f"Eskalasi prioritas ke tim Customer Support senior dalam 24 jam (tercatat {tickets} tiket keluhan). "
            "Jadwalkan panggilan penyelesaian masalah dan berikan kompensasi kredit pemulihan layanan."
        )

    if primary_driver == "contract_type":
        contract = row_engineered.get("contract_type", "Month-to-month")
        return (
            f"Pelanggan menggunakan kontrak {contract}. Tawarkan promo migrasi ke kontrak tahunan "
            "(diskon 15% atau gratis 1 bulan berlangganan) untuk mengunci retensi jangka panjang."
        )

    if primary_driver in (
        "days_since_last_activity",
        "login_freq_last_30d",
        "engagement_drop_flag",
    ):
        days_inactive = int(row_engineered.get("days_since_last_activity", 0))
        return (
            f"Terdeteksi penurunan aktivitas akun ({days_inactive} hari tanpa aktivitas). "
            "Kirim kampanye re-engagement terpersonalisasi dengan insentif cashback atau akses fitur premium 14 hari."
        )

    if primary_driver in (
        "monthly_charges",
        "avg_monthly_spend",
        "total_charges",
        "has_discount",
    ):
        return (
            "Terindikasi sensitivitas harga/tagihan bulanan. Tawarkan diskon retensi terarah 10–15%, "
            "opsi penyesuaian paket (right-sizing), atau bundling manfaat tambahan."
        )

    if primary_driver == "payment_method":
        return (
            "Permudah perpanjangan layanan dengan menawarkan insentif potongan tagihan untuk "
            "beralih ke metode pembayaran otomatis (Auto-debit atau E-wallet)."
        )

    if primary_driver == "tenure_months":
        return (
            "Pelanggan masih berada pada fase awal berlangganan. Aktifkan sesi onboarding concierge "
            "dan panduan optimalisasi fitur agar nilai layanan segera terasa."
        )

    return (
        "Hubungi pelanggan secara proaktif melalui tim retensi untuk mengevaluasi kebutuhan "
        "layanan serta menawarkan paket penyesuaian yang lebih sesuai."
    )


class ChurnPredictor:
    """Loads trained churn pipeline & metrics and serves predictions with SHAP explanations."""

    def __init__(
        self,
        model_path: Path | str = MODEL_PATH,
        metrics_path: Path | str = METRICS_PATH,
    ) -> None:
        self.model_path = Path(model_path)
        self.metrics_path = Path(metrics_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {self.model_path}. Run `python -m src.train` first."
            )
        if not self.metrics_path.exists():
            raise FileNotFoundError(
                f"Metrics artifact not found at {self.metrics_path}. Run `python -m src.train` first."
            )

        self.pipeline = joblib.load(self.model_path)
        with self.metrics_path.open("r", encoding="utf-8") as fh:
            self.metrics: dict[str, Any] = json.load(fh)

        self.best_model_name: str = str(self.metrics.get("best_model", "Unknown"))
        self.optimal_threshold: float = float(self.metrics.get("optimal_threshold", 0.5))

        self.feature_engineer = self.pipeline.named_steps["feature_engineer"]
        self.preprocessor = self.pipeline.named_steps["preprocessor"]
        self.classifier = self.pipeline.named_steps["classifier"]
        self.transformed_feature_names: list[str] = list(
            self.preprocessor.get_feature_names_out()
        )
        self.explainer, self.explainer_type = self._init_explainer()

    def _init_explainer(self) -> tuple[Any, str]:
        """Initialize TreeExplainer for tree models, falling back to LinearExplainer or coefficients."""
        if isinstance(self.classifier, TREE_MODEL_TYPES):
            try:
                explainer = shap.TreeExplainer(self.classifier)
                return explainer, "tree"
            except Exception as exc:
                logger.warning("TreeExplainer init failed (%s); falling back.", exc)

        if isinstance(self.classifier, LogisticRegression) or hasattr(self.classifier, "coef_"):
            try:
                background = None
                if TRAIN_SPLIT_PATH.exists():
                    train_sample = pd.read_csv(TRAIN_SPLIT_PATH)[RAW_FEATURE_COLUMNS].head(200)
                    background = self.preprocessor.transform(
                        self.feature_engineer.transform(train_sample)
                    )
                if background is None:
                    n_features = len(self.transformed_feature_names)
                    background = np.zeros((1, n_features))
                masker = shap.maskers.Independent(background)
                explainer = shap.LinearExplainer(self.classifier, masker=masker)
                return explainer, "linear"
            except Exception as exc:
                logger.warning(
                    "LinearExplainer init failed (%s); falling back to linear coefficients.",
                    exc,
                )
                return None, "coef"

        return None, "none"

    @staticmethod
    def _extract_positive_class_shap(raw_shap: Any, n_rows: int, n_features: int) -> np.ndarray:
        """Normalize SHAP outputs across tree/linear explainers into shape (n_rows, n_features)."""
        if isinstance(raw_shap, shap.Explanation):
            values = np.asarray(raw_shap.values)
        elif isinstance(raw_shap, list):
            # Older SHAP versions return [class_0_array, class_1_array] for binary classifiers
            values = np.asarray(raw_shap[1] if len(raw_shap) > 1 else raw_shap[0])
        else:
            values = np.asarray(raw_shap)

        if values.ndim == 3:
            # Newer SHAP versions for RandomForest return (n_rows, n_features, 2)
            values = values[:, :, 1]
        elif values.ndim == 1:
            values = values.reshape(n_rows, n_features)

        return values.astype(float)

    def _compute_shap_matrix(self, X_transformed: np.ndarray) -> np.ndarray:
        n_rows, n_features = X_transformed.shape
        if self.explainer is not None and self.explainer_type in ("tree", "linear"):
            try:
                raw_shap = self.explainer.shap_values(X_transformed)
                return self._extract_positive_class_shap(raw_shap, n_rows, n_features)
            except Exception as exc:
                logger.warning("SHAP computation failed (%s); using fallback.", exc)

        if hasattr(self.classifier, "coef_"):
            coefs = np.asarray(self.classifier.coef_).reshape(-1)
            return X_transformed * coefs

        if hasattr(self.classifier, "feature_importances_"):
            importances = np.asarray(self.classifier.feature_importances_).reshape(-1)
            return X_transformed * importances

        return np.zeros((n_rows, n_features), dtype=float)

    def _canonical_feature_name(self, transformed_name: str) -> str:
        for cat in CATEGORICAL_FEATURES:
            prefix = f"{cat}_"
            if transformed_name.startswith(prefix):
                return cat
        return transformed_name

    def _group_shap_by_feature(self, shap_row: np.ndarray) -> dict[str, float]:
        grouped: dict[str, float] = {}
        for feat_name, val in zip(self.transformed_feature_names, shap_row):
            canonical = self._canonical_feature_name(feat_name)
            grouped[canonical] = grouped.get(canonical, 0.0) + float(val)
        return grouped

    def predict_batch(self, customers: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Generate churn probabilities, risk tiers, SHAP risk factors, and actions for a batch."""
        if not customers:
            return []

        df_raw = pd.DataFrame(customers)[RAW_FEATURE_COLUMNS]
        df_engineered = self.feature_engineer.transform(df_raw)
        X_transformed = self.preprocessor.transform(df_engineered)

        probabilities = self.classifier.predict_proba(X_transformed)[:, 1]
        shap_matrix = self._compute_shap_matrix(X_transformed)

        results: list[dict[str, Any]] = []
        for idx in range(len(customers)):
            prob = round(float(probabilities[idx]), 4)
            predicted_churn = bool(prob >= self.optimal_threshold)
            risk_tier = classify_risk_tier(prob)

            grouped_shap = self._group_shap_by_feature(shap_matrix[idx])
            row_eng_dict = df_engineered.iloc[idx].to_dict()

            sorted_factors = sorted(
                grouped_shap.items(),
                key=lambda item: abs(item[1]),
                reverse=True,
            )[:3]

            top_risk_factors = []
            for feat_name, shap_val in sorted_factors:
                direction = "+" if shap_val >= 0 else "-"
                impact_label = (
                    "Menaikkan risiko" if direction == "+" else "Menurunkan risiko"
                )
                top_risk_factors.append(
                    {
                        "feature": feat_name,
                        "display_name": _format_feature_display(
                            feat_name, row_eng_dict.get(feat_name)
                        ),
                        "shap_value": round(float(shap_val), 4),
                        "direction": direction,
                        "impact_label": impact_label,
                    }
                )

            recommended_action = _map_recommended_action(
                risk_tier=risk_tier,
                grouped_shap=grouped_shap,
                row_engineered=row_eng_dict,
            )

            results.append(
                {
                    "churn_probability": prob,
                    "predicted_churn": predicted_churn,
                    "risk_tier": risk_tier,
                    "threshold_used": self.optimal_threshold,
                    "top_risk_factors": top_risk_factors,
                    "recommended_action": recommended_action,
                }
            )

        return results

    def predict_one(self, customer: dict[str, Any]) -> dict[str, Any]:
        """Predict churn risk and explainability output for a single customer."""
        return self.predict_batch([customer])[0]
