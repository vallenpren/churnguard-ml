"""Feature engineering and preprocessing pipeline components for ChurnGuard."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Custom scikit-learn transformer creating domain-specific churn features.

    Engineered features:
    - avg_monthly_spend: total_charges / max(tenure_months, 1)
    - complaint_rate: support_tickets / max(tenure_months, 1)
    - engagement_drop_flag: 1 if days_since_last_activity >= 21 and
      login_freq_last_30d <= 4, else 0
    """

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "FeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        df = X.copy()

        tenure_safe = np.maximum(
            pd.to_numeric(df["tenure_months"], errors="coerce").fillna(1.0),
            1.0,
        )
        total_charges = pd.to_numeric(df["total_charges"], errors="coerce")
        support_tickets = pd.to_numeric(df["support_tickets"], errors="coerce")
        days_inactive = pd.to_numeric(df["days_since_last_activity"], errors="coerce")
        login_freq = pd.to_numeric(df["login_freq_last_30d"], errors="coerce")

        df["avg_monthly_spend"] = total_charges / tenure_safe
        df["complaint_rate"] = support_tickets / tenure_safe
        df["engagement_drop_flag"] = (
            (days_inactive >= 21) & (login_freq <= 4)
        ).astype(int)

        return df

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.array(NUMERIC_FEATURES + CATEGORICAL_FEATURES, dtype=object)


def build_preprocessor() -> ColumnTransformer:
    """Build ColumnTransformer for numeric and categorical features."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor
