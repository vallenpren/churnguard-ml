"""Unit tests for ChurnGuard feature engineering and preprocessing pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import pytest

from src.preprocess import FeatureEngineer, build_preprocessor


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "tenure_months": 4,
                "monthly_charges": 100.0,
                "total_charges": 400.0,
                "contract_type": "Month-to-month",
                "payment_method": "Manual transfer",
                "support_tickets": 6,
                "login_freq_last_30d": 4,
                "days_since_last_activity": 21,
                "has_discount": 0,
            },
            {
                "tenure_months": 0,  # Edge case: division guard max(tenure, 1)
                "monthly_charges": 60.0,
                "total_charges": 60.0,
                "contract_type": "One year",
                "payment_method": "Credit card",
                "support_tickets": 2,
                "login_freq_last_30d": 5,  # Above 4 -> flag should be 0
                "days_since_last_activity": 30,
                "has_discount": 1,
            },
            {
                "tenure_months": 20,
                "monthly_charges": 80.0,
                "total_charges": 1500.0,
                "contract_type": "Two year",
                "payment_method": "Auto-debit",
                "support_tickets": 1,
                "login_freq_last_30d": 2,
                "days_since_last_activity": 20,  # Below 21 -> flag should be 0
                "has_discount": 1,
            },
        ]
    )


def test_feature_engineer_creates_expected_columns_and_values(sample_df: pd.DataFrame) -> None:
    original_cols = list(sample_df.columns)
    fe = FeatureEngineer()
    transformed = fe.fit_transform(sample_df)

    # Ensure caller DataFrame was not mutated
    assert list(sample_df.columns) == original_cols

    # Verify avg_monthly_spend = total_charges / max(tenure_months, 1)
    assert transformed.loc[0, "avg_monthly_spend"] == pytest.approx(100.0)
    assert transformed.loc[1, "avg_monthly_spend"] == pytest.approx(60.0)
    assert transformed.loc[2, "avg_monthly_spend"] == pytest.approx(75.0)

    # Verify complaint_rate = support_tickets / max(tenure_months, 1)
    assert transformed.loc[0, "complaint_rate"] == pytest.approx(1.5)
    assert transformed.loc[1, "complaint_rate"] == pytest.approx(2.0)
    assert transformed.loc[2, "complaint_rate"] == pytest.approx(0.05)

    # Verify engagement_drop_flag boundary conditions
    assert transformed.loc[0, "engagement_drop_flag"] == 1
    assert transformed.loc[1, "engagement_drop_flag"] == 0
    assert transformed.loc[2, "engagement_drop_flag"] == 0


def test_preprocessor_handles_unknown_categories(sample_df: pd.DataFrame) -> None:
    fe = FeatureEngineer()
    preprocessor = build_preprocessor()

    train_eng = fe.fit_transform(sample_df)
    X_train_proc = preprocessor.fit_transform(train_eng)

    unseen_df = pd.DataFrame(
        [
            {
                "tenure_months": 12,
                "monthly_charges": 75.0,
                "total_charges": 900.0,
                "contract_type": "Enterprise Lifetime",  # Unknown category
                "payment_method": "Cryptocurrency",  # Unknown category
                "support_tickets": 1,
                "login_freq_last_30d": 10,
                "days_since_last_activity": 5,
                "has_discount": 1,
            }
        ]
    )
    unseen_eng = fe.transform(unseen_df)
    X_unseen_proc = preprocessor.transform(unseen_eng)

    assert X_unseen_proc.shape == (1, X_train_proc.shape[1])
    assert np.all(np.isfinite(X_unseen_proc))

    # All one-hot encoded categorical columns should be 0 for unseen categories
    feature_names = list(preprocessor.get_feature_names_out())
    cat_indices = [
        idx
        for idx, name in enumerate(feature_names)
        if name.startswith("contract_type_") or name.startswith("payment_method_")
    ]
    assert np.all(X_unseen_proc[0, cat_indices] == 0.0)


def test_preprocessor_imputes_missing_values(sample_df: pd.DataFrame) -> None:
    fe = FeatureEngineer()
    preprocessor = build_preprocessor()

    train_eng = fe.fit_transform(sample_df)
    preprocessor.fit(train_eng)

    missing_df = sample_df.iloc[[0]].copy()
    missing_df.loc[0, "monthly_charges"] = np.nan
    missing_df.loc[0, "contract_type"] = None

    transformed = preprocessor.transform(fe.transform(missing_df))
    assert not np.isnan(transformed).any()
