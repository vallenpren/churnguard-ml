"""Synthetic dataset generator for ChurnGuard.

Generates a realistic 5,000-row subscription/e-commerce customer churn dataset
(~24% imbalanced churn ratio) with coherent behavioral and billing correlations.
Only writes to disk if the target CSV does not already exist so real datasets
(e.g. Kaggle Telco/E-commerce churn) can be dropped in seamlessly.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    CONTRACT_TYPES,
    N_SYNTHETIC_ROWS,
    PAYMENT_METHODS,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TARGET_CHURN_RATE,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _calibrate_intercept(linear_score: np.ndarray, target_rate: float) -> float:
    """Find intercept via bisection so mean(sigmoid(score + intercept)) ~= target_rate."""
    low, high = -10.0, 10.0
    for _ in range(50):
        mid = 0.5 * (low + high)
        mean_prob = float(_sigmoid(linear_score + mid).mean())
        if mean_prob < target_rate:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def create_synthetic_dataframe(
    n_samples: int = N_SYNTHETIC_ROWS,
    random_state: int = RANDOM_STATE,
    target_churn_rate: float = TARGET_CHURN_RATE,
) -> pd.DataFrame:
    """Build a synthetic customer churn DataFrame with realistic risk signals."""
    rng = np.random.default_rng(random_state)

    # Contract type distribution: more month-to-month customers
    contract_type = rng.choice(
        CONTRACT_TYPES,
        size=n_samples,
        p=[0.54, 0.25, 0.21],
    )

    # Tenure correlates realistically with contract commitment
    tenure_months = np.empty(n_samples, dtype=int)
    m2m_mask = contract_type == "Month-to-month"
    one_yr_mask = contract_type == "One year"
    two_yr_mask = contract_type == "Two year"

    tenure_months[m2m_mask] = np.clip(
        rng.gamma(shape=2.0, scale=8.5, size=m2m_mask.sum()).astype(int) + 1,
        1,
        72,
    )
    tenure_months[one_yr_mask] = np.clip(
        rng.normal(loc=30, scale=14, size=one_yr_mask.sum()).astype(int),
        6,
        72,
    )
    tenure_months[two_yr_mask] = np.clip(
        rng.normal(loc=48, scale=15, size=two_yr_mask.sum()).astype(int),
        12,
        72,
    )

    # Monthly charges ($20 - $150)
    monthly_charges = np.round(
        np.clip(rng.normal(loc=78.0, scale=28.0, size=n_samples), 20.0, 150.0),
        2,
    )

    # Discount status (more frequent on annual contracts or higher tiers)
    discount_prob = np.where(
        two_yr_mask,
        0.55,
        np.where(one_yr_mask, 0.42, 0.25),
    )
    has_discount = rng.binomial(1, discount_prob).astype(int)

    # Total charges follows tenure * monthly_charges with realistic billing noise & discount effect
    effective_multiplier = np.where(has_discount == 1, 0.92, 1.0) * rng.normal(
        loc=1.0, scale=0.06, size=n_samples
    )
    total_charges = np.round(
        np.maximum(tenure_months * monthly_charges * effective_multiplier, monthly_charges),
        2,
    )

    # Payment method
    payment_method = rng.choice(
        PAYMENT_METHODS,
        size=n_samples,
        p=[0.30, 0.25, 0.25, 0.20],
    )

    # Behavioral engagement features
    # Latent dissatisfaction/disengagement factor to induce realistic cross-feature correlation
    latent_friction = rng.normal(0.0, 1.0, size=n_samples)

    support_lambda = np.clip(
        1.2 + 0.9 * np.maximum(latent_friction, 0.0) + 0.5 * m2m_mask.astype(float),
        0.2,
        6.5,
    )
    support_tickets = np.clip(rng.poisson(lam=support_lambda), 0, 10).astype(int)

    base_login = 15.0 - 4.5 * latent_friction + 2.5 * two_yr_mask.astype(float)
    login_freq_last_30d = np.clip(
        rng.normal(loc=base_login, scale=6.0).round().astype(int),
        0,
        30,
    )

    base_inactivity = (
        16.0
        + 10.0 * latent_friction
        - 0.65 * login_freq_last_30d
        + 4.0 * m2m_mask.astype(float)
    )
    days_since_last_activity = np.clip(
        rng.normal(loc=base_inactivity, scale=10.0).round().astype(int),
        0,
        60,
    )

    # Engineered signals contributing to true churn probability
    # Combines linear factors with realistic non-linear subscription churn mechanics
    complaint_rate = support_tickets / np.maximum(tenure_months, 1)
    engagement_drop = (
        (days_since_last_activity >= 21) & (login_freq_last_30d <= 4)
    ).astype(float)

    # Non-linear behavioral & billing interactions typical in SaaS / e-commerce churn
    early_tenure_hazard = np.exp(-tenure_months / 7.5)
    ticket_burst = np.where(support_tickets >= 4, 1.45, np.where(support_tickets >= 2, 0.35, -0.45))
    price_shock_m2m = (
        (monthly_charges >= 95.0) & m2m_mask & (has_discount == 0)
    ).astype(float)
    dormant_high_bill = (
        (days_since_last_activity >= 25) & (monthly_charges >= 85.0)
    ).astype(float)
    manual_short_tenure = (
        (payment_method == "Manual transfer") & (tenure_months <= 12)
    ).astype(float)
    loyal_active_shield = (
        (tenure_months >= 24) & (login_freq_last_30d >= 14) & (support_tickets <= 1)
    ).astype(float)
    early_high_complaints = (
        (tenure_months <= 6) & (support_tickets >= 3)
    ).astype(float)

    log_odds = (
        0.95 * m2m_mask.astype(float)
        - 0.35 * one_yr_mask.astype(float)
        - 1.25 * two_yr_mask.astype(float)
        + 0.40 * (payment_method == "Manual transfer").astype(float)
        - 0.35 * (payment_method == "Auto-debit").astype(float)
        + 0.25 * support_tickets
        + ticket_burst
        + 1.10 * np.minimum(complaint_rate, 3.0)
        + 0.035 * days_since_last_activity
        - 0.085 * login_freq_last_30d
        + 1.35 * engagement_drop
        + 1.65 * early_tenure_hazard
        + 0.010 * (monthly_charges - 75.0)
        - 0.35 * has_discount
        + 1.35 * price_shock_m2m
        + 1.10 * dormant_high_bill
        + 0.95 * manual_short_tenure
        + 1.25 * early_high_complaints
        - 1.20 * loyal_active_shield
        + rng.normal(0.0, 0.55, size=n_samples)
    )

    intercept = _calibrate_intercept(log_odds, target_churn_rate)
    churn_prob = _sigmoid(log_odds + intercept)
    churn = rng.binomial(1, churn_prob).astype(int)

    df = pd.DataFrame(
        {
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "contract_type": contract_type,
            "payment_method": payment_method,
            "support_tickets": support_tickets,
            "login_freq_last_30d": login_freq_last_30d,
            "days_since_last_activity": days_since_last_activity,
            "has_discount": has_discount,
            "churn": churn,
        }
    )
    return df


def generate_and_save_dataset(
    output_path: Path = RAW_DATA_PATH,
    n_samples: int = N_SYNTHETIC_ROWS,
    random_state: int = RANDOM_STATE,
    force: bool = False,
) -> Path:
    """Save synthetic churn dataset to CSV only if it does not already exist."""
    output_path = Path(output_path)
    if output_path.exists() and not force:
        logger.info(
            "Dataset already exists at %s. Skipping generation to preserve existing data.",
            output_path,
        )
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = create_synthetic_dataframe(
        n_samples=n_samples,
        random_state=random_state,
    )
    df.to_csv(output_path, index=False)

    churn_rate = df["churn"].mean() * 100.0
    logger.info(
        "Generated %d customer records (churn rate: %.2f%%) -> %s",
        len(df),
        churn_rate,
        output_path,
    )
    return output_path


if __name__ == "__main__":
    generate_and_save_dataset()
