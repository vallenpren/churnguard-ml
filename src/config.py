"""Central configuration for paths, features, and modeling constants."""

from pathlib import Path

# Project paths
ROOT_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = ROOT_DIR / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
RAW_DATA_PATH: Path = RAW_DATA_DIR / "churn_data.csv"
TRAIN_SPLIT_PATH: Path = PROCESSED_DATA_DIR / "train.csv"
TEST_SPLIT_PATH: Path = PROCESSED_DATA_DIR / "test.csv"

MODELS_DIR: Path = ROOT_DIR / "models"
MODEL_PATH: Path = MODELS_DIR / "churn_pipeline.joblib"
METRICS_PATH: Path = MODELS_DIR / "metrics.json"

# Reproducibility & evaluation settings
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2
CV_FOLDS: int = 5
N_SYNTHETIC_ROWS: int = 5000
TARGET_CHURN_RATE: float = 0.24

# Target and feature schema
TARGET_COL: str = "churn"

RAW_NUMERIC_FEATURES: list[str] = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "support_tickets",
    "login_freq_last_30d",
    "days_since_last_activity",
    "has_discount",
]

CATEGORICAL_FEATURES: list[str] = [
    "contract_type",
    "payment_method",
]

ENGINEERED_FEATURES: list[str] = [
    "avg_monthly_spend",
    "complaint_rate",
    "engagement_drop_flag",
]

RAW_FEATURE_COLUMNS: list[str] = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "contract_type",
    "payment_method",
    "support_tickets",
    "login_freq_last_30d",
    "days_since_last_activity",
    "has_discount",
]

NUMERIC_FEATURES: list[str] = RAW_NUMERIC_FEATURES + ENGINEERED_FEATURES

# Allowed categorical domains
CONTRACT_TYPES: list[str] = ["Month-to-month", "One year", "Two year"]
PAYMENT_METHODS: list[str] = [
    "Manual transfer",
    "Credit card",
    "Auto-debit",
    "E-wallet",
]

# Risk tier thresholds
LOW_RISK_THRESHOLD: float = 0.35
HIGH_RISK_THRESHOLD: float = 0.65

# Human-readable labels for explainability & UI
FEATURE_LABELS: dict[str, str] = {
    "tenure_months": "Lama Berlangganan (Bulan)",
    "monthly_charges": "Tagihan Bulanan",
    "total_charges": "Total Akumulasi Tagihan",
    "contract_type": "Jenis Kontrak",
    "payment_method": "Metode Pembayaran",
    "support_tickets": "Jumlah Tiket Keluhan",
    "login_freq_last_30d": "Frekuensi Login (30 Hari)",
    "days_since_last_activity": "Hari Sejak Aktivitas Terakhir",
    "has_discount": "Status Diskon Aktif",
    "avg_monthly_spend": "Rata-rata Pengeluaran Bulanan",
    "complaint_rate": "Rasio Keluhan per Bulan",
    "engagement_drop_flag": "Indikator Penurunan Aktivitas",
}
