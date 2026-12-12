# churnguard-ml

Customer churn prediction & retention engine untuk bisnis langganan/e-commerce. Target akhirnya meliputi pipeline training untuk data *imbalanced*, penjelasan prediksi di level pelanggan dengan SHAP, backend FastAPI, dan dashboard Streamlit.

> **Status:** Work in progress — baru masuk tahap setup data & preprocessing.

## Progress

- [x] Struktur proyek, konfigurasi path/fitur, dan generator data sintetis (~24% churn)
- [x] Custom `FeatureEngineer` & `ColumnTransformer` preprocessing + unit test
- [ ] EDA notebook & training pipeline (Logistic Regression, Random Forest, XGBoost + threshold tuning)
- [ ] Inference module dengan SHAP explainability & mapping aksi retensi
- [ ] REST API (FastAPI + Pydantic v2) & API test
- [ ] Frontend dashboard (Streamlit + Plotly)
- [ ] Dockerfile, Docker Compose, dan GitHub Actions CI

## Fitur yang Sudah Ada

- **`src/generate_data.py`**: Membuat dataset sintetis 5.000 baris di `data/raw/churn_data.csv` (skip otomatis kalau file sudah ada, jadi mudah diganti dataset asli nanti).
- **`src/preprocess.py`**:
  - `FeatureEngineer`: menambahkan `avg_monthly_spend`, `complaint_rate`, dan `engagement_drop_flag`.
  - `build_preprocessor()`: median imputation + `StandardScaler` untuk numerik, most-frequent + `OneHotEncoder(handle_unknown="ignore")` untuk kategorikal.
- **`tests/test_preprocess.py`**: Unit test untuk kalkulasi fitur turunan, kategori tak dikenal, dan missing value.

## Cara Coba (Tahap 1)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Generate dataset mentah
python -m src.generate_data

# Jalankan unit test preprocessing
pytest tests/test_preprocess.py -v
```
