# churnguard-ml

Customer churn prediction & retention engine untuk bisnis langganan/e-commerce. Proyek ini mencakup pipeline training untuk data *imbalanced*, penjelasan prediksi di level pelanggan dengan SHAP, backend REST API (FastAPI), dan dashboard Streamlit.

> **Status:** Work in progress — ML pipeline, SHAP inference, dan FastAPI REST API + integration test sudah berjalan. Tahap berikutnya: frontend dashboard (Streamlit + Plotly).

## Progress

- [x] Struktur proyek, konfigurasi path/fitur, dan generator data sintetis (~24% churn)
- [x] Custom `FeatureEngineer` & `ColumnTransformer` preprocessing + unit test
- [x] EDA notebook & training pipeline (Logistic Regression, Random Forest, XGBoost + threshold tuning)
- [x] Inference module dengan SHAP explainability & mapping aksi retensi
- [x] REST API (FastAPI + Pydantic v2) & API integration tests
- [ ] Frontend dashboard (Streamlit + Plotly)
- [ ] Dockerfile, Docker Compose, dan GitHub Actions CI

## Hasil Evaluasi Model

Model dievaluasi pada **5.000 pelanggan** (rasio churn **23,74%**, split stratifikasi 80/20: 4.000 train, 1.000 test; `scale_pos_weight = 3.2105`). Seleksi model terbaik menggunakan **Stratified 5-Fold CV PR-AUC**.

### Stratified 5-Fold CV

| Model | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Selected)** | 0.6133 | 0.8147 | 0.6995 | **0.9127** | **0.8067** |
| Random Forest | 0.6772 | 0.7568 | 0.7145 | 0.9073 | 0.7965 |
| Logistic Regression | 0.5869 | 0.8200 | 0.6841 | 0.9078 | 0.7906 |

### Hold-Out Test Set (Threshold 0.50)

| Model | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Selected)** | 0.6328 | 0.8143 | 0.7122 | 0.9184 | **0.8122** |
| Random Forest | 0.6567 | 0.7426 | 0.6970 | 0.9137 | 0.8005 |
| Logistic Regression | 0.6274 | 0.8312 | 0.7151 | 0.9213 | 0.8103 |

### Decision Threshold Tuning (XGBoost)

Threshold dioptimalkan lewat *out-of-fold* Precision-Recall curve pada data latih agar tidak terjadi kebocoran ke data uji:
- **Optimal Threshold:** `0.6426` (OOF Precision `0.7166`, OOF Recall `0.7347`, OOF F1 `0.7256`)
- **Test Set @ `0.6426`:** Precision `0.6971` (+6,43% vs 0.50), Recall `0.7089`, F1 `0.7029`, ROC-AUC `0.9184`, PR-AUC `0.8122` (`TP = 168`, `FP = 73`, `FN = 69`, `TN = 690`)

## API Endpoints & Contoh Request (`curl`)

Endpoint yang tersedia di FastAPI (`api/main.py`):
- `GET /health` — status API & model aktif
- `GET /metrics` — metrik evaluasi model dari `models/metrics.json`
- `POST /predict` — prediksi pelanggan tunggal + top 3 faktor SHAP + aksi retensi
- `POST /predict-batch` — prediksi massal array pelanggan + ringkasan tiap `risk_tier`

### Health check
```bash
curl -X GET http://localhost:8000/health
```

### Single prediction (`POST /predict`)
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "tenure_months": 5,
    "monthly_charges": 112.5,
    "total_charges": 562.5,
    "contract_type": "Month-to-month",
    "payment_method": "Manual transfer",
    "support_tickets": 5,
    "login_freq_last_30d": 3,
    "days_since_last_activity": 28,
    "has_discount": 0
  }'
```

### Batch prediction (`POST /predict-batch`)
```bash
curl -X POST http://localhost:8000/predict-batch \
  -H "Content-Type: application/json" \
  -d '{
    "customers": [
      {
        "tenure_months": 3,
        "monthly_charges": 124.5,
        "total_charges": 373.5,
        "contract_type": "Month-to-month",
        "payment_method": "Manual transfer",
        "support_tickets": 7,
        "login_freq_last_30d": 1,
        "days_since_last_activity": 42,
        "has_discount": 0
      },
      {
        "tenure_months": 58,
        "monthly_charges": 54.0,
        "total_charges": 3020.0,
        "contract_type": "Two year",
        "payment_method": "Auto-debit",
        "support_tickets": 0,
        "login_freq_last_30d": 25,
        "days_since_last_activity": 1,
        "has_discount": 1
      }
    ]
  }'
```

## Cara Menjalankan (Sampai Tahap 3)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. Generate data & latih model
python -m src.generate_data
python -m src.train

# 2. Jalankan seluruh unit & API tests
pytest tests/ -v

# 3. Jalankan FastAPI server
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

Swagger UI tersedia di `http://localhost:8000/docs`.
