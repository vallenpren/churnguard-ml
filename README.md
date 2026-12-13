# ChurnGuard (`churnguard-ml`)

Sistem prediksi *customer churn* dan rekomendasi aksi retensi untuk bisnis langganan/e-commerce. Mencakup pipeline *feature engineering*, komparasi 3 algoritma klasifikasi pada data *imbalanced*, optimalisasi *decision threshold*, penjelasan prediksi lokal dengan **SHAP**, backend REST API (**FastAPI**), dashboard interaktif (**Streamlit + Plotly**), containerization (**Docker Compose**), dan automated testing (**Pytest + GitHub Actions**).

## Latar Belakang

Di bisnis berlangganan, mempertahankan pelanggan eksisting umumnya jauh lebih hemat biaya dibanding mengakuisisi pelanggan baru. ChurnGuard dirancang agar tim retensi bisa mendeteksi akun berisiko lebih dini sekaligus memahami penyebab utamanya di level pelanggan—sehingga intervensi (eskalasi *support*, penawaran kontrak tahunan, kampanye *re-engagement*, atau penyesuaian paket) lebih tepat sasaran.

## Arsitektur

```mermaid
flowchart LR
    A["Data Pelanggan (CSV / Form)"] --> B["FeatureEngineer"]
    B --> C["ColumnTransformer (Impute + Scale + OHE)"]
    C --> D["Best Model Pipeline (churn_pipeline.joblib)"]
    D --> E["SHAP Explainer + Action Rules"]
    E --> F["FastAPI Backend (:8000)"]
    F --> G["Streamlit Dashboard + Plotly (:8501)"]
```

### Struktur Repositori

```text
.
├── .github/workflows/ci.yml        # GitHub Actions CI (pytest otomatis)
├── api/
│   ├── __init__.py
│   ├── Dockerfile                  # Backend container (python:3.11-slim)
│   ├── main.py                     # FastAPI app (lifespan, CORS, /health, /metrics, /predict, /predict-batch)
│   └── schemas.py                  # Validasi skema Pydantic v2
├── data/
│   ├── raw/                        # Dataset mentah (churn_data.csv)
│   └── processed/                  # Split train/test reproducible
├── frontend/
│   ├── Dockerfile                  # Frontend container (python:3.11-slim)
│   └── app.py                      # Dashboard Streamlit Light Mode Bento Grid + Plotly
├── models/
│   ├── churn_pipeline.joblib       # Pipeline model terbaik (hasil training)
│   └── metrics.json                # Ringkasan metrik 3 model & threshold optimal
├── notebooks/
│   └── 01_eda_and_modeling.ipynb   # Notebook EDA, korelasi fitur, dan ringkasan model
├── src/
│   ├── __init__.py
│   ├── config.py                   # Path, konstanta, dan skema fitur
│   ├── generate_data.py            # Generator dataset sintetis 5.000 baris (~24% churn)
│   ├── preprocess.py               # Custom FeatureEngineer & ColumnTransformer
│   ├── train.py                    # Evaluasi 3 model, 5-Fold CV, & threshold tuning
│   └── predict.py                  # ChurnPredictor, SHAP values, & mapping aksi retensi
├── tests/
│   ├── test_preprocess.py          # Unit test feature engineering & kategori tak dikenal
│   └── test_api.py                 # Integration test endpoint FastAPI
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Hasil Evaluasi Model

Model dilatih dan dievaluasi pada **5.000 pelanggan** (rasio churn **23,74%**, split stratifikasi 80/20: 4.000 train, 1.000 test; `scale_pos_weight = 3.2105`). Seleksi model terbaik ditentukan dari **Stratified 5-Fold CV PR-AUC**.

### Stratified 5-Fold Cross-Validation

| Model | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Selected)** | 0.6133 | 0.8147 | 0.6995 | **0.9127** | **0.8067** |
| Random Forest | 0.6772 | 0.7568 | 0.7145 | 0.9073 | 0.7965 |
| Logistic Regression | 0.5869 | 0.8200 | 0.6841 | 0.9078 | 0.7906 |

### Hold-Out Test Set (Threshold Standar 0.50)

| Model | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Selected)** | 0.6328 | 0.8143 | 0.7122 | 0.9184 | **0.8122** |
| Random Forest | 0.6567 | 0.7426 | 0.6970 | 0.9137 | 0.8005 |
| Logistic Regression | 0.6274 | 0.8312 | 0.7151 | 0.9213 | 0.8103 |

### Optimalisasi Decision Threshold (XGBoost)

Threshold dicari melalui *out-of-fold* Precision-Recall curve pada data latih agar tidak terjadi *data leakage* ke test set:
- **Optimal Threshold:** `0.6426` (OOF Precision `0.7166`, OOF Recall `0.7347`, OOF F1 `0.7256`)
- **Evaluasi Test Set @ `0.6426`:**
  - Precision: `0.6971` (+6,43% dibanding threshold 0.50)
  - Recall: `0.7089`
  - F1-Score: `0.7029`
  - ROC-AUC: `0.9184` | PR-AUC: `0.8122`
  - Confusion Matrix (1.000 data uji): `TP = 168`, `FP = 73`, `FN = 69`, `TN = 690`

## Contoh Request API (`curl`)

### 1. Health Check
```bash
curl -X GET http://localhost:8000/health
```

### 2. Prediksi Pelanggan Tunggal (`POST /predict`)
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

### 3. Prediksi Massal (`POST /predict-batch`)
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

## Cara Menjalankan

### Opsi 1 — Lokal (Windows PowerShell)

```powershell
# 1. Buat & aktifkan virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependensi
pip install -r requirements.txt

# 3. Generate data & latih model
python -m src.generate_data
python -m src.train

# 4. Jalankan seluruh unit & integration tests
pytest tests/ -v

# 5. Jalankan FastAPI backend (Terminal 1)
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

# 6. Jalankan Streamlit dashboard (Terminal 2)
streamlit run frontend/app.py --server.port 8501 --theme.base light --theme.primaryColor "#2563EB" --theme.backgroundColor "#F8FAFC" --theme.secondaryBackgroundColor "#FFFFFF" --theme.textColor "#0F172A"
```

Setelah aktif, buka:
- **Dashboard Streamlit:** http://localhost:8501
- **Swagger API Docs:** http://localhost:8000/docs

### Opsi 2 — Docker Compose

```bash
docker compose up --build
```

Service yang berjalan:
- `backend` di port `8000`
- `frontend` di port `8501` (terhubung otomatis ke `API_URL=http://backend:8000`)

Untuk menghentikan container:
```bash
docker compose down
```
