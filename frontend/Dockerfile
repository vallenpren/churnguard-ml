FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN pip install --upgrade pip && pip install \
    "streamlit>=1.40.0,<2.0.0" \
    "plotly>=5.24.0,<7.0.0" \
    "pandas>=2.2.0,<3.0.0" \
    "requests>=2.32.0,<3.0.0"

COPY frontend/ ./frontend/

EXPOSE 8501

CMD ["streamlit", "run", "frontend/app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--theme.base=light", \
     "--theme.primaryColor=#2563EB", \
     "--theme.backgroundColor=#F8FAFC", \
     "--theme.secondaryBackgroundColor=#FFFFFF", \
     "--theme.textColor=#0F172A"]
