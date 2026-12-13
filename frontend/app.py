"""ChurnGuard Streamlit Web Application — Clean Light Mode Soft Bento Grid."""

from __future__ import annotations

import html
import io
import os
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")

REQUIRED_CSV_COLUMNS = [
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

CONTRACT_OPTIONS = ["Month-to-month", "One year", "Two year"]
PAYMENT_OPTIONS = ["Manual transfer", "Credit card", "Auto-debit", "E-wallet"]

RISK_STYLES: dict[str, dict[str, str]] = {
    "Low Risk": {
        "bg": "#ECFDF5",
        "text": "#065F46",
        "border": "#A7F3D0",
        "bar": "#10B981",
        "desc": "Risiko rendah (< 35%)",
    },
    "Medium Risk": {
        "bg": "#FFFBEB",
        "text": "#92400E",
        "border": "#FDE68A",
        "bar": "#F59E0B",
        "desc": "Risiko menengah (35% – 65%)",
    },
    "High Risk": {
        "bg": "#FEF2F2",
        "text": "#991B1B",
        "border": "#FECACA",
        "bar": "#EF4444",
        "desc": "Risiko tinggi (>= 65%)",
    },
}

st.set_page_config(
    page_title="ChurnGuard — Customer Churn Prediction & Retention Engine",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def inject_custom_css() -> None:
    """Apply clean Light Mode Soft Bento Grid styling with Royal Blue accent."""
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

            :root {
                color-scheme: light;
                --bg-app: #F8FAFC;
                --bg-card: #FFFFFF;
                --border-subtle: #E2E8F0;
                --accent-primary: #2563EB;
                --accent-hover: #1D4ED8;
                --text-primary: #0F172A;
                --text-secondary: #475569;
                --text-muted: #64748B;
            }

            html, body, [class*="css"], .stApp {
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                background-color: #F8FAFC !important;
                color: #0F172A !important;
            }

            .block-container {
                padding-top: 2rem;
                padding-bottom: 3rem;
                max-width: 1220px;
            }

            header[data-testid="stHeader"] {
                background-color: #F8FAFC !important;
            }

            /* Top Navigation / Brand Header */
            .cg-header {
                background: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 14px;
                padding: 20px 26px;
                margin-bottom: 20px;
                box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
                display: flex;
                justify-content: space-between;
                align-items: center;
                flex-wrap: wrap;
                gap: 12px;
            }

            .cg-brand-title {
                font-size: 1.55rem;
                font-weight: 700;
                color: #0F172A;
                letter-spacing: -0.02em;
                margin: 0;
            }

            .cg-brand-accent {
                color: #2563EB;
            }

            .cg-brand-sub {
                font-size: 0.9rem;
                color: #475569;
                margin: 4px 0 0 0;
            }

            .cg-status-pill {
                display: inline-flex;
                align-items: center;
                gap: 8px;
                padding: 6px 14px;
                border-radius: 999px;
                font-size: 0.82rem;
                font-weight: 600;
                border: 1px solid #E2E8F0;
            }

            .cg-status-online {
                background: #ECFDF5;
                color: #065F46;
                border-color: #A7F3D0;
            }

            .cg-status-offline {
                background: #FEF2F2;
                color: #991B1B;
                border-color: #FECACA;
            }

            .cg-dot {
                width: 8px;
                height: 8px;
                border-radius: 50%;
                display: inline-block;
            }

            /* Bento Cards */
            .bento-card {
                background: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 14px;
                padding: 20px 22px;
                box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
                height: 100%;
                margin-bottom: 14px;
            }

            .bento-label {
                font-size: 0.78rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.05em;
                color: #64748B;
                margin-bottom: 8px;
            }

            .bento-value {
                font-size: 2rem;
                font-weight: 700;
                color: #0F172A;
                line-height: 1.15;
                margin: 0;
            }

            .bento-sub {
                font-size: 0.85rem;
                color: #475569;
                margin-top: 6px;
            }

            .bento-section-title {
                font-size: 1.05rem;
                font-weight: 600;
                color: #0F172A;
                margin: 0 0 6px 0;
            }

            .bento-section-desc {
                font-size: 0.86rem;
                color: #475569;
                margin: 0 0 14px 0;
            }

            .risk-badge {
                display: inline-block;
                padding: 6px 14px;
                border-radius: 999px;
                font-weight: 600;
                font-size: 0.92rem;
                border: 1px solid transparent;
                margin-top: 2px;
            }

            .action-callout {
                background: #EFF6FF;
                border: 1px solid #BFDBFE;
                border-left: 4px solid #2563EB;
                border-radius: 10px;
                padding: 16px 18px;
                color: #0F172A;
                font-size: 0.95rem;
                line-height: 1.6;
                margin-top: 10px;
            }

            .factor-row {
                display: flex;
                justify-content: space-between;
                align-items: center;
                padding: 10px 12px;
                border: 1px solid #E2E8F0;
                border-radius: 10px;
                margin-top: 8px;
                background: #F8FAFC;
                font-size: 0.88rem;
            }

            .progress-track {
                width: 100%;
                height: 8px;
                background: #E2E8F0;
                border-radius: 999px;
                overflow: hidden;
                margin-top: 12px;
            }

            .progress-fill {
                height: 100%;
                border-radius: 999px;
            }

            /* Streamlit Form & Controls Styling */
            div[data-testid="stForm"] {
                background: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 14px;
                padding: 22px 24px;
                box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            }

            .stTabs [data-baseweb="tab-list"] {
                gap: 8px;
                background: #FFFFFF;
                padding: 6px;
                border-radius: 12px;
                border: 1px solid #E2E8F0;
                margin-bottom: 18px;
            }

            .stTabs [data-baseweb="tab"] {
                border-radius: 8px;
                padding: 8px 18px;
                font-weight: 500;
                color: #475569;
                background: transparent;
            }

            .stTabs [aria-selected="true"] {
                background: #2563EB !important;
                color: #FFFFFF !important;
                font-weight: 600;
            }

            .stTabs [data-baseweb="tab-highlight"] {
                display: none;
            }

            div.stButton > button, div.stFormSubmitButton > button, div.stDownloadButton > button {
                border-radius: 10px !important;
                font-weight: 600 !important;
                padding: 0.55rem 1.25rem !important;
                transition: all 0.15s ease;
            }

            div.stFormSubmitButton > button,
            div.stButton > button[kind="primary"] {
                background-color: #2563EB !important;
                color: #FFFFFF !important;
                border: 1px solid #2563EB !important;
            }

            div.stFormSubmitButton > button:hover,
            div.stButton > button[kind="primary"]:hover {
                background-color: #1D4ED8 !important;
                border-color: #1D4ED8 !important;
            }

            div.stDownloadButton > button {
                background-color: #FFFFFF !important;
                color: #2563EB !important;
                border: 1px solid #BFDBFE !important;
            }

            div.stDownloadButton > button:hover {
                background-color: #EFF6FF !important;
                border-color: #2563EB !important;
            }

            label, .stMarkdown p, .stCaption {
                color: #0F172A;
            }

            /* Ensure light surfaces on containers */
            div[data-testid="stFileUploader"] section {
                background-color: #FFFFFF !important;
                border: 1px dashed #CBD5E1 !important;
                border-radius: 12px !important;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def fetch_health() -> dict[str, Any] | None:
    try:
        resp = requests.get(f"{API_URL}/health", timeout=5)
        if resp.status_code == 200:
            return resp.json()
    except requests.RequestException:
        return None
    return None


def fetch_metrics() -> dict[str, Any] | None:
    try:
        resp = requests.get(f"{API_URL}/metrics", timeout=10)
        if resp.status_code == 200:
            return resp.json()
    except requests.RequestException:
        return None
    return None


def request_single_prediction(payload: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    try:
        resp = requests.post(f"{API_URL}/predict", json=payload, timeout=15)
        if resp.status_code == 200:
            return resp.json(), None
        return None, f"API error ({resp.status_code}): {resp.text}"
    except requests.RequestException as exc:
        return None, f"Gagal terhubung ke backend API ({API_URL}): {exc}"


def request_batch_prediction(
    records: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, str | None]:
    try:
        resp = requests.post(
            f"{API_URL}/predict-batch",
            json={"customers": records},
            timeout=60,
        )
        if resp.status_code == 200:
            return resp.json(), None
        return None, f"API error ({resp.status_code}): {resp.text}"
    except requests.RequestException as exc:
        return None, f"Gagal terhubung ke backend API ({API_URL}): {exc}"


def build_template_csv() -> bytes:
    sample_df = pd.DataFrame(
        [
            {
                "tenure_months": 3,
                "monthly_charges": 118.5,
                "total_charges": 355.5,
                "contract_type": "Month-to-month",
                "payment_method": "Manual transfer",
                "support_tickets": 6,
                "login_freq_last_30d": 2,
                "days_since_last_activity": 35,
                "has_discount": 0,
            },
            {
                "tenure_months": 14,
                "monthly_charges": 89.0,
                "total_charges": 1246.0,
                "contract_type": "Month-to-month",
                "payment_method": "E-wallet",
                "support_tickets": 3,
                "login_freq_last_30d": 9,
                "days_since_last_activity": 18,
                "has_discount": 0,
            },
            {
                "tenure_months": 28,
                "monthly_charges": 74.5,
                "total_charges": 2010.0,
                "contract_type": "One year",
                "payment_method": "Credit card",
                "support_tickets": 1,
                "login_freq_last_30d": 16,
                "days_since_last_activity": 7,
                "has_discount": 1,
            },
            {
                "tenure_months": 52,
                "monthly_charges": 65.0,
                "total_charges": 3120.0,
                "contract_type": "Two year",
                "payment_method": "Auto-debit",
                "support_tickets": 0,
                "login_freq_last_30d": 24,
                "days_since_last_activity": 2,
                "has_discount": 1,
            },
            {
                "tenure_months": 6,
                "monthly_charges": 132.0,
                "total_charges": 792.0,
                "contract_type": "Month-to-month",
                "payment_method": "Manual transfer",
                "support_tickets": 4,
                "login_freq_last_30d": 3,
                "days_since_last_activity": 26,
                "has_discount": 0,
            },
        ]
    )
    buf = io.StringIO()
    sample_df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def render_header(health: dict[str, Any] | None) -> None:
    if health and health.get("status") == "ok":
        model_name = html.escape(str(health.get("model_name", "Model Aktif")))
        threshold = float(health.get("optimal_threshold", 0.5))
        status_html = (
            f'<div class="cg-status-pill cg-status-online">'
            f'<span class="cg-dot" style="background:#10B981;"></span>'
            f'API Online &middot; {model_name} (Threshold {threshold:.2f})'
            f"</div>"
        )
    else:
        status_html = (
            '<div class="cg-status-pill cg-status-offline">'
            '<span class="cg-dot" style="background:#EF4444;"></span>'
            "API Offline &middot; Pastikan backend FastAPI berjalan"
            "</div>"
        )

    st.markdown(
        f"""
        <div class="cg-header">
            <div>
                <h1 class="cg-brand-title">Churn<span class="cg-brand-accent">Guard</span></h1>
                <p class="cg-brand-sub">Customer Churn Prediction &amp; Retention Engine berbasis Explainable AI (SHAP)</p>
            </div>
            {status_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_shap_chart(factors: list[dict[str, Any]]) -> go.Figure:
    """Horizontal Plotly bar chart displaying top SHAP risk factor contributions."""
    # Reverse order so the highest-impact factor appears at the top
    ordered = list(reversed(factors))
    labels = [f["display_name"] for f in ordered]
    values = [float(f["shap_value"]) for f in ordered]
    colors = ["#EF4444" if v >= 0 else "#2563EB" for v in values]
    text_vals = [f"{v:+.3f}" for v in values]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(
                color=colors,
                line=dict(width=0),
                cornerradius=6,
            ),
            text=text_vals,
            textposition="outside",
            textfont=dict(color="#0F172A", size=12, family="Inter"),
            hovertemplate="<b>%{y}</b><br>Kontribusi SHAP: %{x:+.4f}<extra></extra>",
        )
    )

    max_abs = max((abs(v) for v in values), default=0.5)
    pad = max(max_abs * 0.35, 0.15)
    fig.update_layout(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        margin=dict(l=10, r=40, t=12, b=28),
        height=260,
        xaxis=dict(
            title=dict(text="Kontribusi SHAP (Log-Odds)", font=dict(size=12, color="#475569")),
            range=[-max_abs - pad, max_abs + pad],
            zeroline=True,
            zerolinewidth=1.5,
            zerolinecolor="#CBD5E1",
            gridcolor="#F1F5F9",
            tickfont=dict(color="#475569", size=11),
        ),
        yaxis=dict(
            tickfont=dict(color="#0F172A", size=12),
            automargin=True,
        ),
        showlegend=False,
    )
    return fig


def render_single_simulation_tab() -> None:
    st.markdown(
        """
        <div class="bento-card" style="padding: 16px 22px; margin-bottom: 16px;">
            <div class="bento-section-title">Simulasi Profil Pelanggan Tunggal</div>
            <div class="bento-section-desc" style="margin-bottom: 0;">
                Masukkan atribut perilaku dan tagihan pelanggan untuk memperoleh probabilitas churn,
                penjelasan faktor pendorong SHAP, serta rekomendasi tindakan retensi.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("single_prediction_form"):
        col1, col2 = st.columns(2, gap="large")

        with col1:
            tenure_months = st.slider(
                "Lama Berlangganan (Bulan)",
                min_value=1,
                max_value=72,
                value=6,
                help="Rentang 1 hingga 72 bulan.",
            )
            monthly_charges = st.number_input(
                "Tagihan Bulanan (USD)",
                min_value=20.0,
                max_value=150.0,
                value=108.5,
                step=1.5,
            )
            total_charges = st.number_input(
                "Total Akumulasi Tagihan (USD)",
                min_value=0.0,
                max_value=25000.0,
                value=round(tenure_months * monthly_charges, 2),
                step=10.0,
            )
            contract_type = st.selectbox(
                "Jenis Kontrak",
                options=CONTRACT_OPTIONS,
                index=0,
            )
            payment_method = st.selectbox(
                "Metode Pembayaran",
                options=PAYMENT_OPTIONS,
                index=0,
            )

        with col2:
            support_tickets = st.slider(
                "Jumlah Tiket Keluhan (Support Tickets)",
                min_value=0,
                max_value=10,
                value=5,
            )
            login_freq_last_30d = st.slider(
                "Frekuensi Login (30 Hari Terakhir)",
                min_value=0,
                max_value=30,
                value=3,
            )
            days_since_last_activity = st.slider(
                "Hari Sejak Aktivitas Terakhir",
                min_value=0,
                max_value=60,
                value=28,
            )
            discount_choice = st.radio(
                "Memiliki Diskon Aktif?",
                options=["Tidak (0)", "Ya (1)"],
                horizontal=True,
                index=0,
            )
            has_discount = 1 if discount_choice.startswith("Ya") else 0

        submitted = st.form_submit_button("Prediksi Risiko Churn", use_container_width=True)

    if submitted:
        payload = {
            "tenure_months": int(tenure_months),
            "monthly_charges": float(monthly_charges),
            "total_charges": float(total_charges),
            "contract_type": contract_type,
            "payment_method": payment_method,
            "support_tickets": int(support_tickets),
            "login_freq_last_30d": int(login_freq_last_30d),
            "days_since_last_activity": int(days_since_last_activity),
            "has_discount": int(has_discount),
        }
        with st.spinner("Menghitung probabilitas churn dan kontribusi SHAP..."):
            result, err = request_single_prediction(payload)

        if err:
            st.error(err)
            return
        st.session_state["last_single_result"] = result

    result = st.session_state.get("last_single_result")
    if not result:
        return

    prob = float(result["churn_probability"])
    prob_pct = prob * 100.0
    risk_tier = str(result["risk_tier"])
    predicted_churn = bool(result["predicted_churn"])
    threshold_used = float(result["threshold_used"])
    top_factors = result["top_risk_factors"]
    action_text = html.escape(str(result["recommended_action"]))
    style = RISK_STYLES.get(risk_tier, RISK_STYLES["Medium Risk"])

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    # Top Bento KPI Row
    k1, k2, k3 = st.columns(3, gap="medium")
    with k1:
        st.markdown(
            f"""
            <div class="bento-card">
                <div class="bento-label">Probabilitas Churn</div>
                <div class="bento-value">{prob_pct:.1f}%</div>
                <div class="progress-track">
                    <div class="progress-fill" style="width:{min(prob_pct, 100):.1f}%; background:{style['bar']};"></div>
                </div>
                <div class="bento-sub">Skor probabilitas mentah: {prob:.4f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with k2:
        st.markdown(
            f"""
            <div class="bento-card">
                <div class="bento-label">Kategori Risk Tier</div>
                <div>
                    <span class="risk-badge" style="background:{style['bg']}; color:{style['text']}; border-color:{style['border']};">
                        {html.escape(risk_tier)}
                    </span>
                </div>
                <div class="bento-sub" style="margin-top: 14px;">{style['desc']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with k3:
        decision_label = "Berisiko Churn" if predicted_churn else "Diprediksi Bertahan"
        decision_color = "#991B1B" if predicted_churn else "#065F46"
        decision_bg = "#FEF2F2" if predicted_churn else "#ECFDF5"
        decision_border = "#FECACA" if predicted_churn else "#A7F3D0"
        st.markdown(
            f"""
            <div class="bento-card">
                <div class="bento-label">Keputusan Model</div>
                <div>
                    <span class="risk-badge" style="background:{decision_bg}; color:{decision_color}; border-color:{decision_border};">
                        {decision_label}
                    </span>
                </div>
                <div class="bento-sub" style="margin-top: 14px;">
                    Decision threshold optimal aktif: <strong>{threshold_used:.4f}</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Bottom Bento Row: SHAP Chart + Retention Action Card
    left_col, right_col = st.columns([1.25, 1.0], gap="medium")

    with left_col:
        st.markdown(
            """
            <div class="bento-card" style="padding-bottom: 10px;">
                <div class="bento-section-title">Top 3 Faktor Risiko Utama (SHAP)</div>
                <div class="bento-section-desc">
                    Merah (+) mendorong kenaikan risiko churn; biru (-) menekan risiko churn.
                </div>
            """,
            unsafe_allow_html=True,
        )
        fig = build_shap_chart(top_factors)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)

    with right_col:
        factors_html = ""
        for factor in top_factors:
            direction = factor["direction"]
            tag_bg = "#FEF2F2" if direction == "+" else "#EFF6FF"
            tag_color = "#991B1B" if direction == "+" else "#1D4ED8"
            tag_border = "#FECACA" if direction == "+" else "#BFDBFE"
            factors_html += (
                f'<div class="factor-row">'
                f'<span><strong>{html.escape(str(factor["display_name"]))}</strong></span>'
                f'<span style="background:{tag_bg}; color:{tag_color}; border:1px solid {tag_border}; '
                f'padding:2px 9px; border-radius:999px; font-weight:600; font-size:0.8rem;">'
                f'{direction} {abs(float(factor["shap_value"])):.3f}</span>'
                f"</div>"
            )

        st.markdown(
            f"""
            <div class="bento-card">
                <div class="bento-section-title">Rekomendasi Aksi Retensi</div>
                <div class="bento-section-desc">
                    Strategi intervensi otomatis yang dipetakan dari faktor pendorong risiko tertinggi.
                </div>
                <div class="action-callout">{action_text}</div>
                <div class="bento-label" style="margin-top: 16px;">Ringkasan Kontribusi Fitur</div>
                {factors_html}
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_batch_prediction_tab() -> None:
    st.markdown(
        """
        <div class="bento-card" style="padding: 16px 22px; margin-bottom: 16px;">
            <div class="bento-section-title">Prediksi Massal Pelanggan (Batch CSV)</div>
            <div class="bento-section-desc" style="margin-bottom: 0;">
                Unggah file CSV berisi data pelanggan untuk memprioritaskan daftar intervensi retensi secara massal.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    top_left, top_right = st.columns([1.0, 2.0], gap="medium")
    with top_left:
        st.markdown(
            """
            <div class="bento-card">
                <div class="bento-section-title">1. Unduh Template CSV</div>
                <div class="bento-section-desc">
                    Gunakan template standar dengan 9 kolom fitur wajib agar validasi API berjalan mulus.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.download_button(
            label="Unduh Template CSV",
            data=build_template_csv(),
            file_name="churnguard_template.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with top_right:
        uploaded_file = st.file_uploader(
            "2. Unggah File CSV Pelanggan",
            type=["csv"],
            help="Pastikan kolom sesuai template: tenure_months, monthly_charges, total_charges, contract_type, payment_method, support_tickets, login_freq_last_30d, days_since_last_activity, has_discount.",
        )

    if uploaded_file is not None:
        try:
            df_input = pd.read_csv(uploaded_file)
        except Exception as exc:
            st.error(f"Gagal membaca file CSV: {exc}")
            return

        missing_cols = [c for c in REQUIRED_CSV_COLUMNS if c not in df_input.columns]
        if missing_cols:
            st.error(f"Kolom wajib berikut tidak ditemukan di CSV: {', '.join(missing_cols)}")
            return

        if st.button("Jalankan Prediksi Massal", type="primary"):
            payload_df = df_input[REQUIRED_CSV_COLUMNS].copy()
            records = payload_df.to_dict(orient="records")
            with st.spinner(f"Memproses prediksi untuk {len(records)} pelanggan..."):
                batch_resp, err = request_batch_prediction(records)
            if err:
                st.error(err)
                return

            preds = batch_resp["predictions"]
            df_out = df_input.copy()
            df_out["churn_probability"] = [p["churn_probability"] for p in preds]
            df_out["risk_tier"] = [p["risk_tier"] for p in preds]
            df_out["predicted_churn"] = [p["predicted_churn"] for p in preds]
            df_out["top_risk_factor"] = [
                p["top_risk_factors"][0]["display_name"] if p["top_risk_factors"] else "-"
                for p in preds
            ]
            df_out["recommended_action"] = [p["recommended_action"] for p in preds]

            st.session_state["batch_result_meta"] = {
                "total_customers": batch_resp["total_customers"],
                "average_churn_probability": batch_resp["average_churn_probability"],
                "risk_tier_summary": batch_resp["risk_tier_summary"],
            }
            st.session_state["batch_result_df"] = df_out

    meta = st.session_state.get("batch_result_meta")
    df_out = st.session_state.get("batch_result_df")
    if meta is None or df_out is None:
        return

    tier_summary = meta["risk_tier_summary"]
    total_cust = int(meta["total_customers"])
    high_cnt = int(tier_summary.get("High Risk", 0))
    med_cnt = int(tier_summary.get("Medium Risk", 0))
    low_cnt = int(tier_summary.get("Low Risk", 0))
    avg_prob_pct = float(meta["average_churn_probability"]) * 100.0
    high_pct = (high_cnt / max(total_cust, 1)) * 100.0

    # Summary KPI Bento Grid
    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        st.markdown(
            f"""
            <div class="bento-card">
                <div class="bento-label">Total Pelanggan</div>
                <div class="bento-value">{total_cust:,}</div>
                <div class="bento-sub">Berhasil dievaluasi API</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="bento-card">
                <div class="bento-label">Jumlah High Risk</div>
                <div class="bento-value" style="color:#991B1B;">{high_cnt:,}</div>
                <div class="bento-sub">{high_pct:.1f}% dari total batch</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="bento-card">
                <div class="bento-label">Medium / Low Risk</div>
                <div class="bento-value" style="font-size:1.65rem;">{med_cnt:,} / {low_cnt:,}</div>
                <div class="bento-sub">Menengah vs Stabil</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""
            <div class="bento-card">
                <div class="bento-label">Rata-rata Probabilitas</div>
                <div class="bento-value" style="color:#2563EB;">{avg_prob_pct:.1f}%</div>
                <div class="bento-sub">Rata-rata risiko batch</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Risk Tier Distribution Chart
    fig_tier = go.Figure(
        go.Bar(
            x=["High Risk", "Medium Risk", "Low Risk"],
            y=[high_cnt, med_cnt, low_cnt],
            marker=dict(color=["#EF4444", "#F59E0B", "#10B981"], cornerradius=8),
            text=[high_cnt, med_cnt, low_cnt],
            textposition="outside",
            textfont=dict(color="#0F172A", size=12),
        )
    )
    fig_tier.update_layout(
        title=dict(text="Distribusi Pelanggan per Risk Tier", font=dict(size=14, color="#0F172A")),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=250,
        margin=dict(l=20, r=20, t=44, b=24),
        yaxis=dict(gridcolor="#F1F5F9", title="Jumlah Pelanggan", tickfont=dict(color="#475569")),
        xaxis=dict(tickfont=dict(color="#0F172A")),
    )
    st.plotly_chart(fig_tier, use_container_width=True, config={"displayModeBar": False})

    # Filterable High-Risk / Tier Table
    filter_col1, filter_col2 = st.columns([2, 1], gap="medium")
    with filter_col1:
        default_tiers = ["High Risk", "Medium Risk"] if (high_cnt + med_cnt) > 0 else ["High Risk", "Medium Risk", "Low Risk"]
        selected_tiers = st.multiselect(
            "Filter Kategori Risk Tier",
            options=["High Risk", "Medium Risk", "Low Risk"],
            default=default_tiers,
        )
    with filter_col2:
        min_prob_filter = st.slider(
            "Minimum Probabilitas Churn",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.05,
        )

    filtered_df = df_out[
        (df_out["risk_tier"].isin(selected_tiers))
        & (df_out["churn_probability"] >= min_prob_filter)
    ].sort_values("churn_probability", ascending=False)

    st.markdown(
        f"**Menampilkan {len(filtered_df):,} dari {len(df_out):,} pelanggan** (diurutkan dari risiko tertinggi)."
    )
    st.dataframe(filtered_df, use_container_width=True, hide_index=True)

    csv_export = df_out.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Unduh Seluruh Hasil Prediksi (CSV)",
        data=csv_export,
        file_name="churnguard_batch_predictions.csv",
        mime="text/csv",
    )


def render_evaluation_tab() -> None:
    metrics = fetch_metrics()
    if not metrics:
        st.warning(
            f"Tidak dapat mengambil metrik evaluasi dari `{API_URL}/metrics`. "
            "Pastikan backend FastAPI sedang berjalan dan model telah dilatih."
        )
        return

    best_model = str(metrics.get("best_model", "-"))
    opt_threshold = float(metrics.get("optimal_threshold", 0.5))
    dataset_info = metrics.get("dataset", {})
    opt_test = metrics.get("best_model_test_at_optimal_threshold", {})
    models_dict = metrics.get("models", {})

    # Top KPI Bento Row
    m1, m2, m3, m4 = st.columns(4, gap="medium")
    with m1:
        st.markdown(
            f"""
            <div class="bento-card">
                <div class="bento-label">Model Terpilih</div>
                <div class="bento-value" style="font-size:1.55rem; color:#2563EB;">{html.escape(best_model)}</div>
                <div class="bento-sub">Seleksi via CV PR-AUC</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f"""
            <div class="bento-card">
                <div class="bento-label">Threshold Optimal</div>
                <div class="bento-value">{opt_threshold:.4f}</div>
                <div class="bento-sub">Optimasi kurva PR (OOF)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f"""
            <div class="bento-card">
                <div class="bento-label">Test PR-AUC / ROC-AUC</div>
                <div class="bento-value" style="font-size:1.55rem;">
                    {opt_test.get("pr_auc", 0):.4f} / {opt_test.get("roc_auc", 0):.4f}
                </div>
                <div class="bento-sub">Performa diskriminasi test set</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            f"""
            <div class="bento-card">
                <div class="bento-label">Test F1 / Recall (@Opt)</div>
                <div class="bento-value" style="font-size:1.55rem;">
                    {opt_test.get("f1", 0):.4f} / {opt_test.get("recall", 0):.4f}
                </div>
                <div class="bento-sub">
                    Dataset: {int(dataset_info.get("total_rows", 0)):,} baris ({float(dataset_info.get("churn_rate", 0))*100:.1f}% churn)
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Model Comparison Table
    rows = []
    for name, detail in models_dict.items():
        cv_m = detail.get("cv_metrics", {})
        test_m = detail.get("test_metrics", {})
        rows.append(
            {
                "Model": f"{name} (Terpilih)" if name == best_model else name,
                "CV Precision": cv_m.get("precision"),
                "CV Recall": cv_m.get("recall"),
                "CV F1": cv_m.get("f1"),
                "CV ROC-AUC": cv_m.get("roc_auc"),
                "CV PR-AUC": cv_m.get("pr_auc"),
                "Test Precision": test_m.get("precision"),
                "Test Recall": test_m.get("recall"),
                "Test F1": test_m.get("f1"),
                "Test ROC-AUC": test_m.get("roc_auc"),
                "Test PR-AUC": test_m.get("pr_auc"),
            }
        )

    comp_df = pd.DataFrame(rows)
    st.markdown(
        """
        <div class="bento-card" style="padding: 16px 22px; margin-bottom: 12px;">
            <div class="bento-section-title">Perbandingan 3 Kandidat Model (Stratified 5-Fold CV &amp; Test Set)</div>
            <div class="bento-section-desc" style="margin-bottom: 0;">
                Metrik test pada tabel di bawah dievaluasi pada threshold standar 0.50 untuk perbandingan setara antar algoritma.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    # Plotly Grouped Bar Chart comparing Test Metrics across models
    metric_keys = ["precision", "recall", "f1", "roc_auc", "pr_auc"]
    metric_labels = ["Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"]
    palette = ["#2563EB", "#0EA5E9", "#64748B"]

    fig_comp = go.Figure()
    for idx, (name, detail) in enumerate(models_dict.items()):
        test_m = detail.get("test_metrics", {})
        fig_comp.add_trace(
            go.Bar(
                name=name,
                x=metric_labels,
                y=[test_m.get(k, 0.0) for k in metric_keys],
                marker=dict(color=palette[idx % len(palette)], cornerradius=6),
                text=[f"{test_m.get(k, 0.0):.3f}" for k in metric_keys],
                textposition="outside",
                textfont=dict(size=11, color="#0F172A"),
            )
        )

    fig_comp.update_layout(
        title=dict(text="Visualisasi Metrik Evaluasi Test Set per Model", font=dict(size=15, color="#0F172A")),
        barmode="group",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=360,
        margin=dict(l=20, r=20, t=55, b=35),
        yaxis=dict(range=[0, 1.1], gridcolor="#F1F5F9", title="Skor", tickfont=dict(color="#475569")),
        xaxis=dict(tickfont=dict(color="#0F172A", size=12)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#0F172A")),
    )
    st.plotly_chart(fig_comp, use_container_width=True, config={"displayModeBar": False})

    # Optimal Threshold Confusion Matrix Summary
    cm = opt_test.get("confusion_matrix", {})
    if cm:
        st.markdown(
            f"""
            <div class="bento-card">
                <div class="bento-section-title">Ringkasan Model Terpilih pada Threshold Optimal ({opt_threshold:.4f})</div>
                <div class="bento-section-desc">
                    Evaluasi akhir pada hold-out test set ({int(dataset_info.get("test_rows", 0)):,} pelanggan):
                    Precision <strong>{opt_test.get("precision", 0):.4f}</strong> &middot;
                    Recall <strong>{opt_test.get("recall", 0):.4f}</strong> &middot;
                    F1-Score <strong>{opt_test.get("f1", 0):.4f}</strong> &middot;
                    TP: <strong>{cm.get("tp", 0)}</strong>, FP: <strong>{cm.get("fp", 0)}</strong>,
                    FN: <strong>{cm.get("fn", 0)}</strong>, TN: <strong>{cm.get("tn", 0)}</strong>.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    inject_custom_css()
    health = fetch_health()
    render_header(health)

    tab_sim, tab_batch, tab_eval = st.tabs(
        [
            "Simulasi Pelanggan",
            "Prediksi Massal (Batch CSV)",
            "Evaluasi Model",
        ]
    )

    with tab_sim:
        render_single_simulation_tab()

    with tab_batch:
        render_batch_prediction_tab()

    with tab_eval:
        render_evaluation_tab()


if __name__ == "__main__":
    main()
