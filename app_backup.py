import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import tempfile
from datetime import datetime

from features import load_and_clean, prepare_for_model, engineer_features
from database import create_database, get_churn_by_contract, get_churn_by_tenure, get_revenue_at_risk, get_churn_by_service, get_high_risk_customers, db_exists
from model import train_all_models, model_exists, load_model
from predictor import predict_single_customer, get_shap_explanation
from insights import generate_churn_insights, generate_retention_strategy
from report import generate_pdf_report

st.set_page_config(
    page_title="AI Churn Predictor",
    layout="wide",
    page_icon="📉"
)

# ── GLOBAL CSS ──
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;500;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

/* ── BASE ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #0A0E1A;
    color: #E8EAF0;
}

.stApp {
    background: #0A0E1A;
}

/* ── SIDEBAR ── */
[data-testid="stSidebar"] {
    background: #0D1221 !important;
    border-right: 1px solid #1E2740;
}

[data-testid="stSidebar"] .stRadio label {
    font-family: 'DM Sans', sans-serif;
    font-size: 0.9rem;
    color: #8B95B0 !important;
    padding: 8px 12px;
    border-radius: 8px;
    transition: all 0.2s;
    cursor: pointer;
}

[data-testid="stSidebar"] .stRadio label:hover {
    color: #E8EAF0 !important;
    background: #1A2035;
}

/* ── TYPOGRAPHY ── */
h1, h2, h3 {
    font-family: 'Syne', sans-serif !important;
    font-weight: 700;
    letter-spacing: -0.02em;
}

.page-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.2rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    color: #FFFFFF;
    margin-bottom: 0.2rem;
}

.page-subtitle {
    font-size: 0.95rem;
    color: #5A6380;
    margin-bottom: 2rem;
    font-weight: 400;
}

/* ── METRIC CARDS ── */
.metric-card {
    background: #111827;
    border: 1px solid #1E2740;
    border-radius: 16px;
    padding: 24px 28px;
    position: relative;
    overflow: hidden;
    transition: border-color 0.2s;
}

.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #3B82F6, #06B6D4);
    border-radius: 16px 16px 0 0;
}

.metric-card:hover {
    border-color: #2D3A5E;
}

.metric-label {
    font-size: 0.78rem;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #5A6380;
    margin-bottom: 8px;
}

.metric-value {
    font-family: 'Syne', sans-serif;
    font-size: 2rem;
    font-weight: 800;
    color: #FFFFFF;
    letter-spacing: -0.02em;
    line-height: 1;
}

.metric-delta {
    font-size: 0.8rem;
    color: #3B82F6;
    margin-top: 6px;
}

/* ── DANGER METRIC ── */
.metric-card.danger::before {
    background: linear-gradient(90deg, #EF4444, #F97316);
}

.metric-card.danger .metric-value {
    color: #FCA5A5;
}

/* ── SUCCESS METRIC ── */
.metric-card.success::before {
    background: linear-gradient(90deg, #10B981, #06B6D4);
}

.metric-card.success .metric-value {
    color: #6EE7B7;
}

/* ── SECTION HEADER ── */
.section-header {
    font-family: 'Syne', sans-serif;
    font-size: 1.1rem;
    font-weight: 700;
    color: #E8EAF0;
    margin: 2rem 0 1rem;
    display: flex;
    align-items: center;
    gap: 10px;
}

.section-header::after {
    content: '';
    flex: 1;
    height: 1px;
    background: #1E2740;
}

/* ── PREDICTION RESULT CARD ── */
.prediction-card {
    border-radius: 20px;
    padding: 32px;
    text-align: center;
    margin: 20px 0;
    position: relative;
    overflow: hidden;
}

.prediction-card .prob-number {
    font-family: 'Syne', sans-serif;
    font-size: 4rem;
    font-weight: 800;
    letter-spacing: -0.04em;
    line-height: 1;
}

.prediction-card .risk-badge {
    display: inline-block;
    padding: 6px 16px;
    border-radius: 100px;
    font-size: 0.85rem;
    font-weight: 600;
    margin-top: 12px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}

/* ── STRATEGY BOX ── */
.strategy-box {
    background: #111827;
    border: 1px solid #1E2740;
    border-left: 4px solid #3B82F6;
    border-radius: 12px;
    padding: 24px;
    margin: 16px 0;
    line-height: 1.7;
    font-size: 0.95rem;
    color: #C8CCDC;
}

/* ── UPLOAD ZONE ── */
[data-testid="stFileUploader"] {
    background: #111827 !important;
    border: 2px dashed #1E2740 !important;
    border-radius: 16px !important;
    padding: 20px !important;
    transition: border-color 0.2s;
}

[data-testid="stFileUploader"]:hover {
    border-color: #3B82F6 !important;
}

/* ── BUTTONS ── */
.stButton > button {
    background: linear-gradient(135deg, #3B82F6, #2563EB) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 12px 28px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    letter-spacing: 0.02em !important;
    transition: all 0.2s !important;
    box-shadow: 0 4px 15px rgba(59,130,246,0.25) !important;
}

.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px rgba(59,130,246,0.4) !important;
}

/* ── DATAFRAME ── */
[data-testid="stDataFrame"] {
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid #1E2740;
}

/* ── EXPANDER ── */
.streamlit-expanderHeader {
    background: #111827 !important;
    border-radius: 10px !important;
    color: #E8EAF0 !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
}

/* ── ALERTS ── */
.stSuccess, .stInfo, .stWarning, .stError {
    border-radius: 10px !important;
    font-family: 'DM Sans', sans-serif !important;
}

/* ── INPUTS ── */
.stSelectbox > div > div,
.stNumberInput > div > div > input,
.stSlider {
    background: #111827 !important;
    border-color: #1E2740 !important;
    color: #E8EAF0 !important;
    border-radius: 8px !important;
}

/* ── PLOTLY CHARTS ── */
.js-plotly-plot {
    border-radius: 16px;
    overflow: hidden;
}

/* ── SIDEBAR TITLE ── */
.sidebar-brand {
    font-family: 'Syne', sans-serif;
    font-size: 1.3rem;
    font-weight: 800;
    color: #FFFFFF;
    letter-spacing: -0.02em;
    padding: 8px 0 4px;
}

.sidebar-tagline {
    font-size: 0.78rem;
    color: #3B82F6;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 1.5rem;
}

/* ── STATUS PILL ── */
.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 12px;
    border-radius: 100px;
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}

.status-pill.ready {
    background: rgba(16,185,129,0.15);
    color: #10B981;
    border: 1px solid rgba(16,185,129,0.3);
}

.status-pill.waiting {
    background: rgba(245,158,11,0.15);
    color: #F59E0B;
    border: 1px solid rgba(245,158,11,0.3);
}

/* ── MODEL RESULTS CARD ── */
.model-result-card {
    background: #111827;
    border: 1px solid #1E2740;
    border-radius: 14px;
    padding: 20px;
    margin-bottom: 12px;
}

.model-result-card .model-name {
    font-family: 'Syne', sans-serif;
    font-size: 1rem;
    font-weight: 700;
    color: #E8EAF0;
    margin-bottom: 12px;
}

/* ── DIVIDER ── */
hr {
    border-color: #1E2740 !important;
    margin: 1.5rem 0 !important;
}

/* ── HIDE STREAMLIT DEFAULTS ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 2rem !important; }
</style>
""", unsafe_allow_html=True)

# ── PLOTLY DARK TEMPLATE ──
PLOT_TEMPLATE = dict(
    layout=dict(
        paper_bgcolor="#111827",
        plot_bgcolor="#111827",
        font=dict(family="DM Sans", color="#8B95B0"),
        title=dict(font=dict(family="Syne", color="#E8EAF0", size=15)),
        xaxis=dict(gridcolor="#1E2740", linecolor="#1E2740"),
        yaxis=dict(gridcolor="#1E2740", linecolor="#1E2740"),
        legend=dict(bgcolor="#111827", bordercolor="#1E2740"),
        coloraxis_colorbar=dict(tickfont=dict(color="#8B95B0")),
    )
)

ACCENT_COLORS = ["#3B82F6", "#06B6D4", "#10B981", "#8B5CF6", "#F59E0B", "#EF4444"]

# ── SESSION STATE ──
for key in ["df", "df_clean", "model_results", "trained_models", "X", "y", "ai_insights", "scaler"]:
    if key not in st.session_state:
        st.session_state[key] = None

# ── SIDEBAR ──
with st.sidebar:
    st.markdown('<div class="sidebar-brand">📉 Churn Predictor</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-tagline">AI Retention Analytics</div>', unsafe_allow_html=True)

    # Status indicators
    data_status = "ready" if st.session_state.df is not None else "waiting"
    model_status = "ready" if model_exists() else "waiting"
    data_icon = "●" if data_status == "ready" else "○"
    model_icon = "●" if model_status == "ready" else "○"

    st.markdown(f"""
    <div style="margin-bottom:1.5rem;">
        <div style="display:flex;align-items:center;gap:8px;margin-bottom:6px;">
            <span class="status-pill {data_status}">{data_icon} Data</span>
            <span class="status-pill {model_status}">{model_icon} Models</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio("", [
        "🏠 Setup",
        "📊 Executive Dashboard",
        "👥 Customer Segments",
        "🔮 Predict Customer",
        "🤖 AI Recommendations",
        "📄 Download Report"
    ], label_visibility="collapsed")

    st.markdown("---")
    st.markdown('<div style="font-size:0.72rem;color:#2D3A5E;text-align:center;">XGBoost · SHAP · OpenRouter · Streamlit</div>', unsafe_allow_html=True)


# ── PAGE 1: SETUP ──
if page == "🏠 Setup":
    st.markdown('<div class="page-title">Setup</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Load your Telco dataset and train the prediction models</div>', unsafe_allow_html=True)

    uploaded = st.file_uploader("Upload CSV — IBM Telco Customer Churn dataset", type=["csv"])

    if uploaded:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
            tmp.write(uploaded.getbuffer())
            tmp_path = tmp.name

        try:
            with st.spinner("Loading and cleaning data..."):
                df = load_and_clean(tmp_path)
                st.session_state.df = df
                st.session_state.df_clean = df
                create_database(df)

            churn_rate = round((df["Churn"] == "Yes").mean() * 100, 1)
            monthly_rev = df['MonthlyCharges'].sum()
            avg_tenure = df['tenure'].mean()

            st.markdown('<div class="section-header">Dataset Overview</div>', unsafe_allow_html=True)
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.markdown(f'<div class="metric-card"><div class="metric-label">Total Customers</div><div class="metric-value">{len(df):,}</div></div>', unsafe_allow_html=True)
            with c2:
                st.markdown(f'<div class="metric-card danger"><div class="metric-label">Churn Rate</div><div class="metric-value">{churn_rate}%</div></div>', unsafe_allow_html=True)
            with c3:
                st.markdown(f'<div class="metric-card success"><div class="metric-label">Monthly Revenue</div><div class="metric-value">${monthly_rev:,.0f}</div></div>', unsafe_allow_html=True)
            with c4:
                st.markdown(f'<div class="metric-card"><div class="metric-label">Avg Tenure</div><div class="metric-value">{avg_tenure:.0f} <span style="font-size:1rem;color:#5A6380">mo</span></div></div>', unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            with st.expander("Preview data"):
                st.dataframe(df.head(20), use_container_width=True)

            st.markdown('<div class="section-header">Train Models</div>', unsafe_allow_html=True)
            st.markdown('<p style="color:#5A6380;font-size:0.9rem;margin-bottom:1rem;">Trains Logistic Regression, Random Forest, and XGBoost — compares accuracy, F1, and AUC-ROC.</p>', unsafe_allow_html=True)

            if st.button("🚀 Train ML Models", type="primary"):
                with st.spinner("Training 3 models — this takes ~30 seconds..."):
                    X, y = prepare_for_model(df)
                    results, trained, scaler, X_test, y_test = train_all_models(X, y)
                    st.session_state.model_results = results
                    st.session_state.trained_models = trained
                    st.session_state.X = X
                    st.session_state.y = y
                    st.session_state.scaler = scaler

                st.success("✅ All 3 models trained and saved.")

                for model_name, metrics in results.items():
                    with st.expander(f"📈 {model_name}"):
                        mc = st.columns(5)
                        mc[0].metric("Accuracy", f"{metrics['accuracy']}")
                        mc[1].metric("Precision", f"{metrics['precision']}")
                        mc[2].metric("Recall", f"{metrics['recall']}")
                        mc[3].metric("F1 Score", f"{metrics['f1']}")
                        mc[4].metric("AUC-ROC", f"{metrics['auc']}")

                st.info("Navigate to other pages using the sidebar.")

        except Exception as e:
            st.error(f"Error: {e}")
        finally:
            os.unlink(tmp_path)

    else:
        st.markdown("""
        <div style="background:#111827;border:1px solid #1E2740;border-radius:16px;padding:32px;text-align:center;margin-top:2rem;">
            <div style="font-size:2.5rem;margin-bottom:12px;">📂</div>
            <div style="font-family:'Syne',sans-serif;font-size:1.1rem;font-weight:700;color:#E8EAF0;margin-bottom:8px;">No data loaded yet</div>
            <div style="color:#5A6380;font-size:0.9rem;">Upload the IBM Telco Customer Churn CSV to get started.<br>Search "IBM Telco Customer Churn" on Kaggle.</div>
        </div>
        """, unsafe_allow_html=True)


# ── PAGE 2: EXECUTIVE DASHBOARD ──
elif page == "📊 Executive Dashboard":
    st.markdown('<div class="page-title">Executive Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Revenue impact, churn drivers, and high-risk customers</div>', unsafe_allow_html=True)

    if not db_exists():
        st.warning("Please upload data on the Setup page first.")
    else:
        rev = get_revenue_at_risk()
        if not rev.empty:
            st.markdown('<div class="section-header">Revenue at Risk</div>', unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown(f'<div class="metric-card danger"><div class="metric-label">Churned Customers</div><div class="metric-value">{int(rev["churned_customers"].iloc[0]):,}</div></div>', unsafe_allow_html=True)
            with c2:
                st.markdown(f'<div class="metric-card danger"><div class="metric-label">Monthly Revenue Lost</div><div class="metric-value">${float(rev["monthly_revenue_lost"].iloc[0]):,.0f}</div></div>', unsafe_allow_html=True)
            with c3:
                st.markdown(f'<div class="metric-card danger"><div class="metric-label">Total Revenue Lost</div><div class="metric-value">${float(rev["total_revenue_lost"].iloc[0]):,.0f}</div></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        col_a, col_b = st.columns(2)

        with col_a:
            df_contract = get_churn_by_contract()
            if not df_contract.empty:
                fig = px.bar(df_contract, x="Contract", y="churn_rate",
                    title="Churn Rate by Contract Type",
                    color="churn_rate", color_continuous_scale=[[0,"#1E3A5F"],[1,"#EF4444"]],
                    text="churn_rate")
                fig.update_traces(texttemplate="%{text}%", textposition="outside",
                    marker_line_width=0, textfont_color="#E8EAF0")
                fig.update_layout(**PLOT_TEMPLATE["layout"], height=360,
                    coloraxis_showscale=False, margin=dict(t=50,b=20,l=20,r=20))
                st.plotly_chart(fig, use_container_width=True)

        with col_b:
            df_tenure = get_churn_by_tenure()
            if not df_tenure.empty:
                fig2 = px.bar(df_tenure, x="tenure_group", y="churn_rate",
                    title="Churn Rate by Tenure Group",
                    color="churn_rate", color_continuous_scale=[[0,"#1E3A5F"],[1,"#F97316"]],
                    text="churn_rate")
                fig2.update_traces(texttemplate="%{text}%", textposition="outside",
                    marker_line_width=0, textfont_color="#E8EAF0")
                fig2.update_layout(**PLOT_TEMPLATE["layout"], height=360,
                    coloraxis_showscale=False, margin=dict(t=50,b=20,l=20,r=20))
                st.plotly_chart(fig2, use_container_width=True)

        df_service = get_churn_by_service()
        if not df_service.empty:
            fig3 = px.pie(df_service, values="churned", names="InternetService",
                title="Churned Customers by Internet Service",
                color_discrete_sequence=ACCENT_COLORS,
                hole=0.5)
            fig3.update_traces(textfont_color="#E8EAF0", textfont_size=13)
            fig3.update_layout(**PLOT_TEMPLATE["layout"], height=360,
                margin=dict(t=50,b=20,l=20,r=20))
            st.plotly_chart(fig3, use_container_width=True)

        st.markdown('<div class="section-header">Top 20 High-Risk Customers</div>', unsafe_allow_html=True)
        df_high = get_high_risk_customers()
        if not df_high.empty:
            st.dataframe(df_high, use_container_width=True)


# ── PAGE 3: CUSTOMER SEGMENTS ──
elif page == "👥 Customer Segments":
    st.markdown('<div class="page-title">Customer Segments</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Behavioural patterns across tenure, charges, contracts and services</div>', unsafe_allow_html=True)

    if st.session_state.df is None:
        st.warning("Please upload data on the Setup page first.")
    else:
        df = st.session_state.df

        col1, col2 = st.columns(2)
        with col1:
            fig1 = px.histogram(df, x="tenure", color="Churn",
                title="Tenure Distribution by Churn",
                barmode="overlay", nbins=30,
                color_discrete_map={"Yes": "#EF4444", "No": "#3B82F6"})
            fig1.update_layout(**PLOT_TEMPLATE["layout"], height=340,
                margin=dict(t=50,b=20,l=20,r=20))
            st.plotly_chart(fig1, use_container_width=True)

        with col2:
            fig2 = px.box(df, x="Churn", y="MonthlyCharges",
                title="Monthly Charges vs Churn",
                color="Churn",
                color_discrete_map={"Yes": "#EF4444", "No": "#3B82F6"})
            fig2.update_layout(**PLOT_TEMPLATE["layout"], height=340,
                margin=dict(t=50,b=20,l=20,r=20))
            st.plotly_chart(fig2, use_container_width=True)

        col3, col4 = st.columns(2)
        with col3:
            seg = df.groupby(["Contract", "Churn"]).size().reset_index(name="count")
            fig3 = px.bar(seg, x="Contract", y="count", color="Churn",
                title="Customers by Contract and Churn",
                barmode="group",
                color_discrete_map={"Yes": "#EF4444", "No": "#3B82F6"})
            fig3.update_layout(**PLOT_TEMPLATE["layout"], height=340,
                margin=dict(t=50,b=20,l=20,r=20))
            st.plotly_chart(fig3, use_container_width=True)

        with col4:
            df_eng = engineer_features(df)
            fig4 = px.histogram(df_eng, x="service_count", color="Churn",
                title="Number of Services vs Churn",
                barmode="overlay",
                color_discrete_map={"Yes": "#EF4444", "No": "#3B82F6"})
            fig4.update_layout(**PLOT_TEMPLATE["layout"], height=340,
                margin=dict(t=50,b=20,l=20,r=20))
            st.plotly_chart(fig4, use_container_width=True)

        st.markdown('<div class="section-header">Correlation Heatmap</div>', unsafe_allow_html=True)
        numeric_df = df.select_dtypes(include="number")
        numeric_df["Churn_num"] = (df["Churn"] == "Yes").astype(int)
        corr = numeric_df.corr()
        fig5 = px.imshow(corr, title="Feature Correlation Matrix",
            color_continuous_scale=[[0,"#1E3A8A"],[0.5,"#0D1221"],[1,"#7F1D1D"]],
            aspect="auto")
        fig5.update_layout(**PLOT_TEMPLATE["layout"], height=420,
            margin=dict(t=50,b=20,l=20,r=20))
        st.plotly_chart(fig5, use_container_width=True)


# ── PAGE 4: PREDICT ──
elif page == "🔮 Predict Customer":
    st.markdown('<div class="page-title">Predict Customer</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Enter customer details to get instant churn probability and personalised retention strategy</div>', unsafe_allow_html=True)

    if not model_exists():
        st.warning("Please train models on the Setup page first.")
    else:
        st.markdown('<div class="section-header">Customer Profile</div>', unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**Account**")
            tenure = st.slider("Tenure (months)", 0, 72, 12)
            monthly_charges = st.number_input("Monthly Charges ($)", 20.0, 120.0, 65.0)
            total_charges = st.number_input("Total Charges ($)", 0.0, 9000.0, monthly_charges * tenure)
            senior = st.selectbox("Senior Citizen", [0, 1])

        with col2:
            st.markdown("**Contract & Billing**")
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            payment = st.selectbox("Payment Method", [
                "Electronic check", "Mailed check",
                "Bank transfer (automatic)", "Credit card (automatic)"])
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])

        with col3:
            st.markdown("**Services & Demographics**")
            tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
            online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])
            partner = st.selectbox("Partner", ["Yes", "No"])

        customer = {
            "tenure": tenure,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
            "SeniorCitizen": senior,
            "Contract": contract,
            "InternetService": internet,
            "PaymentMethod": payment,
            "TechSupport": tech_support,
            "OnlineSecurity": online_security,
            "PaperlessBilling": paperless,
            "Dependents": dependents,
            "Partner": partner,
            "gender": "Male",
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "OnlineBackup": "No",
            "DeviceProtection": "No",
            "StreamingTV": "No",
            "StreamingMovies": "No",
        }

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🔮 Predict Churn Probability", type="primary"):
            try:
                result = predict_single_customer(customer, [])
                prob = result["churn_probability"]
                risk = result["risk_level"]
                color = result["risk_color"]

                # Badge colours
                badge_bg = "rgba(239,68,68,0.15)" if prob >= 70 else "rgba(245,158,11,0.15)" if prob >= 40 else "rgba(16,185,129,0.15)"
                badge_border = "#EF4444" if prob >= 70 else "#F59E0B" if prob >= 40 else "#10B981"

                col_result, col_gauge = st.columns([1, 1])

                with col_result:
                    st.markdown(f"""
                    <div style="background:{badge_bg};border:1px solid {badge_border};
                    border-radius:20px;padding:40px 32px;text-align:center;height:280px;
                    display:flex;flex-direction:column;justify-content:center;gap:8px;">
                        <div style="font-size:0.8rem;text-transform:uppercase;letter-spacing:0.1em;color:{badge_border};font-weight:600;">Churn Probability</div>
                        <div style="font-family:'Syne',sans-serif;font-size:5rem;font-weight:800;
                        letter-spacing:-0.04em;color:{badge_border};line-height:1;">{prob}%</div>
                        <div style="display:inline-block;background:{badge_bg};border:1px solid {badge_border};
                        border-radius:100px;padding:6px 18px;font-size:0.85rem;font-weight:700;
                        color:{badge_border};text-transform:uppercase;letter-spacing:0.08em;
                        align-self:center;">{risk}</div>
                    </div>
                    """, unsafe_allow_html=True)

                with col_gauge:
                    fig_gauge = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=prob,
                        number={"suffix": "%", "font": {"family": "Syne", "size": 40, "color": "#E8EAF0"}},
                        domain={"x": [0, 1], "y": [0, 1]},
                        title={"text": "Churn Risk Score", "font": {"family": "Syne", "color": "#8B95B0", "size": 14}},
                        gauge={
                            "axis": {"range": [0, 100], "tickfont": {"color": "#5A6380"}, "tickcolor": "#1E2740"},
                            "bar": {"color": badge_border, "thickness": 0.25},
                            "bgcolor": "#111827",
                            "bordercolor": "#1E2740",
                            "steps": [
                                {"range": [0, 40], "color": "#0D3326"},
                                {"range": [40, 70], "color": "#3D2A0A"},
                                {"range": [70, 100], "color": "#3D0A0A"}
                            ],
                            "threshold": {
                                "line": {"color": badge_border, "width": 3},
                                "thickness": 0.8,
                                "value": prob
                            }
                        }
                    ))
                    fig_gauge.update_layout(
                        paper_bgcolor="#111827",
                        plot_bgcolor="#111827",
                        height=280,
                        margin=dict(t=30, b=10, l=30, r=30)
                    )
                    st.plotly_chart(fig_gauge, use_container_width=True)

                st.markdown('<div class="section-header">🤖 AI Retention Strategy</div>', unsafe_allow_html=True)
                with st.spinner("Generating personalised retention strategy..."):
                    strategy = generate_retention_strategy(customer, prob)
                    st.markdown(f'<div class="strategy-box">{strategy}</div>', unsafe_allow_html=True)

            except Exception as e:
                st.error(f"Prediction error: {e}")


# ── PAGE 5: AI RECOMMENDATIONS ──
elif page == "🤖 AI Recommendations":
    st.markdown('<div class="page-title">AI Recommendations</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Executive retention brief generated by AI from your churn data</div>', unsafe_allow_html=True)

    if not db_exists():
        st.warning("Please upload data on the Setup page first.")
    else:
        if st.button("Generate AI Executive Brief", type="primary"):
            try:
                rev = get_revenue_at_risk()
                contract = get_churn_by_contract()
                tenure_df = get_churn_by_tenure()

                summary = {
                    "monthly_revenue_at_risk": float(rev["monthly_revenue_lost"].iloc[0]) if not rev.empty else 0,
                    "churned_customers": int(rev["churned_customers"].iloc[0]) if not rev.empty else 0,
                    "highest_churn_contract": contract.iloc[0]["Contract"] if not contract.empty else "Unknown",
                    "highest_churn_tenure": tenure_df.iloc[0]["tenure_group"] if not tenure_df.empty else "Unknown",
                    "model_best_auc": max(
                        st.session_state.model_results.values(),
                        key=lambda x: x["auc"]
                    )["auc"] if st.session_state.model_results else 0,
                }

                with st.spinner("AI analysing churn patterns and generating brief..."):
                    insights = generate_churn_insights(summary)
                    st.session_state.ai_insights = insights

            except Exception as e:
                st.error(f"Error: {e}")

        if st.session_state.ai_insights:
            st.markdown(f'<div class="strategy-box">{st.session_state.ai_insights}</div>', unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="background:#111827;border:1px dashed #1E2740;border-radius:16px;
            padding:48px;text-align:center;margin-top:1rem;">
                <div style="font-size:2rem;margin-bottom:12px;">🤖</div>
                <div style="font-family:'Syne',sans-serif;font-size:1rem;font-weight:700;
                color:#E8EAF0;margin-bottom:8px;">No brief generated yet</div>
                <div style="color:#5A6380;font-size:0.9rem;">Click the button above to generate your AI executive retention brief.</div>
            </div>
            """, unsafe_allow_html=True)


# ── PAGE 6: DOWNLOAD REPORT ──
elif page == "📄 Download Report":
    st.markdown('<div class="page-title">Download Report</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Export a full PDF summary of models, metrics, and AI insights</div>', unsafe_allow_html=True)

    if not db_exists() or st.session_state.model_results is None:
        st.warning("Please complete Setup and train models first.")
    else:
        rev = get_revenue_at_risk()

        # Report preview card
        st.markdown(f"""
        <div style="background:#111827;border:1px solid #1E2740;border-radius:20px;padding:32px;margin:1rem 0 2rem;">
            <div style="font-family:'Syne',sans-serif;font-size:1.2rem;font-weight:800;
            color:#E8EAF0;margin-bottom:20px;">Report Contents</div>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">
                <div style="color:#8B95B0;font-size:0.9rem;">✓ &nbsp;Executive summary</div>
                <div style="color:#8B95B0;font-size:0.9rem;">✓ &nbsp;Revenue at risk</div>
                <div style="color:#8B95B0;font-size:0.9rem;">✓ &nbsp;Model comparison (3 models)</div>
                <div style="color:#8B95B0;font-size:0.9rem;">✓ &nbsp;Accuracy, F1, AUC-ROC metrics</div>
                <div style="color:#8B95B0;font-size:0.9rem;">✓ &nbsp;AI retention recommendations</div>
                <div style="color:#8B95B0;font-size:0.9rem;">✓ &nbsp;Generated {datetime.now().strftime('%d %b %Y')}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Generate PDF Report", type="primary"):
            try:
                summary = {
                    "total_customers": len(st.session_state.df) if st.session_state.df is not None else 0,
                    "churned_customers": int(rev["churned_customers"].iloc[0]) if not rev.empty else 0,
                    "monthly_revenue_lost": f"${float(rev['monthly_revenue_lost'].iloc[0]):,.2f}" if not rev.empty else "$0",
                    "total_revenue_lost": f"${float(rev['total_revenue_lost'].iloc[0]):,.2f}" if not rev.empty else "$0",
                    "best_model": "XGBoost",
                    "best_auc": f"{st.session_state.model_results['XGBoost']['auc']}",
                }

                ai_text = st.session_state.ai_insights or "Run AI Recommendations first to include insights."
                pdf_bytes = generate_pdf_report(summary, st.session_state.model_results, ai_text)

                st.download_button(
                    "📑 Download PDF Report",
                    data=pdf_bytes,
                    file_name=f"churn_report_{datetime.now().strftime('%Y%m%d')}.pdf",
                    mime="application/pdf"
                )
                st.success("PDF ready — click above to download.")

            except Exception as e:
                st.error(f"PDF error: {e}")