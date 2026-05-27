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

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

h1, h2, h3 {
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    letter-spacing: -0.3px !important;
    line-height: 1.3 !important;
}

h1 { font-size: 2rem !important; }
h2 { font-size: 1.4rem !important; }
h3 { font-size: 1.1rem !important; }
</style>
""", unsafe_allow_html=True)

# Session state
for key in ["df", "df_clean", "model_results", "trained_models",
            "X", "y", "ai_insights", "scaler"]:
    if key not in st.session_state:
        st.session_state[key] = None

st.sidebar.title("📉 AI Churn Predictor")
st.sidebar.caption("Customer Retention Analytics Platform")

page = st.sidebar.radio("Navigate", [
    "🏠 Setup",
    "📊 Executive Dashboard",
    "👥 Customer Segments",
    "🔮 Predict Customer",
    "🤖 AI Recommendations",
    "📄 Download Report"
])

st.sidebar.markdown("---")
st.sidebar.caption("Built with: Python · XGBoost · SHAP · Groq AI · Streamlit")
st.sidebar.caption("Uses Projects 1, 2 & 3 components")

# ── PAGE 1: SETUP ──
if page == "🏠 Setup":
    st.title("🏠 Setup — Load Data and Train Models")

    uploaded = st.file_uploader("Upload CSV — IBM Telco Customer Churn", type=["csv"])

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

            st.success(f"✅ Loaded {len(df):,} customers × {len(df.columns)} columns")

            col1, col2, col3, col4 = st.columns(4)
            churn_rate = round((df["Churn"] == "Yes").mean() * 100, 1)
            col1.metric("Total customers", f"{len(df):,}")
            col2.metric("Churn rate", f"{churn_rate}%")
            col3.metric("Monthly revenue", f"${df['MonthlyCharges'].sum():,.0f}")
            col4.metric("Avg tenure", f"{df['tenure'].mean():.0f} months")

            with st.expander("Preview data"):
                st.dataframe(df.head(20), use_container_width=True)

            if st.button("🚀 Train ML Models", type="primary"):
                with st.spinner("Training Logistic Regression, Random Forest and XGBoost..."):
                    X, y = prepare_for_model(df)
                    results, trained, scaler, X_test, y_test = train_all_models(X, y)
                    st.session_state.model_results = results
                    st.session_state.trained_models = trained
                    st.session_state.X = X
                    st.session_state.y = y
                    st.session_state.scaler = scaler

                st.success("✅ All models trained successfully!")

                for model_name, metrics in results.items():
                    with st.expander(f"{model_name} Results"):
                        mc = st.columns(5)
                        mc[0].metric("Accuracy", f"{metrics['accuracy']}%")
                        mc[1].metric("Precision", f"{metrics['precision']}%")
                        mc[2].metric("Recall", f"{metrics['recall']}%")
                        mc[3].metric("F1 Score", f"{metrics['f1']}%")
                        mc[4].metric("AUC-ROC", f"{metrics['auc']}%")

                st.info("Navigate to other pages using the sidebar.")

        except Exception as e:
            st.error(f"Error: {e}")
        finally:
            os.unlink(tmp_path)

# ── PAGE 2: EXECUTIVE DASHBOARD ──
elif page == "📊 Executive Dashboard":
    st.title("📊 Executive Dashboard")
    st.caption("Revenue impact, churn drivers, and high-risk customers")

    if not db_exists():
        st.warning("Please upload data on the Setup page first.")
    else:
        rev = get_revenue_at_risk()
        if not rev.empty:
            col1, col2, col3 = st.columns(3)
            col1.metric("Churned customers", f"{int(rev['churned_customers'].iloc[0]):,}")
            col2.metric("Monthly revenue lost", f"${float(rev['monthly_revenue_lost'].iloc[0]):,.0f}")
            col3.metric("Total revenue lost", f"${float(rev['total_revenue_lost'].iloc[0]):,.0f}")

        col_a, col_b = st.columns(2)

        with col_a:
            df_contract = get_churn_by_contract()
            if not df_contract.empty:
                fig = px.bar(df_contract, x="Contract", y="churn_rate",
                    title="Churn Rate by Contract Type",
                    color="churn_rate", color_continuous_scale="Reds",
                    text="churn_rate")
                fig.update_traces(texttemplate="%{text}%", textposition="outside")
                fig.update_layout(template="plotly_white", height=350)
                st.plotly_chart(fig, use_container_width=True)

        with col_b:
            df_tenure = get_churn_by_tenure()
            if not df_tenure.empty:
                fig2 = px.bar(df_tenure, x="tenure_group", y="churn_rate",
                    title="Churn Rate by Tenure Group",
                    color="churn_rate", color_continuous_scale="Oranges",
                    text="churn_rate")
                fig2.update_traces(texttemplate="%{text}%", textposition="outside")
                fig2.update_layout(template="plotly_white", height=350)
                st.plotly_chart(fig2, use_container_width=True)

        df_service = get_churn_by_service()
        if not df_service.empty:
            fig3 = px.pie(df_service, values="churned", names="InternetService",
                title="Churned Customers by Internet Service",
                color_discrete_sequence=px.colors.qualitative.Set2)
            fig3.update_layout(template="plotly_white", height=350)
            st.plotly_chart(fig3, use_container_width=True)

        st.subheader("Top 20 High-Risk Lost Customers")
        df_high = get_high_risk_customers()
        if not df_high.empty:
            st.dataframe(df_high, use_container_width=True)

# ── PAGE 3: CUSTOMER SEGMENTS ──
elif page == "👥 Customer Segments":
    st.title("👥 Customer Segments Analysis")

    if st.session_state.df is None:
        st.warning("Please upload data on the Setup page first.")
    else:
        df = st.session_state.df

        col1, col2 = st.columns(2)

        with col1:
            fig1 = px.histogram(df, x="tenure", color="Churn",
                title="Tenure Distribution by Churn",
                barmode="overlay", nbins=30,
                color_discrete_map={"Yes": "#E24B4A", "No": "#1D9E75"})
            fig1.update_layout(template="plotly_white", height=320)
            st.plotly_chart(fig1, use_container_width=True)

        with col2:
            fig2 = px.box(df, x="Churn", y="MonthlyCharges",
                title="Monthly Charges vs Churn",
                color="Churn",
                color_discrete_map={"Yes": "#E24B4A", "No": "#1D9E75"})
            fig2.update_layout(template="plotly_white", height=320)
            st.plotly_chart(fig2, use_container_width=True)

        col3, col4 = st.columns(2)
        with col3:
            seg = df.groupby(["Contract", "Churn"]).size().reset_index(name="count")
            fig3 = px.bar(seg, x="Contract", y="count", color="Churn",
                title="Customers by Contract and Churn",
                barmode="group",
                color_discrete_map={"Yes": "#E24B4A", "No": "#1D9E75"})
            fig3.update_layout(template="plotly_white", height=320)
            st.plotly_chart(fig3, use_container_width=True)

        with col4:
            df_eng = engineer_features(df)
            fig4 = px.histogram(df_eng, x="service_count", color="Churn",
                title="Number of Services vs Churn",
                barmode="overlay",
                color_discrete_map={"Yes": "#E24B4A", "No": "#1D9E75"})
            fig4.update_layout(template="plotly_white", height=320)
            st.plotly_chart(fig4, use_container_width=True)

        numeric_df = df.select_dtypes(include="number")
        numeric_df["Churn_num"] = (df["Churn"] == "Yes").astype(int)
        corr = numeric_df.corr()
        fig5 = px.imshow(corr, title="Correlation Heatmap",
            color_continuous_scale="RdBu", aspect="auto")
        fig5.update_layout(height=400)
        st.plotly_chart(fig5, use_container_width=True)

# ── PAGE 4: PREDICT ──
elif page == "🔮 Predict Customer":
    st.title("🔮 Predict Customer Churn")
    st.caption("Enter customer details to get instant churn probability and personalised retention strategy")

    if not model_exists():
        st.warning("Please train models on the Setup page first.")
    else:
        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("Account")
            tenure = st.slider("Tenure (months)", 0, 72, 12)
            monthly_charges = st.number_input("Monthly Charges ($)", 20.0, 120.0, 65.0)
            total_charges = st.number_input("Total Charges ($)", 0.0, 9000.0, monthly_charges * tenure)
            senior = st.selectbox("Senior Citizen", [0, 1])

        with col2:
            st.subheader("Contract & Billing")
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            payment = st.selectbox("Payment Method", [
                "Electronic check", "Mailed check",
                "Bank transfer (automatic)", "Credit card (automatic)"])
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])

        with col3:
            st.subheader("Services & Demographics")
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

        if st.button("🔮 Predict Churn Probability", type="primary"):
            try:
                result = predict_single_customer(customer, [])
                prob = result["churn_probability"]
                risk = result["risk_level"]
                color = result["risk_color"]

                col_res1, col_res2 = st.columns(2)

                with col_res1:
                    st.markdown(f"""
                    <div style='background:{color}20;border:2px solid {color};
                    border-radius:12px;padding:28px;text-align:center;margin:16px 0;'>
                    <p style='color:{color};font-size:13px;font-weight:600;
                    letter-spacing:2px;margin:0;'>CHURN PROBABILITY</p>
                    <h1 style='color:{color};font-size:3.5rem;margin:8px 0;
                    font-family:Inter,sans-serif;'>{prob}%</h1>
                    <p style='color:{color};font-size:14px;font-weight:600;margin:0;'>{risk}</p>
                    </div>
                    """, unsafe_allow_html=True)

                with col_res2:
                    fig_gauge = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=prob,
                        title={"text": "Churn Risk Score"},
                        gauge={
                            "axis": {"range": [0, 100]},
                            "bar": {"color": color},
                            "steps": [
                                {"range": [0, 40], "color": "#E1F5EE"},
                                {"range": [40, 70], "color": "#FAEEDA"},
                                {"range": [70, 100], "color": "#FCEBEB"}
                            ]
                        }
                    ))
                    fig_gauge.update_layout(height=280, margin=dict(t=40, b=0))
                    st.plotly_chart(fig_gauge, use_container_width=True)

                st.subheader("🤖 AI Retention Strategy")
                with st.spinner("Generating personalised strategy..."):
                    strategy = generate_retention_strategy(customer, prob)
                    st.markdown(strategy)

            except Exception as e:
                st.error(f"Prediction error: {e}")

# ── PAGE 5: AI RECOMMENDATIONS ──
elif page == "🤖 AI Recommendations":
    st.title("🤖 AI Retention Recommendations")
    st.caption("Executive brief generated by Groq AI based on your churn data")

    if not db_exists():
        st.warning("Please upload data on the Setup page first.")
    else:
        if st.button("Generate AI Executive Brief", type="primary"):
            try:
                rev = get_revenue_at_risk()
                contract = get_churn_by_contract()
                tenure = get_churn_by_tenure()

                summary = {
                    "monthly_revenue_at_risk": float(rev["monthly_revenue_lost"].iloc[0]) if not rev.empty else 0,
                    "churned_customers": int(rev["churned_customers"].iloc[0]) if not rev.empty else 0,
                    "highest_churn_contract": contract.iloc[0]["Contract"] if not contract.empty else "Unknown",
                    "highest_churn_tenure": tenure.iloc[0]["tenure_group"] if not tenure.empty else "Unknown",
                    "model_best_auc": max(
                        st.session_state.model_results.values(),
                        key=lambda x: x["auc"]
                    )["auc"] if st.session_state.model_results else 0,
                }

                with st.spinner("AI generating retention brief..."):
                    insights = generate_churn_insights(summary)
                    st.session_state.ai_insights = insights

                st.markdown(insights)

            except Exception as e:
                st.error(f"Error: {e}")

        elif st.session_state.ai_insights:
            st.markdown(st.session_state.ai_insights)
        else:
            st.info("Click the button above to generate your AI retention brief.")

# ── PAGE 6: DOWNLOAD REPORT ──
elif page == "📄 Download Report":
    st.title("📄 Download PDF Report")
    st.caption("Full churn analysis report with model results and AI recommendations")

    if not db_exists() or st.session_state.model_results is None:
        st.warning("Please complete Setup and train models first.")
    else:
        if st.button("Generate Report", type="primary"):
            try:
                rev = get_revenue_at_risk()
                summary = {
                    "total_customers": len(st.session_state.df) if st.session_state.df is not None else 0,
                    "churned_customers": int(rev["churned_customers"].iloc[0]) if not rev.empty else 0,
                    "monthly_revenue_lost": f"${float(rev['monthly_revenue_lost'].iloc[0]):,.2f}" if not rev.empty else "$0",
                    "total_revenue_lost": f"${float(rev['total_revenue_lost'].iloc[0]):,.2f}" if not rev.empty else "$0",
                    "best_model": "XGBoost",
                    "best_auc": f"{st.session_state.model_results['XGBoost']['auc']}%",
                }

                ai_text = st.session_state.ai_insights or "Run AI Recommendations first."
                pdf_bytes = generate_pdf_report(
                    summary, st.session_state.model_results, ai_text)

                st.download_button(
                    "📑 Download PDF Report",
                    data=pdf_bytes,
                    file_name=f"churn_report_{datetime.now().strftime('%Y%m%d')}.pdf",
                    mime="application/pdf"
                )
                st.success("Report ready — click above to download.")

            except Exception as e:
                st.error(f"PDF error: {e}")
