# AI Churn Predictor



[Live App](https://ai-churn-predictor-rj7ve27gcouuduchxyidqf.streamlit.app)

Business Problem
Customer churn costs businesses far more than retention. This tool allows any business analyst to upload CRM data and instantly identify which customers are at risk of churning — with AI-generated retention strategies.

 What It Does
- Upload customer CRM data (CSV)
- Churn Prediction — XGBoost model scores each customer's churn probability
- Feature Importance — SHAP values explain WHY each customer is at risk
- Segment Analysis — Breaks down churn risk by customer segment
- AI Retention Strategies — OpenRouter AI generates personalised retention recommendations
- PDF Report — Downloadable churn analysis report

 Tech Stack
| Tool | Purpose |

| Python | Core logic |
| Streamlit | Web application |
| XGBoost | Churn prediction model |
| SHAP | Model explainability |
| OpenRouter AI | Retention strategy generation |
| FPDF2 | Automated PDF reports |

 Key Features
- No ML knowledge required — upload CSV and get results
- Churn probability score per customer (0–100%)
- SHAP waterfall charts showing top churn drivers
- Actionable AI retention recommendations
- Downloadable PDF report

 How to Run Locally
```bash
git clone https://github.com/Tjraj/AI-CHURN-PREDICTOR
cd AI-CHURN-PREDICTOR
pip install -r requirements.txt
streamlit run app.py
```


