import pandas as pd
import numpy as np
import pickle
import os
import shap
from sklearn.preprocessing import LabelEncoder
from model import load_model, get_feature_names


def load_scaler():
    path = 'models/scaler.pkl'
    if not os.path.exists(path):
        return None
    with open(path, 'rb') as f:
        return pickle.load(f)


def predict_single_customer(customer_dict, feature_names=None):
    # Load best model (XGBoost), scaler, feature names
    model = load_model('XGBoost')
    scaler = load_scaler()
    trained_features = get_feature_names()

    if model is None:
        raise ValueError("No trained model found. Train models first on Setup page.")
    if scaler is None:
        raise ValueError("No scaler found. Retrain models on Setup page.")

    df = pd.DataFrame([customer_dict])

    # Encode categoricals with LabelEncoder (same as training)
    le = LabelEncoder()
    for col in df.select_dtypes(include='object').columns:
        df[col] = le.fit_transform(df[col].astype(str))

    # TotalCharges may be string
    if 'TotalCharges' in df.columns:
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

    df = df.fillna(0)

    # Align columns to trained feature set
    for col in trained_features:
        if col not in df.columns:
            df[col] = 0
    df = df[trained_features]

    # Scale
    df_scaled = scaler.transform(df)

    prob = model.predict_proba(df_scaled)[0][1]
    prediction = int(prob >= 0.5)
    risk_level = "High Risk" if prob >= 0.7 else "Medium Risk" if prob >= 0.4 else "Low Risk"
    risk_color = "#E24B4A" if prob >= 0.7 else "#BA7517" if prob >= 0.4 else "#1D9E75"

    return {
        "churn_probability": round(float(prob) * 100, 1),
        "prediction": prediction,
        "risk_level": risk_level,
        "risk_color": risk_color
    }


def get_shap_explanation(X_sample, model, feature_names, top_n=10):
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
        if isinstance(shap_values, list):
            shap_vals = shap_values[1]
        else:
            shap_vals = shap_values
        if len(shap_vals.shape) > 1:
            vals = shap_vals[0]
        else:
            vals = shap_vals
        pairs = sorted(zip(feature_names, vals),
                       key=lambda x: abs(x[1]), reverse=True)[:top_n]
        return [{"feature": f, "impact": round(float(v), 4)} for f, v in pairs]
    except Exception as e:
        return [{"feature": "SHAP unavailable", "impact": 0}]