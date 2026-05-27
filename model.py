import pandas as pd
import numpy as np
import pickle
import os
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, roc_auc_score,
                             confusion_matrix)
from sklearn.preprocessing import LabelEncoder, StandardScaler
import xgboost as xgb


def train_models(df):
    """Train LogReg, RandomForest, XGBoost from raw df. Return metrics + models."""

    df = df.copy()
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

    drop_cols = ['customerID']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    le = LabelEncoder()
    for col in df.select_dtypes(include='object').columns:
        if col != 'Churn':
            df[col] = le.fit_transform(df[col].astype(str))

    if df['TotalCharges'].dtype == object:
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df = df.fillna(df.median(numeric_only=True))

    X = df.drop('Churn', axis=1)
    y = df['Churn']

    return train_all_models(X, y)


def train_all_models(X, y):
    """Train all 3 models from pre-processed X, y. Return results, trained, scaler, X_test, y_test."""

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'XGBoost': xgb.XGBClassifier(n_estimators=100, random_state=42,
                                      eval_metric='logloss', verbosity=0)
    }

    results = {}
    trained = {}
    os.makedirs('models', exist_ok=True)

    for name, model in models.items():
        model.fit(X_train_s, y_train)
        y_pred = model.predict(X_test_s)
        y_prob = model.predict_proba(X_test_s)[:, 1]

        results[name] = {
            'accuracy': round(accuracy_score(y_test, y_pred) * 100, 2),
            'precision': round(precision_score(y_test, y_pred) * 100, 2),
            'recall': round(recall_score(y_test, y_pred) * 100, 2),
            'f1': round(f1_score(y_test, y_pred) * 100, 2),
            'auc': round(roc_auc_score(y_test, y_prob) * 100, 2),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist()
        }
        trained[name] = model

        safe_name = name.replace(' ', '_').lower()
        with open(f'models/{safe_name}.pkl', 'wb') as f:
            pickle.dump(model, f)

    with open('models/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    with open('models/feature_names.pkl', 'wb') as f:
        pickle.dump(list(X.columns), f)

    return results, trained, scaler, X_test_s, y_test


def model_exists():
    """Check if trained models exist on disk."""
    return os.path.exists('models/feature_names.pkl')


def load_model(model_name):
    """Load saved model by display name."""
    safe_name = model_name.replace(' ', '_').lower()
    path = f'models/{safe_name}.pkl'
    if not os.path.exists(path):
        return None
    with open(path, 'rb') as f:
        return pickle.load(f)


def get_feature_names():
    """Load saved feature names."""
    path = 'models/feature_names.pkl'
    if not os.path.exists(path):
        return []
    with open(path, 'rb') as f:
        return pickle.load(f)