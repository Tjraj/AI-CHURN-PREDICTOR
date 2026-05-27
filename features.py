import pandas as pd
import numpy as np


def detect_churn_column(df):
    """Find churn column regardless of name/case."""
    for col in df.columns:
        if col.lower() in ["churn", "churned", "is_churn", "churn_flag", "exited", "target", "churn_label"]:
            return col
    return None


def detect_tenure_column(df):
    for col in df.columns:
        if col.lower() in ["tenure", "months", "age_months", "customer_age"]:
            return col
    return None


def detect_monthly_column(df):
    for col in df.columns:
        if col.lower() in ["monthlycharges", "monthly_charges", "balance",
                           "estimatedsalary", "revenue", "monthly_revenue"]:
            return col
    return None


def detect_total_column(df):
    for col in df.columns:
        if col.lower() in ["totalcharges", "total_charges", "totalrevenue",
                           "total_revenue", "total revenue"]:
            return col
    return None


def normalize_churn(series):
    """Convert Yes/No, True/False, 1/0 → Yes/No string."""
    s = series.astype(str).str.strip().str.lower()
    return s.map(lambda x: "Yes" if x in ["yes", "true", "1"] else "No")


def load_and_clean(filepath):
    df = pd.read_csv(filepath)
    df.columns = df.columns.str.strip()

    # Normalize TotalCharges if exists
    total_col = detect_total_column(df)
    if total_col:
        df[total_col] = pd.to_numeric(df[total_col], errors="coerce")
        df[total_col] = df[total_col].fillna(df[total_col].median())

    # Fill nulls
    for col in df.select_dtypes(include="number").columns:
        df[col] = df[col].fillna(df[col].median())
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].fillna(df[col].mode()[0] if len(df[col].mode()) > 0 else "Unknown")

    # Normalize churn column to "Churn" with Yes/No values
    churn_col = detect_churn_column(df)
    if churn_col and churn_col != "Churn":
        df = df.rename(columns={churn_col: "Churn"})
    if "Churn" in df.columns:
        df["Churn"] = normalize_churn(df["Churn"])

    return df


def engineer_features(df):
    df = df.copy()

    ten_col = detect_tenure_column(df)
    mon_col = detect_monthly_column(df)
    tot_col = detect_total_column(df)

    # Tenure group
    if ten_col:
        df["tenure_group"] = pd.cut(df[ten_col],
            bins=[0, 12, 24, 48, 9999],
            labels=["0-12m", "13-24m", "25-48m", "49+m"])
        if tot_col:
            df["avg_monthly_spend"] = df[tot_col] / (df[ten_col] + 1)

    # Service count — Telco only
    service_cols = [c for c in ["PhoneService", "MultipleLines", "InternetService",
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies"] if c in df.columns]
    if service_cols:
        df["service_count"] = df[service_cols].apply(
            lambda row: sum(1 for v in row if str(v) not in
                ["No", "No internet service", "No phone service", "nan"]), axis=1)
    else:
        df["service_count"] = 0

    # High value flag
    if mon_col:
        df["is_high_value"] = (df[mon_col] > df[mon_col].median()).astype(int)

    # Vulnerable customer — Telco only
    if "SeniorCitizen" in df.columns and "TechSupport" in df.columns:
        df["vulnerable_customer"] = (
            (df["SeniorCitizen"] == 1) & (df["TechSupport"] == "No")
        ).astype(int)

    return df


def prepare_for_model(df):
    df = engineer_features(df)

    # Target
    if "Churn" not in df.columns:
        raise ValueError("No churn column found in dataset.")
    y = (df["Churn"] == "Yes").astype(int)

    # Drop non-feature columns
    drop_cols = ["customerID", "CustomerId", "customer_id", "Churn",
                 "tenure_group", "Surname", "RowNumber"]
    df_model = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # Encode categoricals
    df_model = pd.get_dummies(df_model, drop_first=True)

    # Convert bools to int
    bool_cols = df_model.select_dtypes(include="bool").columns
    df_model[bool_cols] = df_model[bool_cols].astype(int)

    return df_model, y


def get_feature_names(df):
    df = engineer_features(df)
    drop_cols = ["customerID", "CustomerId", "customer_id", "Churn",
                 "tenure_group", "Surname", "RowNumber"]
    df_model = df.drop(columns=[c for c in drop_cols if c in df.columns])
    df_model = pd.get_dummies(df_model, drop_first=True)
    return list(df_model.columns)


def get_numeric_cols(df):
    """Return numeric columns excluding churn."""
    return [c for c in df.select_dtypes(include="number").columns
            if c.lower() not in ["churn", "exited"]]


def get_categorical_cols(df):
    """Return categorical columns excluding churn/id."""
    skip = ["churn", "exited", "customerid", "customerid", "surname", "rownumber"]
    return [c for c in df.select_dtypes(include="object").columns
            if c.lower() not in skip]