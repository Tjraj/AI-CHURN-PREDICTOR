import sqlite3
import pandas as pd
import os

DB_PATH = "churn_data.db"


def create_database(df):
    """Always replace DB with fresh uploaded data."""
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    conn = sqlite3.connect(DB_PATH)
    df.to_sql("customers", conn, if_exists="replace", index=False)
    conn.close()


def run_query(sql, fallback=None):
    if not db_exists():
        return fallback if fallback is not None else pd.DataFrame()
    conn = sqlite3.connect(DB_PATH)
    try:
        result = pd.read_sql_query(sql, conn)
    except Exception:
        result = fallback if fallback is not None else pd.DataFrame()
    finally:
        conn.close()
    return result


def get_columns():
    """Return list of columns in customers table."""
    if not db_exists():
        return []
    conn = sqlite3.connect(DB_PATH)
    try:
        cur = conn.execute("PRAGMA table_info(customers)")
        cols = [row[1] for row in cur.fetchall()]
    except Exception:
        cols = []
    finally:
        conn.close()
    return cols


def find_col(candidates, cols):
    """Return first matching column from candidates list."""
    for c in candidates:
        if c in cols:
            return c
    return None


def get_churn_by_contract():
    cols = get_columns()
    grp = find_col(["Contract", "Geography", "country", "segment", "plan", "product_type"], cols)
    if not grp:
        return pd.DataFrame()
    return run_query(f"""
        SELECT {grp} as Contract,
               COUNT(*) as total_customers,
               SUM(CASE WHEN Churn='Yes' THEN 1 ELSE 0 END) as churned,
               ROUND(100.0 * SUM(CASE WHEN Churn='Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) as churn_rate
        FROM customers
        GROUP BY {grp}
        ORDER BY churn_rate DESC
    """)


def get_churn_by_tenure():
    cols = get_columns()
    ten = find_col(["tenure", "Tenure", "months", "age_months", "customer_age"], cols)
    if not ten:
        return pd.DataFrame()
    return run_query(f"""
        SELECT
            CASE
                WHEN {ten} <= 12 THEN '0-12 months'
                WHEN {ten} <= 24 THEN '13-24 months'
                WHEN {ten} <= 48 THEN '25-48 months'
                ELSE '49+ months'
            END as tenure_group,
            COUNT(*) as total,
            SUM(CASE WHEN Churn='Yes' THEN 1 ELSE 0 END) as churned,
            ROUND(100.0 * SUM(CASE WHEN Churn='Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) as churn_rate
        FROM customers
        GROUP BY tenure_group
        ORDER BY churn_rate DESC
    """)


def get_revenue_at_risk():
    cols = get_columns()
    m = find_col(["MonthlyCharges", "Balance", "monthly_charges", "EstimatedSalary", "revenue", "monthly_revenue"], cols)
    t = find_col(["TotalCharges", "total_charges", "TotalRevenue", "total_revenue", "Total Revenue"], cols)
    me = f"SUM(CASE WHEN Churn='Yes' THEN {m} ELSE 0 END)" if m else "0"
    te = f"SUM(CASE WHEN Churn='Yes' THEN {t} ELSE 0 END)" if t else "0"
    return run_query(f"""
        SELECT
            ROUND({me}, 2) as monthly_revenue_lost,
            ROUND({te}, 2) as total_revenue_lost,
            COUNT(CASE WHEN Churn='Yes' THEN 1 END) as churned_customers
        FROM customers
    """)


def get_churn_by_service():
    cols = get_columns()
    svc = find_col(["InternetService", "NumOfProducts", "service_type", "product", "plan_type"], cols)
    if not svc:
        return pd.DataFrame()
    return run_query(f"""
        SELECT {svc} as InternetService,
               COUNT(*) as total,
               SUM(CASE WHEN Churn='Yes' THEN 1 ELSE 0 END) as churned,
               ROUND(100.0 * SUM(CASE WHEN Churn='Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) as churn_rate
        FROM customers
        GROUP BY {svc}
        ORDER BY churn_rate DESC
    """)


def get_high_risk_customers():
    cols = get_columns()
    id_c = find_col(["customerID", "CustomerId", "customer_id", "id", "ID", "Surname"], cols)
    ten  = find_col(["tenure", "Tenure", "Age", "age"], cols)
    mon  = find_col(["MonthlyCharges", "Balance", "EstimatedSalary", "monthly_charges"], cols)
    con  = find_col(["Contract", "Geography", "CreditScore"], cols)
    net  = find_col(["InternetService", "NumOfProducts", "HasCrCard"], cols)

    sel  = ", ".join([c for c in [id_c, ten, mon, con, net] if c]) or "*"
    whr  = f"AND {mon} > (SELECT AVG({mon}) FROM customers)" if mon else ""
    ord_ = f"ORDER BY {mon} DESC" if mon else ""

    return run_query(f"""
        SELECT {sel}
        FROM customers
        WHERE Churn='Yes'
        {whr}
        {ord_}
        LIMIT 20
    """)


def db_exists():
    return os.path.exists(DB_PATH)