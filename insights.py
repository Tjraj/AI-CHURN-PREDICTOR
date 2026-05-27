import json
import os
import time
import requests
import numpy as np
from dotenv import load_dotenv
from pathlib import Path

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

API_KEY = None

try:
    import streamlit as st
    API_KEY = st.secrets.get("OPENROUTER_API_KEY")
except Exception:
    pass

if not API_KEY:
    API_KEY = os.getenv("OPENROUTER_API_KEY")

if not API_KEY:
    from dotenv import load_dotenv
    from pathlib import Path
    load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")
    API_KEY = os.getenv("OPENROUTER_API_KEY")


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        if isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def _call_api(prompt, max_tokens=1024):
    """Shared OpenRouter API caller."""
    if not API_KEY:
        return "Error: API key not found. Add OPENROUTER_API_KEY to .env file."

    headers = {
        "Authorization": "Bearer " + API_KEY,
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost:8501",
        "X-Title": "AI Churn Predictor"
    }
    body = {
        "model": "openai/gpt-oss-20b:free",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens
    }

    for attempt in range(3):
        try:
            r = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers=headers, json=body, timeout=60
            )
            data = r.json()
            if "choices" in data:
                return data["choices"][0]["message"]["content"]
            if "error" in data:
                msg = data["error"].get("message", str(data["error"]))
                code = data["error"].get("code", "")
                if code == 429 or "rate" in msg.lower():
                    time.sleep(5)
                    continue
                return "API Error: " + msg
            return "Unexpected response: " + str(data)
        except Exception as e:
            if attempt < 2:
                time.sleep(3)
                continue
            return "Error: " + str(e)
    return "Failed after 3 attempts."


def generate_churn_insights(summary):
    prompt = f"""You are a senior customer retention analyst at a telecom company.
Analyse this churn data and provide:
1. Key churn drivers and patterns
2. Highest risk customer segments
3. Revenue impact assessment
4. 5 specific retention strategies with expected impact
5. Priority actions for the next 30 days

Data Summary:
{json.dumps(summary, indent=2, cls=NumpyEncoder)}

Write as a professional executive retention brief. Be specific with numbers. Max 400 words."""
    return _call_api(prompt, max_tokens=1024)


def generate_retention_strategy(customer_data, churn_prob):
    prompt = f"""You are a customer retention specialist.
A customer has {churn_prob}% probability of churning.
Customer profile: {json.dumps(customer_data, cls=NumpyEncoder)}

Generate:
1. Top 3 reasons this customer might churn
2. Personalised retention offer (discount, upgrade, or support)
3. Best communication channel and timing
4. Expected retention probability if strategy is applied

Be specific and actionable. Max 200 words."""
    return _call_api(prompt, max_tokens=512)