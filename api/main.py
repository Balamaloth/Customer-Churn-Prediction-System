"""
Phase 6 — FastAPI Backend
Run: uvicorn main:app --reload
Endpoints:
  POST /predict        — single customer prediction
  POST /predict-batch  — CSV batch prediction
  GET  /health         — health check
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
import pickle, io, os
import pandas as pd
import numpy as np

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predicts which customers are likely to churn",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load model ───────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "../models/churn_model.pkl")

with open(MODEL_PATH, "rb") as f:
    bundle = pickle.load(f)

model         = bundle["model"]
scaler        = bundle["scaler"]
encoders      = bundle["encoders"]
feature_names = bundle["feature_names"]
model_name    = bundle["model_name"]

# ── Input schema ─────────────────────────────────────────────────────────────
class CustomerInput(BaseModel):
    tenure:             int   = Field(..., ge=0,   le=72,   example=12)
    senior_citizen:     int   = Field(..., ge=0,   le=1,    example=0)
    partner:            str   = Field(...,                   example="Yes")
    dependents:         str   = Field(...,                   example="No")
    phone_service:      str   = Field(...,                   example="Yes")
    internet_service:   str   = Field(...,                   example="Fiber optic")
    tech_support:       str   = Field(...,                   example="No")
    streaming_tv:       str   = Field(...,                   example="No")
    contract:           str   = Field(...,                   example="Month-to-month")
    paperless_billing:  str   = Field(...,                   example="Yes")
    payment_method:     str   = Field(...,                   example="Electronic check")
    monthly_charges:    float = Field(..., ge=0,   le=200,  example=85.5)
    total_charges:      float = Field(..., ge=0,             example=1026.0)
    support_calls:      int   = Field(..., ge=0,             example=3)

def preprocess(data: dict) -> pd.DataFrame:
    df = pd.DataFrame([data])

    # Encode categorical
    for col, le in encoders.items():
        if col in df.columns:
            try:
                df[col] = le.transform(df[col])
            except ValueError:
                df[col] = 0

    # Feature engineering (must match training)
    df["monthly_per_tenure"]  = (df["monthly_charges"] / (df["tenure"] + 1)).round(3)
    df["high_support"]        = (df["support_calls"] > 3).astype(int)
    month_enc = encoders["contract"].transform(["Month-to-month"])[0]
    fiber_enc = encoders["internet_service"].transform(["Fiber optic"])[0]
    df["is_month_to_month"]   = (df["contract"] == month_enc).astype(int)
    df["fiber_user"]          = (df["internet_service"] == fiber_enc).astype(int)

    return df[feature_names]

def risk_label(prob: float) -> str:
    if prob >= 0.70: return "High Risk"
    if prob >= 0.40: return "Medium Risk"
    return "Low Risk"

def recommendation(prob: float, data: dict) -> str:
    if prob < 0.40:
        return "Customer is stable. No immediate action needed."
    tips = []
    if data.get("contract") == "Month-to-month":
        tips.append("offer a discounted annual contract")
    if data.get("monthly_charges", 0) > 70:
        tips.append("provide a loyalty discount on monthly charges")
    if data.get("support_calls", 0) > 2:
        tips.append("escalate to a senior support agent")
    if data.get("internet_service") == "Fiber optic":
        tips.append("check service quality and offer a speed upgrade")
    if not tips:
        tips.append("send a personalised retention offer")
    return "Action: " + "; ".join(tips).capitalize() + "."

# ── Routes ───────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "model": model_name, "auc": bundle["auc"]}

@app.post("/predict")
def predict(customer: CustomerInput):
    try:
        data = customer.model_dump()
        X    = preprocess(data)
        prob = float(model.predict_proba(X)[0][1])
        return {
            "churn_probability": round(prob, 4),
            "churn_prediction":  int(prob >= 0.5),
            "risk_level":        risk_label(prob),
            "recommendation":    recommendation(prob, customer.model_dump()),
        }
    except Exception as e:
        raise HTTPException(status_code=422, detail=str(e))

@app.post("/predict-batch")
async def predict_batch(file: UploadFile = File(...)):
    try:
        content = await file.read()
        df_raw  = pd.read_csv(io.StringIO(content.decode()))

        # Keep customer_id if present
        ids = df_raw["customer_id"].tolist() if "customer_id" in df_raw.columns else \
              [f"CUST-{i:04d}" for i in range(len(df_raw))]
        df_raw = df_raw.drop(columns=["customer_id", "churn"], errors="ignore")

        results = []
        for i, row in df_raw.iterrows():
            X    = preprocess(row.to_dict())
            prob = float(model.predict_proba(X)[0][1])
            results.append({
                "customer_id":       ids[i],
                "churn_probability": round(prob, 4),
                "churn_prediction":  int(prob >= 0.5),
                "risk_level":        risk_label(prob),
            })

        df_out   = pd.DataFrame(results)
        high     = int((df_out["risk_level"] == "High Risk").sum())
        medium   = int((df_out["risk_level"] == "Medium Risk").sum())
        low      = int((df_out["risk_level"] == "Low Risk").sum())

        return {
            "total_customers": len(results),
            "summary": {"high_risk": high, "medium_risk": medium, "low_risk": low},
            "predictions": results,
        }
    except Exception as e:
        raise HTTPException(status_code=422, detail=str(e))
