"""
Phase 1 — Data Generation
Generates a realistic telecom customer churn dataset (5000 customers).
Run: python generate_data.py
Output: telco_churn.csv
"""

import numpy as np
import pandas as pd

np.random.seed(42)
N = 5000

# --- Demographics ---
tenure = np.random.randint(1, 73, N)                          # months with company
senior = np.random.choice([0, 1], N, p=[0.84, 0.16])
partner = np.random.choice(["Yes", "No"], N)
dependents = np.random.choice(["Yes", "No"], N, p=[0.3, 0.7])

# --- Contract & Billing ---
contract = np.random.choice(
    ["Month-to-month", "One year", "Two year"],
    N, p=[0.55, 0.25, 0.20]
)
paperless = np.random.choice(["Yes", "No"], N, p=[0.6, 0.4])
payment = np.random.choice(
    ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
    N, p=[0.34, 0.23, 0.22, 0.21]
)

# --- Services ---
internet = np.random.choice(["DSL", "Fiber optic", "No"], N, p=[0.34, 0.44, 0.22])
phone_service = np.random.choice(["Yes", "No"], N, p=[0.9, 0.1])
tech_support = np.where(
    internet == "No", "No internet service",
    np.random.choice(["Yes", "No"], N, p=[0.29, 0.71])
)
streaming = np.where(
    internet == "No", "No internet service",
    np.random.choice(["Yes", "No"], N, p=[0.38, 0.62])
)

# --- Charges ---
monthly_charges = np.where(
    internet == "No",
    np.random.uniform(18, 30, N),
    np.where(
        internet == "DSL",
        np.random.uniform(25, 65, N),
        np.random.uniform(50, 110, N)
    )
).round(2)

total_charges = (monthly_charges * tenure + np.random.normal(0, 50, N)).clip(0).round(2)

# --- Support calls ---
support_calls = np.random.poisson(lam=np.where(monthly_charges > 70, 3, 1.5), size=N)

# --- Churn probability (realistic business logic) ---
churn_score = (
    0.35 * (contract == "Month-to-month").astype(float)
  + 0.20 * (internet == "Fiber optic").astype(float)
  + 0.15 * (tenure < 12).astype(float)
  + 0.10 * (monthly_charges > 70).astype(float)
  + 0.10 * (support_calls > 3).astype(float)
  + 0.05 * (tech_support == "No").astype(float)
  + 0.05 * (paperless == "Yes").astype(float)
  - 0.20 * (contract == "Two year").astype(float)
  - 0.10 * (tenure > 48).astype(float)
  + np.random.normal(0, 0.08, N)
).clip(0, 1)

churn = (churn_score > 0.45).astype(int)

# --- Build DataFrame ---
df = pd.DataFrame({
    "customer_id":      [f"CUST-{i:05d}" for i in range(N)],
    "tenure":           tenure,
    "senior_citizen":   senior,
    "partner":          partner,
    "dependents":       dependents,
    "phone_service":    phone_service,
    "internet_service": internet,
    "tech_support":     tech_support,
    "streaming_tv":     streaming,
    "contract":         contract,
    "paperless_billing":paperless,
    "payment_method":   payment,
    "monthly_charges":  monthly_charges,
    "total_charges":    total_charges,
    "support_calls":    support_calls,
    "churn":            churn,
})

df.to_csv("telco_churn.csv", index=False)
print(f"✅ Dataset saved: {len(df)} rows, {df['churn'].mean()*100:.1f}% churn rate")
print(df.head())
