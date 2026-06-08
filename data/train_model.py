"""
Phase 2 & 3 — EDA, Preprocessing & Model Training
Run: python train_model.py
Output: models/churn_model.pkl, models/preprocessor.pkl
"""

import pandas as pd
import numpy as np
import pickle, os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, accuracy_score
)

os.makedirs("../models", exist_ok=True)

# ── 1. Load Data ────────────────────────────────────────────────────────────
print("=" * 55)
print("PHASE 2 — EXPLORATORY DATA ANALYSIS")
print("=" * 55)

df = pd.read_csv("telco_churn.csv")
print(f"\nShape: {df.shape}")
print(f"Churn rate: {df['churn'].mean()*100:.1f}%")
print(f"\nMissing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
print(f"\nData types:\n{df.dtypes}")

# Key insights
print("\n── Key Business Insights ──")
print("Churn by contract type:")
print(df.groupby("contract")["churn"].mean().mul(100).round(1).to_string())
print("\nChurn by internet service:")
print(df.groupby("internet_service")["churn"].mean().mul(100).round(1).to_string())
print("\nAvg monthly charges (churned vs not):")
print(df.groupby("churn")["monthly_charges"].mean().round(2).to_string())
print("\nAvg support calls (churned vs not):")
print(df.groupby("churn")["support_calls"].mean().round(2).to_string())
print("\nAvg tenure (churned vs not):")
print(df.groupby("churn")["tenure"].mean().round(2).to_string())

# ── 2. Preprocessing ────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("PHASE 3 — PREPROCESSING")
print("=" * 55)

df = df.drop(columns=["customer_id"])

# Encode categorical columns
cat_cols = df.select_dtypes(include="object").columns.tolist()
print(f"\nEncoding {len(cat_cols)} categorical columns: {cat_cols}")

encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# Feature Engineering
print("\n── Feature Engineering ──")
df["monthly_per_tenure"]    = (df["monthly_charges"] / (df["tenure"] + 1)).round(3)
df["high_support"]          = (df["support_calls"] > 3).astype(int)
df["is_month_to_month"]     = (df["contract"] == encoders["contract"].transform(["Month-to-month"])[0]).astype(int)
df["fiber_user"]            = (df["internet_service"] == encoders["internet_service"].transform(["Fiber optic"])[0]).astype(int)
print("New features: monthly_per_tenure, high_support, is_month_to_month, fiber_user")

# Train/test split
X = df.drop(columns=["churn"])
y = df["churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain size: {len(X_train)} | Test size: {len(X_test)}")

# Scale numeric features
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

feature_names = X.columns.tolist()

# ── 3. Train Models ─────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("PHASE 5 — MODEL TRAINING & EVALUATION")
print("=" * 55)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting":   GradientBoostingClassifier(n_estimators=100, random_state=42),
}

results = {}
best_model, best_auc, best_name = None, 0, ""

for name, model in models.items():
    print(f"\n── {name} ──")
    use_scaled = name == "Logistic Regression"
    Xtr = X_train_sc if use_scaled else X_train
    Xte = X_test_sc  if use_scaled else X_test

    model.fit(Xtr, y_train)
    y_pred = model.predict(Xte)
    y_prob = model.predict_proba(Xte)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    print(f"  Accuracy : {acc*100:.2f}%")
    print(f"  ROC-AUC  : {auc:.4f}")
    print(classification_report(y_test, y_pred, target_names=["Stay", "Churn"]))

    results[name] = {"accuracy": acc, "auc": auc, "model": model}
    if auc > best_auc:
        best_auc  = auc
        best_model = model
        best_name  = name

# ── 4. Feature Importance (best model) ─────────────────────────────────────
print(f"\n🏆 Best model: {best_name} (AUC={best_auc:.4f})")

if hasattr(best_model, "feature_importances_"):
    fi = pd.Series(best_model.feature_importances_, index=feature_names)
    fi = fi.sort_values(ascending=False).head(10)
    print("\nTop 10 Feature Importances:")
    for feat, score in fi.items():
        bar = "█" * int(score * 60)
        print(f"  {feat:<28} {bar} {score:.4f}")

# ── 5. Save Model ───────────────────────────────────────────────────────────
save_data = {
    "model":         best_model,
    "scaler":        scaler,
    "encoders":      encoders,
    "feature_names": feature_names,
    "model_name":    best_name,
    "auc":           best_auc,
}
with open("../models/churn_model.pkl", "wb") as f:
    pickle.dump(save_data, f)

print("\n✅ Model saved to models/churn_model.pkl")
print(f"   Model: {best_name}")
print(f"   AUC:   {best_auc:.4f}")
