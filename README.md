# Customer Churn Prediction System

> Predict which customers are likely to leave — before they do.

A full end-to-end machine learning project covering data generation, EDA, model training, REST API deployment, and a React dashboard. Built to demonstrate real-world data science and MLOps skills.

---

## Results

| Model               | Accuracy | ROC-AUC |
|---------------------|----------|---------|
| Logistic Regression | 91.5%    | 0.972   |
| Random Forest       | 91.3%    | 0.971   |
| Gradient Boosting   | **92.3%**| **0.975** |

**Top churn drivers discovered:**
- Fiber optic internet users churn 57% of the time
- Month-to-month contract users churn 59% vs 0.5% on 2-year contracts
- Churned customers pay $20/month more on average
- Short-tenure customers (< 12 months) are highest risk

---

## Project Structure

```
churn_project/
├── data/
│   ├── generate_data.py      # Phase 1: Generate 5000-row telecom dataset
│   ├── train_model.py        # Phase 2-5: EDA + preprocessing + model training
│   └── telco_churn.csv       # Generated dataset
├── models/
│   └── churn_model.pkl       # Saved Gradient Boosting model
├── api/
│   ├── main.py               # Phase 6: FastAPI backend
│   └── App.jsx               # Phase 6: React dashboard
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate data & train model
```bash
cd data
python generate_data.py     # creates telco_churn.csv
python train_model.py       # trains model, saves to models/
```

### 3. Start the API
```bash
cd api
uvicorn main:app --reload
# API running at http://localhost:8000
# Docs at http://localhost:8000/docs
```

### 4. Run with Docker
```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```

---

## API Usage

### Single prediction
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "tenure": 5,
    "senior_citizen": 0,
    "partner": "No",
    "dependents": "No",
    "phone_service": "Yes",
    "internet_service": "Fiber optic",
    "tech_support": "No",
    "streaming_tv": "No",
    "contract": "Month-to-month",
    "paperless_billing": "Yes",
    "payment_method": "Electronic check",
    "monthly_charges": 90.5,
    "total_charges": 452.5,
    "support_calls": 4
  }'
```

**Response:**
```json
{
  "churn_probability": 0.8921,
  "churn_prediction": 1,
  "risk_level": "High Risk",
  "recommendation": "Action: offer a discounted annual contract; provide a loyalty discount on monthly charges; check service quality and offer a speed upgrade."
}
```

### Batch prediction (CSV upload)
```bash
curl -X POST http://localhost:8000/predict-batch \
  -F "file=@telco_churn.csv"
```

---

## Tech Stack

| Layer       | Technology                        |
|-------------|-----------------------------------|
| Language    | Python 3.11                       |
| ML          | Scikit-learn, XGBoost             |
| Data        | Pandas, NumPy                     |
| API         | FastAPI, Uvicorn                  |
| Frontend    | React (JSX)                       |
| Container   | Docker                            |
| Viz         | Matplotlib, Seaborn               |

---

## Business Impact

This system enables a business to:
- Identify at-risk customers **before** they cancel
- Prioritize retention efforts by risk level (High / Medium / Low)
- Generate specific, actionable recommendations per customer
- Process thousands of customers at once via CSV batch upload

> "We spend 5× more acquiring new customers than keeping existing ones.  
>  A 5% reduction in churn can increase profit by 25–95%." — Harvard Business Review

---

## Author

Built by Bala as a portfolio project demonstrating end-to-end data science skills.
