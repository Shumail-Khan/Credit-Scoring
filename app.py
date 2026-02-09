from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="Credit Risk Scoring API")

# Load only the CatBoost model (we don't need the preprocessor for CatBoost)
model = joblib.load('credit_risk_model.pkl')

class LoanApplication(BaseModel):
    person_age: int
    person_income: float
    person_home_ownership: str
    person_emp_length: float
    loan_intent: str
    loan_grade: str
    loan_amnt: float
    loan_int_rate: float
    loan_percent_income: float
    cb_person_default_on_file: str
    cb_person_cred_hist_length: int

@app.post("/predict")
def predict(application: LoanApplication):
    # Create DataFrame in EXACT same column order as during training
    data = pd.DataFrame([application.dict()])

    # Safety: reorder columns exactly as in training (prevents any mismatch)
    feature_order = [
        'person_age', 'person_income', 'person_home_ownership', 'person_emp_length',
        'loan_intent', 'loan_grade', 'loan_amnt', 'loan_int_rate',
        'loan_percent_income', 'cb_person_default_on_file', 'cb_person_cred_hist_length'
    ]
    data = data[feature_order]

    # Predict directly on raw data → CatBoost handles categoricals itself
    prob = model.predict_proba(data)[0][1]

    risk = "HIGH" if prob > 0.5 else "LOW"
    return {
        "default_probability": round(float(prob), 4),
        "risk_level": risk,
        "recommendation": "APPROVE" if risk == "LOW" else "DECLINE"
    }