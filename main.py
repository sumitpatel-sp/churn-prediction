import os
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import pandas as pd
import joblib
import shap
import warnings
warnings.filterwarnings("ignore")

# ─── App Setup ──────────────────────────────────────────────────────────────
app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predict customer churn with SHAP-based explainability",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Feature Names ───────────────────────────────────────────────────────────
FEATURE_NAMES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "PaperlessBilling", "MonthlyCharges", "TotalCharges",
    "MultipleLines_No phone service", "MultipleLines_Yes",
    "InternetService_Fiber optic", "InternetService_No",
    "OnlineSecurity_No internet service", "OnlineSecurity_Yes",
    "OnlineBackup_No internet service", "OnlineBackup_Yes",
    "DeviceProtection_No internet service", "DeviceProtection_Yes",
    "TechSupport_No internet service", "TechSupport_Yes",
    "StreamingTV_No internet service", "StreamingTV_Yes",
    "StreamingMovies_No internet service", "StreamingMovies_Yes",
    "Contract_One year", "Contract_Two year",
    "PaymentMethod_Credit card (automatic)", "PaymentMethod_Electronic check",
    "PaymentMethod_Mailed check",
]

# ─── Model & Explainer Loading ───────────────────────────────────────────────
print("Loading model and scaler...")
model  = joblib.load("xgb_churn_model.pkl")
scaler = joblib.load("scaler.pkl")

# Background dataset (all-zeros scaled) for KernelExplainer
_bg_raw    = pd.DataFrame(np.zeros((1, 30)), columns=FEATURE_NAMES)
_bg_scaled = pd.DataFrame(scaler.transform(_bg_raw), columns=FEATURE_NAMES)

def _predict_fn(X_arr: np.ndarray) -> np.ndarray:
    """Return churn probability (class 1) for KernelExplainer."""
    df = pd.DataFrame(X_arr, columns=FEATURE_NAMES)
    return model.predict_proba(df)[:, 1]   # scalar output = clean SHAP values

print("Building SHAP KernelExplainer (this may take a moment)...")
explainer = shap.KernelExplainer(_predict_fn, _bg_scaled.values)
print("SHAP explainer ready [OK]")


# ─── Request Schema ──────────────────────────────────────────────────────────
class CustomerFeatures(BaseModel):
    gender: int
    SeniorCitizen: int
    Partner: int
    Dependents: int
    tenure: float
    PhoneService: int
    PaperlessBilling: int
    MonthlyCharges: float
    TotalCharges: float
    MultipleLines_NoPhone: int
    MultipleLines_Yes: int
    InternetService_Fiber: int
    InternetService_No: int
    OnlineSecurity_NoInternet: int
    OnlineSecurity_Yes: int
    OnlineBackup_NoInternet: int
    OnlineBackup_Yes: int
    DeviceProtection_NoInternet: int
    DeviceProtection_Yes: int
    TechSupport_NoInternet: int
    TechSupport_Yes: int
    StreamingTV_NoInternet: int
    StreamingTV_Yes: int
    StreamingMovies_NoInternet: int
    StreamingMovies_Yes: int
    Contract_OneYear: int
    Contract_TwoYear: int
    Payment_CreditCard: int
    Payment_ElectronicCheck: int
    Payment_MailedCheck: int


# ─── Response Schema ─────────────────────────────────────────────────────────
class PredictionResponse(BaseModel):
    prediction: int
    churn_probability: float
    stay_probability: float
    shap_values: list[float]
    feature_names: list[str]
    base_value: float


# ─── Helper ───────────────────────────────────────────────────────────────────
def _build_df(c: CustomerFeatures) -> pd.DataFrame:
    row = [
        c.gender, c.SeniorCitizen, c.Partner, c.Dependents, c.tenure,
        c.PhoneService, c.PaperlessBilling, c.MonthlyCharges, c.TotalCharges,
        c.MultipleLines_NoPhone, c.MultipleLines_Yes,
        c.InternetService_Fiber, c.InternetService_No,
        c.OnlineSecurity_NoInternet, c.OnlineSecurity_Yes,
        c.OnlineBackup_NoInternet, c.OnlineBackup_Yes,
        c.DeviceProtection_NoInternet, c.DeviceProtection_Yes,
        c.TechSupport_NoInternet, c.TechSupport_Yes,
        c.StreamingTV_NoInternet, c.StreamingTV_Yes,
        c.StreamingMovies_NoInternet, c.StreamingMovies_Yes,
        c.Contract_OneYear, c.Contract_TwoYear,
        c.Payment_CreditCard, c.Payment_ElectronicCheck, c.Payment_MailedCheck,
    ]
    return pd.DataFrame([row], columns=FEATURE_NAMES)


# ─── Endpoints ───────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "model": "XGBoost Churn Predictor"}


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures):
    try:
        raw_df  = _build_df(customer)
        scaled  = pd.DataFrame(scaler.transform(raw_df), columns=FEATURE_NAMES)

        prediction = int(model.predict(scaled)[0])
        proba      = model.predict_proba(scaled)[0]

        # SHAP — KernelExplainer with scalar output returns ndarray (1, n_features)
        sv_all   = explainer.shap_values(scaled.values, nsamples=200, silent=True)
        sv_arr   = np.array(sv_all)
        # Shape may be (1, n) or (n,) — normalise to 1-D
        sv_churn = sv_arr.flatten().tolist()

        # expected_value is a scalar float when predict_fn returns 1-D
        base_val = float(np.atleast_1d(explainer.expected_value)[0])

        return PredictionResponse(
            prediction=prediction,
            churn_probability=float(proba[1]),
            stay_probability=float(proba[0]),
            shap_values=sv_churn,
            feature_names=FEATURE_NAMES,
            base_value=base_val,
        )

    except Exception as e:
        import traceback
        raise HTTPException(status_code=500, detail=f"{str(e)}\n{traceback.format_exc()}")
