import streamlit as st
import numpy as np
import joblib

# Load trained model and scaler
model = joblib.load("xgb_churn_model.pkl")
scaler = joblib.load("scaler.pkl")

st.set_page_config(page_title="Customer Churn Predictor", layout="centered")
st.title("📊 Customer Churn Predictor")

st.markdown("Enter customer details below:")

# ----- INPUT FIELDS -----
gender = st.selectbox("Gender", ["Male", "Female"])
SeniorCitizen = st.selectbox("Senior Citizen", ["Yes", "No"])
Partner = st.selectbox("Has Partner", ["Yes", "No"])
Dependents = st.selectbox("Has Dependents", ["Yes", "No"])
tenure = st.number_input("Tenure (months)", min_value=0, value=12)
PhoneService = st.selectbox("Phone Service", ["Yes", "No"])
PaperlessBilling = st.selectbox("Paperless Billing", ["Yes", "No"])
MonthlyCharges = st.number_input("Monthly Charges", min_value=0.0, value=70.0)
TotalCharges = st.number_input("Total Charges", min_value=0.0, value=500.0)

# One-hot encoded fields
MultipleLines_Yes = st.checkbox("Multiple Lines: Yes")
MultipleLines_NoPhone = st.checkbox("Multiple Lines: No phone service")

InternetService_Fiber = st.checkbox("Internet: Fiber optic")
InternetService_No = st.checkbox("Internet: No")

OnlineSecurity_Yes = st.checkbox("Online Security: Yes")
OnlineSecurity_NoInternet = st.checkbox("Online Security: No internet service")

OnlineBackup_Yes = st.checkbox("Online Backup: Yes")
OnlineBackup_NoInternet = st.checkbox("Online Backup: No internet service")

DeviceProtection_Yes = st.checkbox("Device Protection: Yes")
DeviceProtection_NoInternet = st.checkbox("Device Protection: No internet service")

TechSupport_Yes = st.checkbox("Tech Support: Yes")
TechSupport_NoInternet = st.checkbox("Tech Support: No internet service")

StreamingTV_Yes = st.checkbox("Streaming TV: Yes")
StreamingTV_NoInternet = st.checkbox("Streaming TV: No internet service")

StreamingMovies_Yes = st.checkbox("Streaming Movies: Yes")
StreamingMovies_NoInternet = st.checkbox("Streaming Movies: No internet service")

Contract_OneYear = st.checkbox("Contract: One year")
Contract_TwoYear = st.checkbox("Contract: Two year")

Payment_CreditCard = st.checkbox("Payment Method: Credit card (automatic)")
Payment_ElectronicCheck = st.checkbox("Payment Method: Electronic check")
Payment_MailedCheck = st.checkbox("Payment Method: Mailed check")

# ----- ENCODING INPUTS -----
input_data = [
    1 if gender == "Male" else 0,
    1 if SeniorCitizen == "Yes" else 0,
    1 if Partner == "Yes" else 0,
    1 if Dependents == "Yes" else 0,
    tenure,
    1 if PhoneService == "Yes" else 0,
    1 if PaperlessBilling == "Yes" else 0,
    MonthlyCharges,
    TotalCharges,
    1 if MultipleLines_NoPhone else 0,
    1 if MultipleLines_Yes else 0,
    1 if InternetService_Fiber else 0,
    1 if InternetService_No else 0,
    1 if OnlineSecurity_NoInternet else 0,
    1 if OnlineSecurity_Yes else 0,
    1 if OnlineBackup_NoInternet else 0,
    1 if OnlineBackup_Yes else 0,
    1 if DeviceProtection_NoInternet else 0,
    1 if DeviceProtection_Yes else 0,
    1 if TechSupport_NoInternet else 0,
    1 if TechSupport_Yes else 0,
    1 if StreamingTV_NoInternet else 0,
    1 if StreamingTV_Yes else 0,
    1 if StreamingMovies_NoInternet else 0,
    1 if StreamingMovies_Yes else 0,
    1 if Contract_OneYear else 0,
    1 if Contract_TwoYear else 0,
    1 if Payment_CreditCard else 0,
    1 if Payment_ElectronicCheck else 0,
    1 if Payment_MailedCheck else 0
]

# ----- SCALING -----
input_array = np.array([input_data])
scaled_input = scaler.transform(input_array)

# ----- PREDICTION -----
if st.button("Predict"):
    prediction = model.predict(scaled_input)[0]
    probability = model.predict_proba(scaled_input)[0][1]

    if prediction == 1:
        st.warning(f"⚠️ This customer is likely to churn. (Probability: {probability:.2f})")
    else:
        st.success(f"✅ This customer is likely to stay. (Probability: {1 - probability:.2f})")
