"""
app.py
-------
Streamlit web application for real-time Customer Churn Prediction.

Run with:
    streamlit run app.py

Author  : [Your Name]
Project : Customer Churn Prediction
"""

import pickle
import sys
import os

import pandas as pd
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from predict_utils import preprocess_single_input


# --------------------------------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------------------------------
# LOAD MODEL ARTIFACTS (cached so they load only once)
# --------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    with open("models/churn_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("models/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("models/feature_columns.pkl", "rb") as f:
        feature_columns = pickle.load(f)
    return model, scaler, feature_columns


model, scaler, feature_columns = load_artifacts()


# --------------------------------------------------------------------------
# CUSTOM CSS -- modern, clean, professional look
# --------------------------------------------------------------------------
st.markdown("""
<style>
    .main { background-color: #F7F9FC; }
    .stButton>button {
        background-color: #2E86AB;
        color: white;
        font-weight: 600;
        border-radius: 8px;
        padding: 0.6em 1.5em;
        border: none;
        width: 100%;
    }
    .stButton>button:hover { background-color: #1f5f7a; color: white; }
    .metric-card {
        background-color: white;
        padding: 1.2rem;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        text-align: center;
    }
    h1, h2, h3 { color: #14213D; }
    .result-churn {
        background-color: #FDECEC;
        border-left: 6px solid #E63946;
        padding: 1.2rem;
        border-radius: 10px;
    }
    .result-safe {
        background-color: #EAF7EE;
        border-left: 6px solid #2A9D8F;
        padding: 1.2rem;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------
# HEADER
# --------------------------------------------------------------------------
st.title("📊 Customer Churn Prediction System")
st.markdown(
    "##### A Machine Learning powered tool to predict customer churn risk "
    "and help businesses take proactive retention action."
)
st.divider()


# --------------------------------------------------------------------------
# SIDEBAR -- CUSTOMER INPUT FORM
# --------------------------------------------------------------------------
st.sidebar.header("🧾 Customer Details")
st.sidebar.caption("Fill in the customer's profile to predict churn risk.")

with st.sidebar.form("customer_form"):
    st.subheader("Demographics")
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
    partner = st.selectbox("Has Partner", ["Yes", "No"])
    dependents = st.selectbox("Has Dependents", ["Yes", "No"])

    st.subheader("Account Information")
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment_method = st.selectbox(
        "Payment Method",
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    )
    monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=70.0, step=1.0)
    total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=840.0, step=10.0)

    st.subheader("Services Subscribed")
    phone_service = st.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
    online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
    device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
    tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
    streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
    streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

    submitted = st.form_submit_button("🔮 Predict Churn")


# --------------------------------------------------------------------------
# MAIN AREA
# --------------------------------------------------------------------------
col1, col2 = st.columns([1.3, 1])

with col1:
    st.subheader("How it works")
    st.write(
        "This tool uses a **Random Forest** classifier trained on the "
        "IBM Telco Customer Churn dataset (7,043 customers). Enter a "
        "customer's profile in the sidebar and click **Predict Churn** "
        "to get an instant churn-risk assessment along with the model's "
        "confidence score."
    )
    st.info(
        "💡 **Tip:** Month-to-month contracts, high monthly charges, "
        "short tenure, and no add-on services (Online Security / Tech "
        "Support) are the strongest churn indicators."
    )

with col2:
    st.subheader("Model Performance")
    m1, m2 = st.columns(2)
    m1.metric("ROC-AUC Score", "0.844")
    m2.metric("Accuracy", "77.4%")
    m3, m4 = st.columns(2)
    m3.metric("Precision", "0.556")
    m4.metric("Recall", "0.733")

st.divider()

if submitted:
    input_dict = {
        "gender": gender,
        "SeniorCitizen": 1 if senior_citizen == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }

    processed_input = preprocess_single_input(input_dict, scaler, feature_columns)

    prediction = model.predict(processed_input)[0]
    probability = model.predict_proba(processed_input)[0][1]

    st.subheader("🔍 Prediction Result")

    result_col, gauge_col = st.columns([1.2, 1])

    with result_col:
        if prediction == 1:
            st.markdown(f"""
            <div class="result-churn">
                <h3>⚠️ High Churn Risk</h3>
                <p>This customer is <b>likely to churn</b> with a probability of
                <b>{probability*100:.1f}%</b>.</p>
                <p>Recommended action: proactive retention outreach — offer a loyalty
                discount, contract upgrade incentive, or a free add-on service.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-safe">
                <h3>✅ Low Churn Risk</h3>
                <p>This customer is <b>likely to stay</b>. Churn probability is only
                <b>{probability*100:.1f}%</b>.</p>
                <p>Recommended action: continue standard engagement; consider
                upselling additional services.</p>
            </div>
            """, unsafe_allow_html=True)

    with gauge_col:
        st.metric("Churn Probability", f"{probability*100:.1f}%")
        st.progress(min(int(probability * 100), 100))

    with st.expander("📋 View Raw Input Sent to Model"):
        st.dataframe(processed_input.T.rename(columns={0: "Value"}))

else:
    st.markdown(
        "👈 Fill in the customer details in the sidebar and click "
        "**Predict Churn** to see the prediction here."
    )

st.divider()
st.caption(
    "Built with Python, Scikit-learn & Streamlit | Customer Churn Prediction Project | "
    "[Your Name]"
)
