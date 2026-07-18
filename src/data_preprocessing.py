"""
data_preprocessing.py
----------------------
Handles data loading, cleaning, feature engineering, encoding, and scaling
for the Telco Customer Churn dataset.

Author  : [Your Name]
Project : Customer Churn Prediction
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler


# --------------------------------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------------------------------
def load_data(path="dataset/Telco-Customer-Churn.csv"):
    """Load the raw Telco Customer Churn CSV file into a DataFrame."""
    df = pd.read_csv(path)
    print(f"[INFO] Data loaded successfully -> Shape: {df.shape}")
    return df


# --------------------------------------------------------------------------
# 2. CLEAN DATA
# --------------------------------------------------------------------------
def clean_data(df):
    """
    Cleans the raw dataset:
    - Fixes the 'TotalCharges' column (it is stored as text with blank spaces
      for customers who have just joined, i.e., tenure = 0).
    - Handles missing values.
    - Removes duplicate rows.
    - Drops the non-predictive 'customerID' column.
    """
    df = df.copy()

    # 'TotalCharges' has blank strings instead of NaN for new customers.
    # Convert to numeric; invalid parsing becomes NaN so we can handle it explicitly.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # These blank values occur only when tenure = 0 (brand-new customers who
    # haven't been billed yet), so it is safe & logical to fill with 0.
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    # Drop duplicate rows, if any.
    before = df.shape[0]
    df = df.drop_duplicates()
    after = df.shape[0]
    print(f"[INFO] Removed {before - after} duplicate rows.")

    # customerID is a unique identifier and carries no predictive value.
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # Standardize the target column values.
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    print(f"[INFO] Missing values after cleaning:\n{df.isnull().sum().sum()} total nulls")
    return df


# --------------------------------------------------------------------------
# 3. FEATURE ENGINEERING
# --------------------------------------------------------------------------
def engineer_features(df):
    """
    Creates new business-relevant features that help the model capture
    patterns that raw columns alone may not express clearly.
    """
    df = df.copy()

    # Tenure Grouping -> bucket customers into lifecycle stages.
    # Businesses often think in terms of "new", "established", "loyal" customers.
    def tenure_group(t):
        if t <= 12:
            return "0-1 Year"
        elif t <= 24:
            return "1-2 Years"
        elif t <= 48:
            return "2-4 Years"
        elif t <= 60:
            return "4-5 Years"
        else:
            return "5+ Years"

    df["TenureGroup"] = df["tenure"].apply(tenure_group)

    # Average monthly spend so far (helps capture spending consistency).
    df["AvgMonthlySpend"] = df["TotalCharges"] / df["tenure"].replace(0, 1)

    # Count of additional (add-on) services subscribed to.
    service_cols = [
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies"
    ]
    df["TotalServices"] = df[service_cols].apply(
        lambda row: sum(1 for val in row if val == "Yes"), axis=1
    )

    # Flag customers who have NO add-on/security services at all -> higher churn risk.
    df["HasNoAddOnServices"] = (df["TotalServices"] == 0).astype(int)

    # Flag high-cost customers on flexible (month-to-month) contracts -> churn risk.
    df["IsHighRiskContract"] = (
        (df["Contract"] == "Month-to-month") & (df["MonthlyCharges"] > df["MonthlyCharges"].median())
    ).astype(int)

    print("[INFO] Feature engineering complete. New features added: "
          "TenureGroup, AvgMonthlySpend, TotalServices, HasNoAddOnServices, IsHighRiskContract")
    return df


# --------------------------------------------------------------------------
# 4. ENCODING CATEGORICAL VARIABLES
# --------------------------------------------------------------------------
def encode_features(df):
    """
    Encodes categorical variables:
    - Binary Yes/No columns -> Label Encoding (0/1)
    - Multi-class categorical columns -> One-Hot Encoding
    """
    df = df.copy()

    binary_cols = [
        "gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling"
    ]
    le = LabelEncoder()
    for col in binary_cols:
        df[col] = le.fit_transform(df[col])

    # Multi-category columns get one-hot encoded (drop_first avoids the
    # "dummy variable trap" / multicollinearity).
    multi_cat_cols = [
        "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
        "Contract", "PaymentMethod", "TenureGroup"
    ]
    df = pd.get_dummies(df, columns=multi_cat_cols, drop_first=True)

    # Ensure all boolean dummy columns are converted to integers (0/1).
    bool_cols = df.select_dtypes(include="bool").columns
    df[bool_cols] = df[bool_cols].astype(int)

    print(f"[INFO] Encoding complete -> Shape after encoding: {df.shape}")
    return df


# --------------------------------------------------------------------------
# 5. FEATURE SCALING
# --------------------------------------------------------------------------
def scale_features(df, numeric_cols=None):
    """
    Scales numeric columns using StandardScaler so that features like
    'TotalCharges' (range 0-8000+) don't dominate features like 'tenure'
    (range 0-72) during model training -- especially important for
    Logistic Regression, which is sensitive to feature scale.
    """
    df = df.copy()
    if numeric_cols is None:
        numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges", "AvgMonthlySpend", "TotalServices"]

    scaler = StandardScaler()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

    print(f"[INFO] Scaling complete for columns: {numeric_cols}")
    return df, scaler


# --------------------------------------------------------------------------
# FULL PIPELINE (convenience function)
# --------------------------------------------------------------------------
def preprocess_pipeline(path="dataset/Telco-Customer-Churn.csv"):
    """Runs the entire preprocessing pipeline end-to-end and returns the
    final model-ready DataFrame plus the fitted scaler (needed later by
    the Streamlit app to transform live user input the same way)."""
    df = load_data(path)
    df = clean_data(df)
    df = engineer_features(df)
    df = encode_features(df)
    df, scaler = scale_features(df)
    return df, scaler


if __name__ == "__main__":
    final_df, scaler = preprocess_pipeline()
    print(final_df.head())
