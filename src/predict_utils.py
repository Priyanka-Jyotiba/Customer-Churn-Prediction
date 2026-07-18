"""
predict_utils.py
------------------
Converts a single raw customer record (as entered by a user in the Streamlit
app) into the exact same feature format the model was trained on:
same feature engineering -> same encoding -> same scaling -> same column order.

Author  : [Your Name]
Project : Customer Churn Prediction
"""

import pandas as pd


def build_raw_dataframe(input_dict):
    """Wraps a single customer's raw form input into a one-row DataFrame
    that mimics the structure of the original Telco dataset."""
    return pd.DataFrame([input_dict])


def engineer_single_input(df):
    """Applies the exact same feature engineering logic used during training
    (see src/data_preprocessing.py -> engineer_features)."""
    df = df.copy()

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
    df["AvgMonthlySpend"] = df["TotalCharges"] / df["tenure"].replace(0, 1)

    service_cols = [
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies"
    ]
    df["TotalServices"] = df[service_cols].apply(
        lambda row: sum(1 for val in row if val == "Yes"), axis=1
    )
    df["HasNoAddOnServices"] = (df["TotalServices"] == 0).astype(int)
    df["IsHighRiskContract"] = (
        (df["Contract"] == "Month-to-month") & (df["MonthlyCharges"] > 70)
    ).astype(int)

    return df


def encode_single_input(df):
    """Label-encodes binary fields and one-hot encodes multi-category fields,
    exactly mirroring the training-time encoding logic."""
    df = df.copy()

    binary_map = {"Yes": 1, "No": 0, "Male": 1, "Female": 0}
    for col in ["gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]:
        df[col] = df[col].map(binary_map)

    multi_cat_cols = [
        "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
        "Contract", "PaymentMethod", "TenureGroup"
    ]
    df = pd.get_dummies(df, columns=multi_cat_cols)

    return df


def align_columns(df, feature_columns):
    """Ensures the single-row input has exactly the same columns (and order)
    as the training data. Missing dummy columns (categories not selected)
    are filled with 0."""
    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0
    df = df[feature_columns]
    return df


def scale_single_input(df, scaler):
    """Applies the SAME fitted StandardScaler used during training."""
    numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges", "AvgMonthlySpend", "TotalServices"]
    df = df.copy()
    df[numeric_cols] = scaler.transform(df[numeric_cols])
    return df


def preprocess_single_input(input_dict, scaler, feature_columns):
    """Full pipeline: raw dict -> model-ready single-row DataFrame."""
    df = build_raw_dataframe(input_dict)
    df = engineer_single_input(df)
    df = encode_single_input(df)
    df = align_columns(df, feature_columns)
    df = scale_single_input(df, scaler)
    return df
