"""
train_model.py
----------------
End-to-end training script:
1. Preprocesses the data (using data_preprocessing.py)
2. Generates EDA visualizations (using eda_visualization.py)
3. Trains Logistic Regression & Random Forest models
4. Evaluates and compares both models
5. Saves the best model, scaler, and column list to /models using Pickle
6. Saves evaluation charts (Confusion Matrix, ROC Curve, Feature Importance)
   to /screenshots

Run this script from the project root:
    python src/train_model.py

Author  : [Your Name]
Project : Customer Churn Prediction
"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend: prevents Windows/Tkinter threading
                        # crashes when scikit-learn's parallel training (n_jobs=-1) runs.
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

from data_preprocessing import load_data, clean_data, engineer_features, encode_features, scale_features
from eda_visualization import generate_all_eda_plots, plot_feature_importance

DATASET_PATH = "dataset/Telco-Customer-Churn.csv"
MODELS_DIR = "models"
SCREENSHOTS_DIR = "screenshots"
RANDOM_STATE = 42


def evaluate_model(name, model, X_test, y_test):
    """Computes and prints all key classification metrics for a given model."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1 Score": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_proba),
    }

    print(f"\n{'='*55}\n{name} - Evaluation Metrics\n{'='*55}")
    for k, v in metrics.items():
        if k != "Model":
            print(f"{k:<12}: {v:.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    return metrics, y_pred, y_proba


def plot_confusion_matrix(y_test, y_pred, model_name, save_path):
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Churn", "Churn"], yticklabels=["No Churn", "Churn"])
    plt.title(f"Confusion Matrix - {model_name}", fontsize=13, fontweight="bold")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {save_path}")


def plot_roc_curves(results, save_path):
    """Plots ROC curves for all models on a single chart for easy comparison."""
    plt.figure(figsize=(7, 6))
    for name, (fpr, tpr, auc) in results.items():
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", linewidth=2)
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Guess")
    plt.title("ROC Curve Comparison", fontsize=13, fontweight="bold")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {save_path}")


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(SCREENSHOTS_DIR, exist_ok=True)

    # ---------------- 1. Load & Clean (raw, for EDA) ----------------
    raw_df = load_data(DATASET_PATH)
    raw_df = clean_data(raw_df)

    print("\n[STEP] Generating EDA visualizations...")
    generate_all_eda_plots(raw_df, output_dir=SCREENSHOTS_DIR)

    # ---------------- 2. Feature Engineering + Encoding + Scaling ----------------
    df_fe = engineer_features(raw_df)
    df_encoded = encode_features(df_fe)
    df_final, scaler = scale_features(df_encoded)

    # Correlation heatmap uses the fully numeric/encoded dataframe
    from eda_visualization import plot_correlation_heatmap
    plot_correlation_heatmap(df_final, f"{SCREENSHOTS_DIR}/correlation_heatmap.png")

    # ---------------- 3. Train / Test Split ----------------
    X = df_final.drop(columns=["Churn"])
    y = df_final["Churn"]
    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print(f"\n[INFO] Train shape: {X_train.shape}, Test shape: {X_test.shape}")

    # ---------------- 4. Train Models ----------------
    log_reg = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
    log_reg.fit(X_train, y_train)

    rf = RandomForestClassifier(
        n_estimators=300, max_depth=10, class_weight="balanced",
        random_state=RANDOM_STATE, n_jobs=-1
    )
    rf.fit(X_train, y_train)

    # ---------------- 5. Evaluate Models ----------------
    all_metrics = []
    roc_data = {}

    for name, model in [("Logistic Regression", log_reg), ("Random Forest", rf)]:
        metrics, y_pred, y_proba = evaluate_model(name, model, X_test, y_test)
        all_metrics.append(metrics)
        plot_confusion_matrix(y_test, y_pred, name, f"{SCREENSHOTS_DIR}/confusion_matrix_{name.replace(' ', '_').lower()}.png")
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_data[name] = (fpr, tpr, metrics["ROC-AUC"])

    plot_roc_curves(roc_data, f"{SCREENSHOTS_DIR}/roc_curve_comparison.png")

    # ---------------- 6. Feature Importance (Random Forest) ----------------
    plot_feature_importance(rf, feature_names, f"{SCREENSHOTS_DIR}/feature_importance.png")

    # ---------------- 7. Compare & Select Best Model ----------------
    results_df = pd.DataFrame(all_metrics).set_index("Model")
    print("\n" + "=" * 55)
    print("MODEL COMPARISON SUMMARY")
    print("=" * 55)
    print(results_df.round(4))

    # Best model selected based on ROC-AUC (robust metric for imbalanced classes)
    best_model_name = results_df["ROC-AUC"].idxmax()
    best_model = log_reg if best_model_name == "Logistic Regression" else rf
    print(f"\n[RESULT] Best performing model: {best_model_name}")

    results_df.to_csv(f"{MODELS_DIR}/model_comparison_results.csv")

    # ---------------- 8. Save Model Artifacts ----------------
    with open(f"{MODELS_DIR}/churn_model.pkl", "wb") as f:
        pickle.dump(best_model, f)

    with open(f"{MODELS_DIR}/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    with open(f"{MODELS_DIR}/feature_columns.pkl", "wb") as f:
        pickle.dump(feature_names, f)

    # Also save both individual models for transparency / comparison in the app
    with open(f"{MODELS_DIR}/logistic_regression_model.pkl", "wb") as f:
        pickle.dump(log_reg, f)
    with open(f"{MODELS_DIR}/random_forest_model.pkl", "wb") as f:
        pickle.dump(rf, f)

    print(f"\n[SAVED] Best model ({best_model_name}) -> {MODELS_DIR}/churn_model.pkl")
    print(f"[SAVED] Scaler -> {MODELS_DIR}/scaler.pkl")
    print(f"[SAVED] Feature columns -> {MODELS_DIR}/feature_columns.pkl")
    print("\n[DONE] Training pipeline completed successfully.")


if __name__ == "__main__":
    main()
