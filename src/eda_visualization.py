"""
eda_visualization.py
---------------------
Generates all Exploratory Data Analysis (EDA) charts used in this project
and saves them to the /screenshots folder so they can be embedded in the
README and reused in the presentation / resume portfolio.

Author  : [Your Name]
Project : Customer Churn Prediction
"""

import os
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend: we only SAVE charts, never display them.
                        # Prevents a Windows/Tkinter threading crash that can occur when
                        # scikit-learn's parallel processing (n_jobs=-1) runs alongside
                        # matplotlib's default interactive GUI backend.
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
PALETTE = ["#2E86AB", "#E63946"]  # Consistent professional color palette


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def plot_churn_distribution(df, save_path):
    """Bar + Pie chart showing overall churn rate (class imbalance check)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    sns.countplot(x="Churn", data=df, palette=PALETTE, ax=axes[0])
    axes[0].set_title("Customer Churn Distribution (Count)", fontsize=13, fontweight="bold")
    axes[0].set_xticklabels(["No Churn", "Churn"])
    axes[0].set_xlabel("")

    churn_counts = df["Churn"].value_counts()
    axes[1].pie(
        churn_counts, labels=["No Churn", "Churn"], autopct="%1.1f%%",
        colors=PALETTE, startangle=90, explode=(0, 0.06)
    )
    axes[1].set_title("Customer Churn Distribution (%)", fontsize=13, fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {save_path}")


def plot_correlation_heatmap(df, save_path):
    """Correlation heatmap of numeric features against churn."""
    plt.figure(figsize=(10, 8))
    numeric_df = df.select_dtypes(include="number")
    corr = numeric_df.corr()
    sns.heatmap(corr, cmap="coolwarm", center=0, linewidths=0.4, annot=False)
    plt.title("Correlation Heatmap of Features", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {save_path}")


def plot_monthly_charges_distribution(df, save_path):
    """Distribution of Monthly Charges split by churn status."""
    plt.figure(figsize=(9, 5))
    sns.histplot(data=df, x="MonthlyCharges", hue="Churn", kde=True,
                 palette=PALETTE, bins=30, alpha=0.6)
    plt.title("Monthly Charges Distribution by Churn Status", fontsize=13, fontweight="bold")
    plt.xlabel("Monthly Charges ($)")
    plt.legend(labels=["Churn", "No Churn"])
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {save_path}")


def plot_contract_analysis(df, save_path):
    """Churn rate broken down by contract type -- a key business driver."""
    plt.figure(figsize=(8, 5))
    contract_churn = (
        df.groupby("Contract")["Churn"]
        .apply(lambda x: (x == "Yes").mean() if x.dtype == object else x.mean() * 100)
    )
    contract_churn = df.groupby("Contract")["Churn"].mean().sort_values(ascending=False) * 100
    ax = contract_churn.plot(kind="bar", color=PALETTE[1])
    plt.title("Churn Rate (%) by Contract Type", fontsize=13, fontweight="bold")
    plt.ylabel("Churn Rate (%)")
    plt.xlabel("Contract Type")
    plt.xticks(rotation=0)
    for i, v in enumerate(contract_churn):
        ax.text(i, v + 0.5, f"{v:.1f}%", ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {save_path}")


def plot_tenure_vs_churn(df, save_path):
    """Boxplot showing how tenure relates to churn -- newer customers churn more."""
    plt.figure(figsize=(8, 5))
    sns.boxplot(x="Churn", y="tenure", data=df, palette=PALETTE)
    plt.title("Tenure vs Churn", fontsize=13, fontweight="bold")
    plt.xlabel("Churn (0 = No, 1 = Yes)")
    plt.ylabel("Tenure (Months)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {save_path}")


def plot_feature_importance(model, feature_names, save_path, top_n=15):
    """Horizontal bar chart of top-N most important features from Random Forest."""
    importances = pd.Series(model.feature_importances_, index=feature_names)
    top_features = importances.sort_values(ascending=False).head(top_n)

    plt.figure(figsize=(9, 7))
    sns.barplot(x=top_features.values, y=top_features.index, color="#2E86AB")
    plt.title(f"Top {top_n} Feature Importances (Random Forest)", fontsize=13, fontweight="bold")
    plt.xlabel("Importance Score")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {save_path}")


def generate_all_eda_plots(raw_df, output_dir="screenshots"):
    """Generates the core EDA plots that use the RAW (pre-encoding) dataframe,
    since they rely on human-readable category labels like 'Month-to-month'."""
    ensure_dir(output_dir)
    plot_churn_distribution(raw_df, f"{output_dir}/churn_distribution.png")
    plot_monthly_charges_distribution(raw_df, f"{output_dir}/monthly_charges_distribution.png")
    plot_contract_analysis(raw_df, f"{output_dir}/contract_type_analysis.png")
    plot_tenure_vs_churn(raw_df, f"{output_dir}/tenure_vs_churn.png")


if __name__ == "__main__":
    from data_preprocessing import load_data, clean_data

    df = load_data("../dataset/Telco-Customer-Churn.csv")
    df = clean_data(df)
    generate_all_eda_plots(df, output_dir="../screenshots")
