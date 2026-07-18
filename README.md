# 📊 Customer Churn Prediction

**An end-to-end Data Science project that predicts telecom customer churn using machine learning, and translates model output into actionable business insights.**

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Scikit--learn](https://img.shields.io/badge/Scikit--learn-ML-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-red)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 🔗 Live Demo & Preview

| Churn Distribution | Contract Type vs Churn | Feature Importance |
|---|---|---|
| ![Churn Distribution](screenshots/churn_distribution.png) | ![Contract Analysis](screenshots/contract_type_analysis.png) | ![Feature Importance](screenshots/feature_importance.png) |

---

## 📌 Table of Contents

1. [Business Problem](#-business-problem)
2. [Project Overview](#-project-overview)
3. [Dataset](#-dataset)
4. [Tech Stack](#-tech-stack)
5. [Project Structure](#-project-structure)
6. [Installation Guide](#-installation-guide)
7. [How to Run the Project](#-how-to-run-the-project)
8. [Methodology / Workflow](#-methodology--workflow)
9. [Exploratory Data Analysis](#-exploratory-data-analysis)
10. [Model Building & Evaluation](#-model-building--evaluation)
11. [Business Insights](#-business-insights)
12. [Streamlit Web App](#-streamlit-web-app)
13. [Conclusion](#-conclusion)
14. [Future Improvements](#-future-improvements)
15. [Resume / Portfolio Descriptions](#-resume--portfolio-descriptions)

---

## 💼 Business Problem

Customer churn — when a customer stops doing business with a company — is one of the most expensive problems in subscription-based industries like telecom, SaaS, and banking. Acquiring a new customer typically costs **5–25x more** than retaining an existing one.

**The business question this project answers:**
> *"Which customers are most likely to churn, and what factors are driving that risk — so the business can intervene before it's too late?"*

This project builds a machine learning system that:
- Predicts the probability that a given customer will churn
- Identifies the key drivers of churn from historical data
- Provides an interactive tool that a Customer Success / Retention team could use to flag at-risk customers in real time

---

## 🧾 Project Overview

This is a complete, production-style **binary classification** project built the way a Data Analyst / Data Scientist would build it during a real internship or entry-level role:

- Clean, modular, well-commented Python code (not just a single notebook)
- Full data cleaning, EDA, feature engineering, and preprocessing pipeline
- Two ML models trained, evaluated, and compared using multiple metrics
- Professional visualizations suitable for a business presentation
- A deployed-ready **Streamlit web application** for real-time predictions
- Documentation written to explain *business impact*, not just code

---

## 📂 Dataset

- **Name:** Telco Customer Churn Dataset
- **Source:** Publicly available dataset (originally released by IBM), commonly hosted on [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Records:** 7,043 customers
- **Features:** 21 columns including demographics, account information, subscribed services, and churn label
- **Target Variable:** `Churn` (Yes/No)

| Category | Example Columns |
|---|---|
| Demographics | gender, SeniorCitizen, Partner, Dependents |
| Account Info | tenure, Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges |
| Services | PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies |
| Target | Churn |

> **Note:** The exact CSV used in this project (`dataset/Telco-Customer-Churn.csv`) is included in this repository so the project runs out of the box. It is the same dataset widely known as the "IBM Telco Customer Churn" dataset available on Kaggle.

---

## 🛠 Tech Stack

| Purpose | Tools / Libraries |
|---|---|
| Language | Python 3.9+ |
| Data Manipulation | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn (Logistic Regression, Random Forest) |
| Model Persistence | Pickle |
| Web App | Streamlit |
| Version Control | Git & GitHub |

---

## 📁 Project Structure

```
Customer-Churn-Prediction/
│
├── dataset/
│   └── Telco-Customer-Churn.csv        # Raw dataset
│
├── notebooks/
│   └── Customer_Churn_Analysis.ipynb   # Full EDA + modeling notebook (exploratory)
│
├── src/
│   ├── data_preprocessing.py           # Cleaning, feature engineering, encoding, scaling
│   ├── eda_visualization.py            # All EDA chart functions
│   ├── train_model.py                  # Full training + evaluation pipeline (main script)
│   └── predict_utils.py                # Converts live user input into model-ready features
│
├── models/
│   ├── churn_model.pkl                 # Best model (Random Forest) - used by the app
│   ├── logistic_regression_model.pkl   # Saved Logistic Regression model
│   ├── random_forest_model.pkl         # Saved Random Forest model
│   ├── scaler.pkl                      # Fitted StandardScaler
│   ├── feature_columns.pkl             # Exact column order expected by the model
│   └── model_comparison_results.csv    # Metrics summary table
│
├── screenshots/                        # Saved charts (used in README + app)
│
├── app.py                              # Streamlit web application
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation (this file)
└── .gitignore
```

### 📄 What Each File Does

| File | Purpose |
|---|---|
| `src/data_preprocessing.py` | Loads the raw CSV, fixes the `TotalCharges` data type issue, removes duplicates, engineers new features (tenure groups, service counts, risk flags), encodes categorical variables, and scales numeric features. |
| `src/eda_visualization.py` | Contains reusable functions to generate every chart in this project (churn distribution, correlation heatmap, monthly charges distribution, contract analysis, tenure vs churn, feature importance) and save them as PNGs. |
| `src/train_model.py` | The main pipeline script — runs preprocessing, generates EDA charts, trains Logistic Regression & Random Forest, evaluates both, selects the best model by ROC-AUC, and saves all model artifacts with Pickle. |
| `src/predict_utils.py` | Takes a single customer's raw form input (as entered in the Streamlit app) and applies the *exact same* feature engineering, encoding, and scaling steps used during training, so predictions are consistent. |
| `app.py` | The Streamlit web app — a clean UI where a user fills in customer details and instantly gets a churn prediction with probability score and a recommended action. |
| `notebooks/Customer_Churn_Analysis.ipynb` | A narrative, presentation-style notebook version of the full analysis — useful for interviews and portfolio walkthroughs. |
| `requirements.txt` | Lists all Python packages needed to run this project. |
| `.gitignore` | Excludes cache files, virtual environments, and IDE settings from version control. |

---

## ⚙️ Installation Guide

### Prerequisites
- Python 3.9 or higher
- pip (Python package manager)
- Git

### Step 1: Clone the Repository
```bash
git clone https://github.com/<your-username>/Customer-Churn-Prediction.git
cd Customer-Churn-Prediction
```

### Step 2: Create a Virtual Environment (recommended)
```bash
python -m venv venv

# Activate on Windows
venv\Scripts\activate

# Activate on macOS/Linux
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

---

## ▶️ How to Run the Project

### Option 1: Run the Full Training Pipeline (from scratch)
This cleans the data, generates all EDA charts, trains both models, evaluates them, and saves the model artifacts.
```bash
python src/train_model.py
```
Output: trained models saved to `models/`, charts saved to `screenshots/`.

### Option 2: Explore the Analysis in Jupyter Notebook
```bash
jupyter notebook notebooks/Customer_Churn_Analysis.ipynb
```

### Option 3: Launch the Streamlit Web App
```bash
streamlit run app.py
```
Then open the local URL shown in your terminal (typically `http://localhost:8501`).

> ⚠️ Make sure you have run `src/train_model.py` at least once (or that the `models/` folder already contains the `.pkl` files) before launching the app, since the app loads the pre-trained model.

---

## 🔬 Methodology / Workflow

```
Raw Data → Data Cleaning → EDA → Feature Engineering → Encoding → Scaling
   → Train/Test Split → Model Training → Model Evaluation → Best Model Selection
   → Save Model (Pickle) → Streamlit Deployment
```

1. **Data Cleaning** — Fixed `TotalCharges` (stored as text with blanks), checked for duplicates and missing values, dropped the non-predictive `customerID` column.
2. **EDA** — Explored churn distribution, correlations, and relationships between churn and tenure, charges, and contract type.
3. **Feature Engineering** — Created `TenureGroup`, `AvgMonthlySpend`, `TotalServices`, `HasNoAddOnServices`, and `IsHighRiskContract` to give the model more business-relevant signal.
4. **Encoding** — Label encoding for binary fields, one-hot encoding for multi-category fields.
5. **Scaling** — StandardScaler applied to numeric columns (important for Logistic Regression).
6. **Modeling** — Trained Logistic Regression (interpretable baseline) and Random Forest (higher-capacity ensemble model), both with `class_weight='balanced'` to handle class imbalance.
7. **Evaluation** — Compared models using Accuracy, Precision, Recall, F1 Score, ROC-AUC, and Confusion Matrix — not Accuracy alone, since the dataset is imbalanced (~26.5% churn).

---

## 📊 Exploratory Data Analysis

| Chart | Insight |
|---|---|
| ![Churn Distribution](screenshots/churn_distribution.png) | ~26.5% of customers in the dataset have churned — a moderately imbalanced target. |
| ![Correlation Heatmap](screenshots/correlation_heatmap.png) | Tenure and Contract type show the strongest (negative) correlation with churn. |
| ![Monthly Charges](screenshots/monthly_charges_distribution.png) | Customers with higher monthly charges (~$70+) churn more frequently. |
| ![Tenure vs Churn](screenshots/tenure_vs_churn.png) | Churned customers have a much shorter median tenure than retained customers. |

---

## 🤖 Model Building & Evaluation

Two models were trained and compared:

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.7374 | 0.5034 | 0.7914 | 0.6154 | 0.8420 |
| **Random Forest (Selected)** | **0.7736** | **0.5558** | 0.7326 | **0.6321** | **0.8436** |

**Why Random Forest was selected:** It achieved the highest ROC-AUC and F1 Score — the most reliable metrics for an imbalanced classification problem like churn — while also offering built-in feature importance for business interpretability.

![ROC Curve Comparison](screenshots/roc_curve_comparison.png)
![Feature Importance](screenshots/feature_importance.png)

---

## 💡 Business Insights

1. **Contract type is the single biggest churn driver.** Month-to-month customers churn at a dramatically higher rate than customers on one- or two-year contracts. → *Recommendation: incentivize longer-term contracts with loyalty discounts.*
2. **The first 12 months are the highest-risk period.** New customers churn far more often than long-tenured ones. → *Recommendation: build a structured onboarding/retention program for new customers.*
3. **High monthly charges without add-on services increase churn risk.** Customers paying a premium without Online Security or Tech Support are more likely to leave. → *Recommendation: bundle/cross-sell these services to increase perceived value.*
4. **Payment method matters.** Customers paying via electronic check churn more than those on automatic payment methods. → *Recommendation: promote autopay enrollment with a small incentive.*
5. **Fiber optic internet customers show higher churn** despite being a premium service — likely due to pricing or service reliability concerns worth investigating further.

---

## 💻 Streamlit Web App

The app provides a clean, modern interface where a user enters a customer's profile (demographics, account info, subscribed services) and receives:
- A clear **Churn / No Churn** prediction
- A **churn probability score**
- A **recommended retention action**

```bash
streamlit run app.py
```

---

## ✅ Conclusion

This project demonstrates a complete, real-world data science workflow — from raw, messy data to a deployed, interactive prediction tool. The Random Forest model achieves a strong **ROC-AUC of 0.844**, and more importantly, the analysis surfaces **clear, actionable business insights** (contract type, tenure, and service bundling) that a telecom company could use immediately to reduce churn and protect revenue.

---

## 🚀 Future Improvements

- Hyperparameter tuning using `GridSearchCV` / `RandomizedSearchCV`
- Experiment with advanced models: XGBoost, LightGBM, CatBoost
- Address class imbalance with SMOTE and compare against `class_weight='balanced'`
- Add a Customer Lifetime Value (CLV) model to prioritize retention spend by ROI
- Deploy the model as a REST API using FastAPI, in addition to the Streamlit app
- Set up an automated retraining/monitoring pipeline (basic MLOps)
- Add SHAP values for individual prediction explainability

---

## 📄 Resume / Portfolio Descriptions

### 📝 Resume Project Description (ATS-Friendly Bullet Points)

**Customer Churn Prediction | Python, Scikit-learn, Streamlit**
- Built an end-to-end machine learning pipeline on a 7,000+ record telecom dataset, performing data cleaning, feature engineering, and encoding to prepare data for predictive modeling.
- Trained and evaluated Logistic Regression and Random Forest classifiers, achieving 84.4% ROC-AUC by optimizing for precision, recall, and F1 score on an imbalanced target class.
- Conducted exploratory data analysis using Matplotlib and Seaborn to identify key churn drivers (contract type, tenure, service usage), translating findings into actionable business recommendations.
- Deployed the trained model as an interactive Streamlit web application, enabling real-time churn risk prediction from user-input customer data.

### 🐙 GitHub Project Description (short)
> End-to-end Customer Churn Prediction project using Python and Scikit-learn. Includes data cleaning, EDA, feature engineering, Logistic Regression & Random Forest models (ROC-AUC 0.84), and a Streamlit web app for real-time churn prediction.

### 💼 LinkedIn Project Description
> 🚀 Built a Customer Churn Prediction system to help telecom businesses proactively identify at-risk customers.
>
> Using Python, Pandas, and Scikit-learn, I cleaned and engineered features from a 7,000+ customer dataset, trained and compared Logistic Regression and Random Forest models (achieving 0.84 ROC-AUC), and visualized key churn drivers with Matplotlib/Seaborn.
>
> The biggest insight? Contract type and customer tenure are the strongest predictors of churn — customers on month-to-month contracts churn ~14x more than those on two-year contracts.
>
> I deployed the final model as an interactive Streamlit app where you can enter a customer's profile and get an instant churn risk prediction. 
>
> #DataScience #MachineLearning #Python #Streamlit #DataAnalytics

---

## 👤 Author

**[Your Name]**
Aspiring Data Analyst / Data Scientist
📧 [your.email@example.com] | 🔗 [LinkedIn] | 🐙 [GitHub]

---

## 📜 License

This project is licensed under the MIT License — free to use and modify for learning or portfolio purposes.
