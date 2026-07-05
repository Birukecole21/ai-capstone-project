# 💳 Enterprise Credit Score Prediction System

> An enterprise-grade machine learning system that predicts customer credit scores using optimized XGBoost, Explainable AI (SHAP), FastAPI, Docker, and Optuna.

---

## 📌 Project Overview

This project implements an end-to-end machine learning pipeline for predicting customer credit scores.

The system includes:

- Data validation
- Data preprocessing
- Exploratory Data Analysis (EDA)
- Feature engineering
- Multiple regression models
- Hyperparameter optimization using Optuna
- Explainable AI using SHAP
- FastAPI REST API
- Docker containerization

---

# 🏗️ System Architecture

```
                Raw Dataset
                     │
                     ▼
          Data Validation & Cleaning
                     │
                     ▼
        Feature Engineering & EDA
                     │
                     ▼
          Train Multiple ML Models
                     │
                     ▼
      Hyperparameter Optimization
                (Optuna)
                     │
                     ▼
           Best Model Selection
                     │
                     ▼
      Explainable AI (SHAP)
                     │
                     ▼
        FastAPI Prediction API
                     │
                     ▼
         Docker Container
```

---

# 📊 Dataset

- Customer financial information
- Income
- Savings
- Debt
- Spending behavior
- Financial ratios
- Credit score

Dataset Size:

- **10,000 customers**
- **86 input features**
- **Target:** Credit Score

---

# 🤖 Machine Learning Models

The following models were evaluated:

- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor
- XGBoost Regressor
- LightGBM Regressor
- CatBoost Regressor

The current best-performing model is **Tuned XGBoost**.

---

# 📈 Final Model Performance

| Metric | Value |
|---------|------:|
| Best Model | Tuned XGBoost |
| MAE | **9.1** |
| RMSE | **11.82** |
| R² Score | **0.9657** |

---

# 🔍 Explainable AI

This project uses SHAP (SHapley Additive exPlanations) to explain predictions.

Generated reports include:

- SHAP Summary Plot
- SHAP Feature Importance
- Feature Importance CSV
- Model Comparison Report

---

# 🚀 REST API

The prediction API is built using **FastAPI**.

Example request:

```json
{
    "INCOME": 75000,
    "SAVINGS": 25000,
    "DEBT": 12000
}
```

Example response:

```json
{
    "predicted_credit_score": 681.18
}
```

---

# 🐳 Docker

Build

```bash
docker build -t credit-score-api .
```

Run

```bash
docker run -p 7860:7860 credit-score-api
```

Swagger

```
http://localhost:7860/docs
```

---

# 🛠️ Technology Stack

- Python
- Pandas
- NumPy
- Scikit-Learn
- XGBoost
- LightGBM
- CatBoost
- Optuna
- SHAP
- FastAPI
- Docker
- Joblib
- Matplotlib

---

# 📂 Project Structure

```
app/
config/
data/
models/
reports/
src/
tests/
Dockerfile
requirements.txt
README.md
main.py
```

---

# 📌 Future Improvements

- MLflow Experiment Tracking
- CI/CD Pipeline
- Cloud Deployment (AWS/Azure)
- Authentication
- Monitoring and Logging

---

# 👨‍💻 Author

**Teddy Desta and Biruk Wakene**

Enterprise Machine Learning Engineer Capstone Project