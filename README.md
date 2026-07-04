# 📉 Customer Churn Prediction

An end-to-end machine learning system that predicts which telecom customers are likely to churn, with a trained model, a REST API for real-time scoring, automated tests, and CI — built to mirror how churn-prediction models are actually shipped in industry.

![CI](https://github.com/YOUR_USERNAME/churn-prediction/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

## 🎯 Problem

Customer churn costs subscription businesses far more than retention does. This project builds a system that flags at-risk customers **before** they leave, so a business can target them with retention offers — and explains *why* each customer is flagged, not just that they are.

## 🏗️ Architecture

```
Raw customer data
      │
      ▼
Feature engineering (preprocess.py)
      │
      ▼
Model comparison + hyperparameter tuning (train.py)
  ├── Logistic Regression
  ├── Random Forest
  └── Gradient Boosting
      │
      ▼
Champion model selection (by ROC-AUC) → models/churn_model.joblib
      │
      ▼
Flask REST API (api/app.py) → /predict endpoint
```

## 📊 Results

Three models were trained with 5-fold cross-validated grid search and compared on a held-out test set:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** ⭐ | 0.706 | 0.512 | 0.706 | 0.594 | **0.779** |
| Random Forest | 0.696 | 0.499 | 0.659 | 0.568 | 0.760 |
| Gradient Boosting | 0.752 | 0.654 | 0.391 | 0.489 | 0.773 |

⭐ Logistic Regression was selected as the champion model — it has the best ROC-AUC and the highest recall, which matters most here: in churn prediction, **missing an at-risk customer (false negative) is costlier than a false alarm**, since a missed churner is lost revenue while a false alarm just costs a retention email.

See `reports/` for the full classification report, confusion matrix, ROC curve comparison, and feature importance chart.

### Top churn drivers (permutation importance)
Contract type, tenure, and monthly charges are consistently the strongest predictors — customers on month-to-month contracts with high charges and low tenure churn at far higher rates. See `reports/feature_importance.png`.

## 📁 Project Structure

```
churn-prediction/
├── data/
│   └── generate_data.py      # Synthetic dataset generator (Telco-schema compatible)
├── src/
│   ├── preprocess.py         # Cleaning, feature engineering, train/test split
│   ├── train.py              # Multi-model training, tuning, evaluation, reporting
│   └── predict.py            # Inference helper used by the API
├── api/
│   └── app.py                # Flask REST API
├── notebooks/
│   └── eda.py                # Exploratory data analysis charts
├── tests/
│   └── test_pipeline.py      # Unit tests for preprocessing, model, and API
├── reports/                  # Generated charts and metrics (created on run)
├── models/                   # Persisted trained model (created on run)
├── .github/workflows/ci.yml  # CI: install → train → test, on every push
├── Dockerfile
├── requirements.txt
└── README.md
```

## 🚀 Quickstart

```bash
git clone https://github.com/YOUR_USERNAME/churn-prediction.git
cd churn-prediction
pip install -r requirements.txt

# 1. Generate the dataset
python data/generate_data.py

# 2. Run EDA (optional, generates charts in reports/eda/)
python notebooks/eda.py

# 3. Train and evaluate all models
python src/train.py

# 4. Run the API
python api/app.py
```

### Score a customer

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
        "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
        "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "Fiber optic", "OnlineSecurity": "No", "TechSupport": "No",
        "StreamingTV": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 89.5, "TotalCharges": 179.0
      }'
```

```json
{
  "churn_probability": 0.9606,
  "churn_prediction": "Yes",
  "risk_tier": "High"
}
```

### Run tests

```bash
pytest tests/ -v
```

### Run with Docker

```bash
docker build -t churn-prediction .
docker run -p 5000:5000 churn-prediction
```

## 🧠 Design Decisions

- **Synthetic, schema-faithful data**: the generator mirrors IBM's well-known Telco Churn dataset schema, with churn probability driven by realistic business logic (contract type, tenure, charges, support add-ons). This means the entire pipeline drops in unchanged if you swap in the real dataset or your own production data — just point `generate_data.py`'s output at your own CSV.
- **Model comparison over a single model**: three architecturally different models (linear, bagging, boosting) are tuned and compared rather than assuming one algorithm is best — the data decides the champion.
- **ROC-AUC as the primary metric**: chosen over raw accuracy because churn datasets are imbalanced (~30% churn rate here); ROC-AUC and recall better reflect business cost.
- **Pipeline-based preprocessing**: `ColumnTransformer` + `Pipeline` ensures preprocessing is fit only on training data and reused identically at inference — eliminating train/serve skew.
- **Permutation importance for explainability**: a model-agnostic explainability method that works regardless of which model wins the comparison.

## 🔭 Going Further

This project intentionally uses lightweight, dependency-light tools so it runs anywhere. To extend it:

- **XGBoost / LightGBM**: swap into `CANDIDATE_MODELS` in `src/train.py` for typically stronger gradient boosting performance (`pip install xgboost`)
- **SHAP**: replace permutation importance with SHAP values for per-prediction explanations (`pip install shap`)
- **FastAPI**: swap the Flask API for FastAPI + Pydantic schemas for automatic validation and OpenAPI docs (`pip install fastapi uvicorn`)
- **MLflow**: track experiments and model versions across training runs
- **Real data**: drop in the [IBM Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) from Kaggle — the schema is already compatible

## 📜 License

MIT — see [LICENSE](LICENSE).
