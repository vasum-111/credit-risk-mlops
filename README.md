# 📊 Credit Risk MLOps Pipeline

Production-grade end-to-end ML pipeline for credit risk scoring — from raw loan data to deployed model with drift monitoring, A/B testing, and automated retraining triggers.

> **Built to demonstrate:** MLOps · Feature Store · MLflow · Model Registry · Drift Detection · Champion/Challenger A/B Testing

---

## 📈 Model Performance

| Model | ROC-AUC | Gini | KS Statistic |
|-------|---------|------|--------------|
| LightGBM (Champion) | **0.812** | 0.624 | 0.482 |
| XGBoost (Challenger) | 0.798 | 0.596 | 0.461 |
| Logistic Baseline | 0.743 | 0.486 | 0.389 |

*Trained on Home Credit Default Risk dataset (307,511 loan applications)*

---

## 🏗️ MLOps Architecture

```
Raw Data (CSV/Parquet)
        │
        ▼
┌───────────────────┐
│  Feature Pipeline  │  → feature store (Parquet cache)
│  (src/pipeline)    │  → versioned feature sets
└────────┬──────────┘
         │
         ▼
┌───────────────────────────────┐
│  Training Pipeline             │
│  - LightGBM + XGBoost         │  → MLflow experiment tracking
│  - Cross-validation            │  → model registry (staging/prod)
│  - Hyperparameter tuning       │
└────────┬──────────────────────┘
         │
         ▼
┌───────────────────────────────┐
│  Champion/Challenger           │
│  A/B Testing Framework         │  → traffic split (90/10 → promote)
└────────┬──────────────────────┘
         │
         ▼
┌───────────────────────────────┐
│  Serving API (FastAPI)         │  → /score endpoint
│  + Feature Store Lookup        │  → real-time + batch scoring
└────────┬──────────────────────┘
         │
         ▼
┌───────────────────────────────┐
│  Monitoring                    │
│  - PSI drift detection         │  → alert → trigger retrain
│  - Score distribution          │
│  - Business KPIs               │
└───────────────────────────────┘
```

---

## 🚀 Quick Start

```bash
git clone https://github.com/YOUR_USERNAME/credit-risk-mlops
cd credit-risk-mlops
pip install -r requirements.txt

# Download data: https://www.kaggle.com/c/home-credit-default-risk/data
# Place in data/raw/

# Run full pipeline
python src/pipeline/run_pipeline.py --config configs/default.yaml

# Launch MLflow UI
mlflow ui --port 5000

# Start serving API
uvicorn src.serving.api:app --reload --port 8000

# Monitor drift
python src/monitoring/run_monitoring.py --reference data/train --current data/recent
```

---

## 📁 Project Structure

```
credit-risk-mlops/
├── src/
│   ├── pipeline/
│   │   ├── run_pipeline.py      # Orchestrates full train/eval/register cycle
│   │   ├── data_loader.py       # Loads and merges Home Credit tables
│   │   └── feature_store.py     # Feature caching and versioning
│   ├── features/
│   │   └── feature_engineering.py  # 200+ engineered features
│   ├── models/
│   │   ├── trainer.py           # LightGBM + XGBoost training
│   │   ├── evaluator.py         # Gini, KS, scorecard metrics
│   │   └── registry.py          # MLflow model registry wrapper
│   ├── monitoring/
│   │   ├── drift_monitor.py     # PSI + KS drift monitoring
│   │   └── ab_tracker.py        # Champion/challenger performance tracking
│   └── serving/
│       ├── api.py               # FastAPI scoring endpoint
│       └── ab_router.py         # Traffic splitting logic
├── configs/
│   └── default.yaml             # All hyperparameters and thresholds
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_feature_selection.ipynb
│   └── 03_model_evaluation.ipynb
├── tests/
└── requirements.txt
```

---

## 🔧 Key Features

### Feature Engineering (200+ features)
- Bureau aggregates: delinquency history, credit utilization
- Application features: income ratios, annuity/credit ratios
- Previous loan behavior: payment delays, credit amounts
- Installment patterns: DPD statistics, payment regularity

### Champion/Challenger A/B Testing
```python
# 10% traffic to challenger, 90% to champion
router = ABRouter(champion_weight=0.90, challenger_weight=0.10)
model_id = router.route(application_id)
score = models[model_id].predict(features)
```
Challenger promotes to champion when: ROC-AUC improves by ≥ 0.5pp over 4 weeks.

### Automated Drift Monitoring
- **PSI > 0.2**: Triggers Slack alert + scheduled retrain
- **Score distribution shift**: KS-test on daily score histogram
- **Business KPIs**: Approval rate, predicted default rate trends

---

## 🔧 Tech Stack

| Component | Technology |
|-----------|-----------|
| ML Framework | LightGBM, XGBoost, scikit-learn |
| Experiment Tracking | MLflow |
| Feature Store | Parquet + Pandas (production: Feast/Tecton) |
| API | FastAPI |
| Monitoring | Evidently AI + custom PSI |
| Orchestration | Python (production: Airflow/Prefect) |
| Config Management | Hydra / YAML |
