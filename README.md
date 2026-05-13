# Credit Risk Scoring Model

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-green)
![SHAP](https://img.shields.io/badge/SHAP-0.44-red)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

Gradient boosting classifier for predicting consumer credit default. Trained on an open banking dataset with full SHAP-based explainability pipeline for business-ready reporting.

## Results

| Metric | Score |
|---|---|
| AUC-ROC | **0.87** |
| Gini Coefficient | **0.74** |
| KS Statistic | **0.57** |
| AUC-PR | **0.41** |
| Precision @ Top Decile | **0.28** |

## Project Structure

```
credit-risk-scoring/
├── config/
│   └── config.yaml            # Centralized hyperparameters & paths
├── data/                      # Raw & processed data (not committed)
├── notebooks/
│   └── analysis.py            # End-to-end analysis (jupytext % format)
├── reports/
│   └── figures/               # Generated plots
├── scripts/
│   ├── generate_data.py       # Synthetic dataset generator
│   ├── train.py               # Model training entry point
│   └── predict.py             # Batch scoring for new data
├── src/
│   └── credit_risk/
│       ├── data.py            # Data loading & validation
│       ├── features.py        # Feature engineering pipeline
│       ├── model.py           # XGBoost training & tuning
│       ├── evaluate.py        # Evaluation metrics & plots
│       └── explain.py         # SHAP explainability
└── tests/
    ├── test_features.py
    └── test_model.py
```

## Quickstart

```bash
# 1. Install dependencies
pip install -e ".[dev]"

# 2. Generate synthetic dataset (mirrors Give Me Some Credit format)
python scripts/generate_data.py

# 3. Train model with hyperparameter tuning
python scripts/train.py

# 4. Score new applicants
python scripts/predict.py --input data/new_applicants.csv --output data/scores.csv

# 5. Open the analysis notebook
jupytext --to notebook notebooks/analysis.py && jupyter lab notebooks/analysis.ipynb
```

Or use `make`:

```bash
make data      # generate synthetic data
make train     # train + evaluate + explain
make test      # run unit tests
make notebook  # convert and open notebook
```

## Methodology

### Dataset

`Give Me Some Credit` format — 150,000 consumer loan records with 10 bureau features and a binary default indicator (≈7% positive rate). The synthetic generator reproduces the original feature distributions and class imbalance.

To use the real Kaggle dataset:
```bash
kaggle competitions download -c GiveMeSomeCredit
cp cs-training.csv data/raw/training.csv
```

### Feature Engineering

| Feature | Description |
|---|---|
| `delinquency_total` | Sum of all past-due event counts |
| `log_income` | log1p(monthly\_income) — compresses right skew |
| `income_per_capita` | monthly\_income / (dependents + 1) |
| `utilization_x_delinquency` | Interaction: high util + history = elevated risk |
| `debt_to_income` | debt\_ratio × log1p(monthly\_income) |
| `age_bin` | Ordinal bucketing (18–25, 26–40, 41–60, 60+) |

### Model

`XGBoostClassifier` wrapped in an sklearn `Pipeline`:

- **Imbalance handling**: `scale_pos_weight` = negative / positive count  
- **Hyperparameter tuning**: Optuna TPE sampler, 50 trials, 5-fold stratified CV  
- **Calibration**: `CalibratedClassifierCV` (isotonic regression) for well-calibrated probabilities  
- **Threshold selection**: Youden's J statistic

### Explainability

SHAP `TreeExplainer` provides:

- **Global**: beeswarm + mean |SHAP| bar chart
- **Local**: waterfall plot per applicant
- **Dependence**: SHAP vs. feature value for top 5 features
- **Business report**: tabular SHAP breakdown, human-readable risk drivers

## Tech Stack

| Tool | Role |
|---|---|
| `xgboost` | Gradient boosting classifier |
| `scikit-learn` | Preprocessing pipeline, CV, metrics |
| `shap` | Model explainability |
| `optuna` | Hyperparameter optimization |
| `pandas / numpy` | Data manipulation |
| `matplotlib / seaborn` | Visualizations |
| `pytest` | Unit tests |

## Author

**Magdalena Syposz** — [GitLab @magdalenasyposz](https://gitlab.com/magdalenasyposz)
