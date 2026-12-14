# Telco Customer Churn Prediction

Binary classification of customer churn on the Kaggle Telco Customer Churn dataset
(`blastchar/telco-customer-churn`, 7,043 customers) with K-Nearest Neighbours,
Logistic Regression and Random Forest.

## Structure

```
data/      WA_Fn-UseC_-Telco-Customer-Churn.csv (from Kaggle)
src/
  data_prep.py   cleaning, stratified split, preprocessing (encoding + scaling)
  eda.py         exploratory analysis -> figures/eda_*.png, results/eda_summary.json
  modelling.py   3 models x 4 experimental settings, GridSearchCV tuning,
                 evaluation, bootstrap CIs, fairness audit, permutation importance
figures/   all charts used in the report
results/   metric tables (CSV/JSON) and the run log
```

## Experimental settings

| Setting | Hyperparameters | Imbalance handling |
|---|---|---|
| S1 | default | none |
| S2 | default | SMOTE (inside the pipeline) |
| S3 | tuned (GridSearchCV, 5-fold stratified CV, F1) | none |
| S4 | tuned | SMOTE |

## Reproduce

```bash
pip install -r requirements.txt
# download the CSV from https://www.kaggle.com/datasets/blastchar/telco-customer-churn into data/
python src/eda.py
python src/modelling.py     # about 6-7 minutes on 2 CPU cores
```

All randomness is seeded (`random_state=42`).

## Headline result (test set, S4)

| Model | Recall | F1 | ROC-AUC |
|---|---|---|---|
| KNN | 0.791 | 0.610 | 0.827 |
| Logistic Regression | 0.775 | 0.616 | 0.837 |
| Random Forest | 0.781 | 0.630 | 0.844 |
