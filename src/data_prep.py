"""Data loading, cleaning and preprocessing for the Telco Customer Churn dataset.

Dataset: Telco Customer Churn (Kaggle, blastchar/telco-customer-churn),
file WA_Fn-UseC_-Telco-Customer-Churn.csv, 7,043 rows x 21 columns.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
RANDOM_STATE = 42
TEST_SIZE = 0.20

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
# Service add-ons whose "No internet service" / "No phone service" level
# duplicates information already held in InternetService / PhoneService.
INTERNET_ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                   "TechSupport", "StreamingTV", "StreamingMovies"]
SENSITIVE = ["gender", "SeniorCitizen"]


def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    """Read the CSV exactly as published."""
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix types, missing values and redundant category levels.

    1. TotalCharges is stored as text; 11 rows hold a blank string. All 11
       have tenure == 0 (customers who have not yet been billed), so the
       correct value is 0, not the mean/median.
    2. customerID is an identifier with no predictive meaning -> dropped.
    3. "No internet service" / "No phone service" are collapsed into "No";
       the information is kept in InternetService / PhoneService, and the
       collapse removes perfectly collinear dummy columns.
    4. SeniorCitizen (0/1) is relabelled No/Yes so it is treated like the
       other binary categoricals; the target Churn is mapped to 1/0.
    """
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip()
                                       .replace("", np.nan))
    blank = df["TotalCharges"].isna()
    assert (df.loc[blank, "tenure"] == 0).all(), "blank TotalCharges with tenure > 0"
    df.loc[blank, "TotalCharges"] = 0.0

    df = df.drop(columns=["customerID"])
    df[INTERNET_ADDONS] = df[INTERNET_ADDONS].replace("No internet service", "No")
    df["MultipleLines"] = df["MultipleLines"].replace("No phone service", "No")
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1}).astype(int)
    return df


def split(df: pd.DataFrame, drop_cols=("gender",)):
    """Stratified 80/20 hold-out split.

    gender is dropped from the model inputs by default (fairness-through-
    unawareness; see report section 6). It is returned separately, together
    with SeniorCitizen, so that group-level fairness can still be audited.
    """
    y = df["Churn"]
    X = df.drop(columns=["Churn", *drop_cols])
    sens = df[SENSITIVE]
    return train_test_split(X, y, sens, test_size=TEST_SIZE, stratify=y,
                            random_state=RANDOM_STATE)


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """One-hot encode categoricals, standardise numerics.

    Fitted inside each pipeline, so scaling statistics are learned from the
    training folds only (no leakage into validation folds or the test set).
    """
    numeric = [c for c in NUMERIC if c in X.columns]
    categorical = [c for c in X.columns if c not in numeric]
    return ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore",
                              sparse_output=False), categorical),
    ])
