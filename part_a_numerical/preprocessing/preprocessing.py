"""
Part A - Medical Insurance Cost: data preparation helpers.

Used by:
  - insurance_data_preparation.ipynb (EDA + preprocessing + split)
  - the modelling notebook (Linear Regression / KNN Regressor)
  - the GUI (to transform the values a user types before predicting)
"""

import os

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42

TARGET = "charges"
NUMERICAL_COLS = ["age", "bmi", "children"]
CATEGORICAL_COLS = ["sex", "smoker", "region"]

PART_A_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DATA_PATH = os.path.join(PART_A_DIR, "data", "insurance.csv")
PROCESSED_DIR = os.path.join(PART_A_DIR, "data", "processed")
PREPROCESSOR_PATH = os.path.join(PART_A_DIR, "models", "preprocessor.pkl")


def load_data(path=RAW_DATA_PATH):
    """Read the raw CSV exactly as released."""
    return pd.read_csv(path)


def clean_data(df):
    """Fix text formatting, remove impossible values and duplicate rows."""
    df = df.copy()

    # Same category written differently ("Male", " male") must become one value
    for col in CATEGORICAL_COLS:
        df[col] = df[col].str.strip().str.lower()

    # Values that cannot be real are treated as missing, then imputed later
    df["age"] = df["age"].mask((df["age"] < 0) | (df["age"] > 120))
    df["bmi"] = df["bmi"].mask((df["bmi"] <= 0) | (df["bmi"] > 100))
    df["children"] = df["children"].mask(df["children"] < 0)

    # A row without the target cannot be used for training or evaluation
    df = df.dropna(subset=[TARGET])

    # An exact duplicate adds no information and could leak between splits
    df = df.drop_duplicates().reset_index(drop=True)
    return df


def split_data(df, val_size=0.15, test_size=0.15, random_state=RANDOM_STATE):
    """Split into 70% train / 15% validation / 15% test."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    # First cut off the test set, then split the rest into train and validation
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    val_ratio = val_size / (1 - test_size)  # 0.15 / 0.85 of the remaining data
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_ratio, random_state=random_state
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_preprocessor():
    """Imputation + scaling for numbers, imputation + one-hot encoding for categories."""
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numerical_pipeline, NUMERICAL_COLS),
        ("cat", categorical_pipeline, CATEGORICAL_COLS),
    ])


def get_feature_names(preprocessor):
    """Readable names of the columns produced by the fitted preprocessor."""
    names = preprocessor.get_feature_names_out()
    return [name.split("__", 1)[1] for name in names]


def load_splits(processed_dir=PROCESSED_DIR):
    """Load the saved (cleaned, not yet scaled) train / validation / test sets."""
    splits = {}
    for name in ["train", "val", "test"]:
        df = pd.read_csv(os.path.join(processed_dir, f"{name}.csv"))
        splits[name] = (df.drop(columns=[TARGET]), df[TARGET])
    return splits


def load_processed_splits(processed_dir=PROCESSED_DIR, preprocessor_path=PREPROCESSOR_PATH):
    """Ready-to-train arrays: the saved splits transformed by the saved preprocessor
    (fitted on the training set only)."""
    preprocessor = joblib.load(preprocessor_path)
    splits = load_splits(processed_dir)
    X_train = preprocessor.transform(splits["train"][0])
    X_val = preprocessor.transform(splits["val"][0])
    X_test = preprocessor.transform(splits["test"][0])
    return (X_train, X_val, X_test,
            splits["train"][1], splits["val"][1], splits["test"][1],
            get_feature_names(preprocessor))
