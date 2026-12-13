"""
Part A - Medical Insurance Cost: predict charges with the saved models.

Used by the GUI. It only loads files saved by the notebooks; it never trains or fits anything:
  - models/preprocessor.pkl       (fitted in insurance_data_preparation.ipynb)
  - models/linear_regression.pkl  (trained in insurance_models.ipynb)
  - models/knn_regressor.pkl      (trained in insurance_models.ipynb)

Example:
    from predict_insurance import predict_charges
    charges = predict_charges(age=45, sex="male", bmi=28.5, children=2,
                              smoker="no", region="northwest", model_name="knn_regressor")
"""

import os
from functools import lru_cache
from numbers import Real

import joblib
import pandas as pd

# Paths are built from this file's location, so the module works from any working directory
PART_A_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(PART_A_DIR, "models")
PREPROCESSOR_PATH = os.path.join(MODELS_DIR, "preprocessor.pkl")

MODEL_PATHS = {
    "linear_regression": os.path.join(MODELS_DIR, "linear_regression.pkl"),
    "knn_regressor": os.path.join(MODELS_DIR, "knn_regressor.pkl"),
}
MODEL_DISPLAY_NAMES = {
    "linear_regression": "Linear Regression",
    "knn_regressor": "KNN Regressor",
}
# Chosen in insurance_models.ipynb: the model with the lowest validation RMSE
DEFAULT_MODEL = "linear_regression"

# Raw input columns, in the same order as the training CSV files
FEATURE_COLUMNS = ["age", "sex", "bmi", "children", "smoker", "region"]

SEX_VALUES = ["female", "male"]
SMOKER_VALUES = ["no", "yes"]
REGION_VALUES = ["northeast", "northwest", "southeast", "southwest"]

# Accepted ranges for the GUI. The training data covers age 18-64, BMI 15.96-53.13 and 0-5 children,
# so predictions far outside those ranges are extrapolations and less reliable.
AGE_RANGE = (18, 100)
BMI_RANGE = (10.0, 70.0)
CHILDREN_RANGE = (0, 10)


@lru_cache(maxsize=None)
def load_file(path):
    """Load a saved joblib file once and keep it in memory for the next predictions."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}. Run insurance_models.ipynb first.")
    return joblib.load(path)


def check_number(name, value, low, high, whole_number):
    """Return value as a number if it is valid, otherwise raise ValueError."""
    if isinstance(value, bool) or not isinstance(value, Real):  # Real also accepts NumPy numbers
        raise ValueError(f"{name} must be a number, got {value!r}")
    if value != value:  # NaN is the only value that is not equal to itself
        raise ValueError(f"{name} must not be NaN")
    if whole_number and value != int(value):
        raise ValueError(f"{name} must be a whole number, got {value!r}")
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}, got {value!r}")
    return int(value) if whole_number else float(value)


def check_choice(name, value, allowed):
    """Return the cleaned text value if it is one of the allowed categories, otherwise raise ValueError."""
    if not isinstance(value, str):
        raise ValueError(f"{name} must be text, got {value!r}")
    cleaned = value.strip().lower()  # same cleaning as clean_data() in preprocessing.py
    if cleaned not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {value!r}")
    return cleaned


def predict_charges(age, sex, bmi, children, smoker, region, model_name=DEFAULT_MODEL):
    """Predict the yearly insurance charges (in dollars) of one person.

    model_name: "linear_regression" or "knn_regressor" (default: the model selected on validation).
    Raises ValueError for invalid inputs or an unknown model name.
    """
    if model_name not in MODEL_PATHS:
        raise ValueError(f"Unknown model_name {model_name!r}. Choose one of {list(MODEL_PATHS)}")

    # 1. Validate the raw inputs
    person = {
        "age": check_number("age", age, *AGE_RANGE, whole_number=True),
        "sex": check_choice("sex", sex, SEX_VALUES),
        "bmi": check_number("bmi", bmi, *BMI_RANGE, whole_number=False),
        "children": check_number("children", children, *CHILDREN_RANGE, whole_number=True),
        "smoker": check_choice("smoker", smoker, SMOKER_VALUES),
        "region": check_choice("region", region, REGION_VALUES),
    }

    # 2. One-row DataFrame with the original column names (the preprocessor selects columns by name)
    input_df = pd.DataFrame([person], columns=FEATURE_COLUMNS)

    # 3. Transform with the already fitted preprocessor (transform only, never fit)
    features = load_file(PREPROCESSOR_PATH).transform(input_df)

    # 4. Predict with the requested saved model
    prediction = load_file(MODEL_PATHS[model_name]).predict(features)[0]
    return float(prediction)


if __name__ == "__main__":
    sample = {"age": 45, "sex": "male", "bmi": 28.5, "children": 2, "smoker": "no", "region": "northwest"}
    for key, display_name in MODEL_DISPLAY_NAMES.items():
        print(f"{display_name:17s}: {predict_charges(**sample, model_name=key):,.2f} $")
