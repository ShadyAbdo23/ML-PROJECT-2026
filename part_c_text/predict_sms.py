"""
Part C - SMS Spam Detection: predict if ONE new message is spam or ham with the saved model.

Used by the GUI (gui/sms_tab.py). It never trains or fits anything. It loads:
  - models/sms_spam_model.pkl : a dict saved by SMS_Spam_Classification.ipynb with
        "model"      -> the trained Linear SVM (LinearSVC, C=10), the model selected on validation
        "vectorizer" -> the TF-IDF vectorizer fitted on the training messages (5,000 words)
  - preprocessing/preprocessing.py : the team's text cleaning function preprocess_text()

Only the Linear SVM was saved by the notebook (the Logistic Regression model was evaluated
but not saved), so the GUI uses this one model.

Example:
    from predict_sms import predict_message
    result = predict_message("WINNER! Claim your free prize now")
    print(result["label"])   # "spam" or "ham"
"""

import importlib.util
from pathlib import Path

import joblib

# Paths are built from this file's location, so the module works from any working directory
PART_C_DIR = Path(__file__).resolve().parent
MODEL_PATH = PART_C_DIR / "models" / "sms_spam_model.pkl"
PREPROCESSING_PATH = PART_C_DIR / "preprocessing" / "preprocessing.py"

MODEL_DISPLAY_NAME = "Linear SVM (C = 10, TF-IDF with 5,000 words)"

# Files are loaded only once and kept here for the next predictions
loaded = {}


def load_preprocess_function():
    """Load preprocess_text() from part_c_text/preprocessing/preprocessing.py.

    Part A also has a folder called "preprocessing", so a normal "import preprocessing" could load
    the wrong file. Loading the file by its exact path avoids that.
    Note: preprocessing.py downloads the NLTK stopword list the first time (needs internet once).
    """
    if "preprocess_text" not in loaded:
        if not PREPROCESSING_PATH.exists():
            raise FileNotFoundError(f"Missing file: {PREPROCESSING_PATH}")
        spec = importlib.util.spec_from_file_location("sms_preprocessing", PREPROCESSING_PATH)
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except LookupError:
            raise RuntimeError("The NLTK stopword list is missing. Connect to the internet once and run: "
                               "python -c \"import nltk; nltk.download('stopwords')\"")
        loaded["preprocess_text"] = module.preprocess_text
    return loaded["preprocess_text"]


def load_model():
    """Load the saved model and the fitted TF-IDF vectorizer (only the first time)."""
    if "artifact" not in loaded:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Missing file: {MODEL_PATH}")
        loaded["artifact"] = joblib.load(MODEL_PATH)
    artifact = loaded["artifact"]
    return artifact["model"], artifact["vectorizer"]


def predict_message(message):
    """Predict one SMS message.

    Returns a dictionary:
        "label"         -> "spam" or "ham"
        "clean_text"    -> the message after the team's text cleaning
        "known_words"   -> how many words of the cleaned message are in the TF-IDF vocabulary
    Raises ValueError for an empty message.
    """
    if not isinstance(message, str) or message.strip() == "":
        raise ValueError("The message is empty. Please type an SMS message.")

    preprocess_text = load_preprocess_function()
    model, vectorizer = load_model()

    # 1. Same cleaning as in the notebook: HTML, lowercase, remove numbers/punctuation and stopwords
    clean_text = preprocess_text(message)

    # 2. TF-IDF with the vectorizer fitted on the training set (transform only, never fit)
    features = vectorizer.transform([clean_text])

    # 3. Predict with the saved Linear SVM
    label = str(model.predict(features)[0])
    return {"label": label, "clean_text": clean_text, "known_words": int(features.nnz)}


if __name__ == "__main__":
    for text in ["WINNER!! You have won a 1000 cash prize. Call 09061701461 to claim now",
                 "Ok, see you at the library at 5 pm"]:
        print(predict_message(text)["label"], "<-", text)
