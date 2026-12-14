"""
Part B - Flowers Recognition: predict the flower in ONE new image with the saved models.

Used by the GUI (gui/flowers_tab.py). It never trains or fits anything; it only loads files
that were saved by the team:
  - preprocessing/artifacts/flowers/scaler.joblib        (fitted on the training set, flowers_data_prep.py)
  - preprocessing/artifacts/flowers/pca.joblib           (fitted on the training set, flowers_data_prep.py)
  - preprocessing/artifacts/flowers/label_encoder.joblib (class names, flowers_data_prep.py)
  - models/flowers_logistic_regression.joblib, flowers_knn.joblib, flowers_kmeans.joblib
    (trained in flowers_models.ipynb)

The image preprocessing is NOT written again here: we call transform_new_image() from
flowers_data_prep.py, which is exactly the code used to build the training features:
    resize to 64x64 -> pixels / 255 -> HOG + HSV color histogram (1812 features)
    -> saved StandardScaler -> saved PCA (only for K-Means, 498 features)

Example:
    from predict_flower import predict_flower
    result = predict_flower("some_flower.jpg", "logistic_regression")
    print(result["label"])
"""

import sys
from pathlib import Path

import joblib
from PIL import Image, UnidentifiedImageError

# Paths are built from this file's location, so the module works from any working directory
PART_B_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = PART_B_DIR / "preprocessing" / "artifacts" / "flowers"
MODELS_DIR = PART_B_DIR / "models"

# Member 3's preprocessing file lives in part_b_images/preprocessing/
sys.path.insert(0, str(PART_B_DIR / "preprocessing"))
from flowers_data_prep import transform_new_image  # noqa: E402  (import after the path is added)

SCALER_PATH = ARTIFACTS_DIR / "scaler.joblib"
PCA_PATH = ARTIFACTS_DIR / "pca.joblib"
LABEL_ENCODER_PATH = ARTIFACTS_DIR / "label_encoder.joblib"

MODEL_PATHS = {
    "logistic_regression": MODELS_DIR / "flowers_logistic_regression.joblib",
    "knn": MODELS_DIR / "flowers_knn.joblib",
    "kmeans": MODELS_DIR / "flowers_kmeans.joblib",
}
MODEL_DISPLAY_NAMES = {
    "logistic_regression": "Logistic Regression",
    "knn": "KNN Classifier",
    "kmeans": "K-Means (clustering)",
}
# Chosen in flowers_models.ipynb: the model with the highest validation accuracy
DEFAULT_MODEL = "logistic_regression"

SUPPORTED_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp"]  # the same types flowers_data_prep.py reads
MIN_IMAGE_SIZE = 32  # smaller images have almost no detail left for HOG features

# Files are loaded only once and kept here for the next predictions
loaded_files = {}


def load_file(path):
    """Load a saved joblib file the first time it is needed, then reuse it."""
    if path not in loaded_files:
        if not path.exists():
            raise FileNotFoundError(f"Missing file: {path}")
        loaded_files[path] = joblib.load(path)
    return loaded_files[path]


def get_class_names():
    """Flower names in the order of the label encoder (class index 0, 1, 2, ...)."""
    return [str(name) for name in load_file(LABEL_ENCODER_PATH).classes_]


def load_all_files():
    """Load the scaler, PCA, label encoder and every model (the GUI calls this once at start-up)."""
    for path in [SCALER_PATH, PCA_PATH, LABEL_ENCODER_PATH] + list(MODEL_PATHS.values()):
        load_file(path)


def open_image(image_path):
    """Open an image file and check it. Raises ValueError with a clear message if it cannot be used."""
    image_path = Path(image_path)
    if not image_path.exists():
        raise ValueError(f"The image file does not exist: {image_path}")
    if image_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{image_path.suffix}'. Use: {', '.join(SUPPORTED_EXTENSIONS)}")
    try:
        image = Image.open(image_path)
        image.load()  # read all pixels now, so a corrupted file fails here
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError(f"The file could not be read as an image (it may be corrupted): {error}")
    width, height = image.size
    if width < MIN_IMAGE_SIZE or height < MIN_IMAGE_SIZE:
        raise ValueError(f"The image is too small ({width}x{height}). "
                         f"It must be at least {MIN_IMAGE_SIZE}x{MIN_IMAGE_SIZE} pixels.")
    return image


def predict_flower(image_path, model_name=DEFAULT_MODEL):
    """Predict the flower in one image.

    model_name: "logistic_regression", "knn" or "kmeans".
    Returns a dictionary:
        "label"         -> predicted flower name
        "cluster"       -> cluster number (K-Means only, otherwise None)
        "probabilities" -> {flower name: value} (Logistic Regression and KNN only, otherwise None)
    """
    if model_name not in MODEL_PATHS:
        raise ValueError(f"Unknown model_name {model_name!r}. Choose one of {list(MODEL_PATHS)}")

    # 1. Load the saved files (only the first time) and the image
    bundle = load_file(MODEL_PATHS[model_name])  # dict saved by flowers_models.ipynb
    model = bundle["model"]
    scaler = load_file(SCALER_PATH)
    pca = load_file(PCA_PATH)
    class_names = get_class_names()
    image = open_image(image_path)

    # 2. Same features as in training: HOG + color histogram -> scaler -> PCA if the model used PCA
    if bundle["use_pca"]:
        features = transform_new_image(image, scaler, pca)
    else:
        features = transform_new_image(image, scaler)

    # 3. The model must receive exactly the number of features it was trained with
    if features.shape[1] != model.n_features_in_:
        raise ValueError(f"Feature size mismatch: the image gives {features.shape[1]} features "
                         f"but the model expects {model.n_features_in_}.")

    # 4. Predict
    if model_name == "kmeans":
        # K-Means gives a cluster number, not a class. The cluster is turned into a flower name with
        # the mapping saved in the notebook (most frequent training label inside each cluster).
        cluster = int(model.predict(features)[0])
        class_index = bundle["cluster_to_label"][cluster]
        return {"label": class_names[class_index], "cluster": cluster, "probabilities": None}

    class_index = int(model.predict(features)[0])
    probabilities = model.predict_proba(features)[0]
    probability_by_name = {}
    for index, value in zip(model.classes_, probabilities):
        probability_by_name[class_names[int(index)]] = float(value)
    return {"label": class_names[class_index], "cluster": None, "probabilities": probability_by_name}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict_flower.py path/to/image.jpg")
    else:
        for key, display_name in MODEL_DISPLAY_NAMES.items():
            print(f"{display_name:22s}: {predict_flower(sys.argv[1], key)}")
