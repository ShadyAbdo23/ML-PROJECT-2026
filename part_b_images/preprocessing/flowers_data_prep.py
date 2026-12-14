"""
Part B (Images) - Member 3: Flowers - Data Preparation
=======================================================
Steps:
  1. Load raw images from class folders (skip corrupted files)
  2. Resize to one fixed size + normalize pixel values to [0, 1]
  3. Feature extraction: HOG + HSV color histogram
  4. Stratified split 70/15/15 (BEFORE fitting any scaler/PCA)
  5. Fit StandardScaler and PCA on TRAIN only
  6. Save everything to artifacts/flowers/ for Member 4 (models) and the GUI

Expected raw dataset layout (Kaggle "Flowers Recognition"):
    data/flowers/daisy/*.jpg
    data/flowers/dandelion/*.jpg
    data/flowers/rose/*.jpg
    data/flowers/sunflower/*.jpg
    data/flowers/tulip/*.jpg

Install:
    pip install numpy pillow scikit-image scikit-learn joblib matplotlib

Run:
    python flowers_data_prep.py
"""
from pathlib import Path
import json

import numpy as np
import joblib
import matplotlib.pyplot as plt
from PIL import Image, UnidentifiedImageError
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ----------------------------- Config ---------------------------------
RANDOM_STATE = 42
IMG_SIZE = 64                  # every image -> 64 x 64
HIST_BINS = 16                 # bins per HSV channel
PCA_VARIANCE = 0.95            # keep 95% of the variance
DATA_DIR = Path("flowers")
OUT_DIR = Path("artifacts/flowers")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


# ------------------------ Reusable (GUI uses these) -------------------
def preprocess_image(img: Image.Image) -> np.ndarray:
    """Resize to a fixed size and normalize pixel values to [0, 1]."""
    img = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    return np.asarray(img, dtype=np.float32) / 255.0


def extract_features(img: Image.Image) -> np.ndarray:
    """HOG (shape/texture) + HSV color histogram (color) for ONE image."""
    arr = preprocess_image(img)

    gray = rgb2gray(arr)
    hog_feat = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
    )

    hsv = rgb2hsv(arr)
    hist = []
    for c in range(3):
        h, _ = np.histogram(hsv[..., c], bins=HIST_BINS, range=(0.0, 1.0))
        hist.append(h / h.sum())
    color_feat = np.concatenate(hist)

    return np.concatenate([hog_feat, color_feat]).astype(np.float32)


def transform_new_image(img: Image.Image, scaler, pca=None) -> np.ndarray:
    """For the GUI: raw image -> features ready for a saved model."""
    x = extract_features(img).reshape(1, -1)
    x = scaler.transform(x)
    if pca is not None:
        x = pca.transform(x)
    return x


# ------------------------------ Loading -------------------------------
def load_dataset(data_dir: Path):
    class_dirs = sorted(
        d for d in data_dir.iterdir()
        if d.is_dir() and any(p.suffix.lower() in IMG_EXTS for p in d.iterdir())
    )
    if not class_dirs:
        raise FileNotFoundError(f"No class folders with images found in {data_dir}")

    features, labels, thumbs = [], [], []
    skipped = 0
    for cdir in class_dirs:
        for path in sorted(cdir.iterdir()):
            if path.suffix.lower() not in IMG_EXTS:
                continue
            try:
                with Image.open(path) as im:
                    im.load()
                    features.append(extract_features(im))
                    thumbs.append((preprocess_image(im) * 255).astype(np.uint8))
                    labels.append(cdir.name)
            except (UnidentifiedImageError, OSError):
                skipped += 1
        print(f"  loaded class '{cdir.name}'")
    print(f"Skipped corrupted files: {skipped}")
    return np.array(features), np.array(labels), np.array(thumbs), [d.name for d in class_dirs]


# ------------------------------ Plots ---------------------------------
def plot_class_distribution(labels, path):
    names, counts = np.unique(labels, return_counts=True)
    plt.figure(figsize=(7, 4))
    plt.bar(names, counts)
    plt.title("Images per class")
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_samples(thumbs, labels, path, per_class=5):
    names = np.unique(labels)
    fig, axes = plt.subplots(len(names), per_class, figsize=(per_class * 1.6, len(names) * 1.6))
    for i, name in enumerate(names):
        imgs = thumbs[labels == name][:per_class]
        for j in range(per_class):
            ax = axes[i, j]
            ax.axis("off")
            if j < len(imgs):
                ax.imshow(imgs[j])
            if j == 0:
                ax.set_title(name, fontsize=8, loc="left")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


# ------------------------------- Main ---------------------------------
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("1) Loading + resizing + extracting features ...")
    X, y_text, thumbs, class_names = load_dataset(DATA_DIR)
    print(f"   images: {len(X)} | feature size: {X.shape[1]} | classes: {class_names}")

    plot_class_distribution(y_text, OUT_DIR / "class_distribution.png")
    plot_samples(thumbs, y_text, OUT_DIR / "sample_images.png")

    le = LabelEncoder()
    y = le.fit_transform(y_text)

    print("2) Stratified split 70/15/15 ...")
    idx = np.arange(len(X))
    idx_train, idx_tmp = train_test_split(
        idx, test_size=0.30, stratify=y, random_state=RANDOM_STATE
    )
    idx_val, idx_test = train_test_split(
        idx_tmp, test_size=0.50, stratify=y[idx_tmp], random_state=RANDOM_STATE
    )
    X_train, X_val, X_test = X[idx_train], X[idx_val], X[idx_test]
    y_train, y_val, y_test = y[idx_train], y[idx_val], y[idx_test]
    print(f"   train={len(X_train)} val={len(X_val)} test={len(X_test)}")

    print("3) Fit StandardScaler + PCA on TRAIN only ...")
    scaler = StandardScaler().fit(X_train)
    Xs_train, Xs_val, Xs_test = (scaler.transform(a) for a in (X_train, X_val, X_test))

    pca = PCA(n_components=PCA_VARIANCE, random_state=RANDOM_STATE).fit(Xs_train)
    Xp_train, Xp_val, Xp_test = (pca.transform(a) for a in (Xs_train, Xs_val, Xs_test))
    print(f"   PCA components kept: {pca.n_components_} (variance {PCA_VARIANCE})")

    print("4) Saving artifacts ...")
    np.savez_compressed(
        OUT_DIR / "flowers_features.npz",
        # scaled HOG + color features
        X_train=Xs_train, X_val=Xs_val, X_test=Xs_test,
        # same features after PCA
        Xpca_train=Xp_train, Xpca_val=Xp_val, Xpca_test=Xp_test,
        y_train=y_train, y_val=y_val, y_test=y_test,
    )
    joblib.dump(scaler, OUT_DIR / "scaler.joblib")
    joblib.dump(pca, OUT_DIR / "pca.joblib")
    joblib.dump(le, OUT_DIR / "label_encoder.joblib")

    config = {
        "img_size": IMG_SIZE,
        "hist_bins": HIST_BINS,
        "random_state": RANDOM_STATE,
        "pca_variance": PCA_VARIANCE,
        "pca_components": int(pca.n_components_),
        "feature_size_before_pca": int(X.shape[1]),
        "classes": list(le.classes_),
        "split": {"train": len(X_train), "val": len(X_val), "test": len(X_test)},
    }
    (OUT_DIR / "config.json").write_text(json.dumps(config, indent=2))
    print("Done. Files saved in:", OUT_DIR.resolve())


if __name__ == "__main__":
    main()
