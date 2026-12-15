# ML-Project-2026: Machine Learning Prediction System

A university Machine Learning team project (Faculty of Computers & Artificial Intelligence, Capital University).
It solves three supervised learning problems end to end, on three types of data, and wraps the saved
models in one Tkinter desktop GUI.

| Part | Task | Dataset | Models |
|---|---|---|---|
| A | Regression: predict yearly medical insurance charges | Medical Cost Personal Datasets | Linear Regression, KNN Regressor |
| B | Image classification (5 classes) + clustering | Flowers Recognition | Logistic Regression, KNN Classifier, K-Means |
| C | Text classification: spam vs ham | SMS Spam Collection | Logistic Regression, Linear SVM |
| GUI | One window with three tabs that loads the saved models | - | inference only, no retraining |

The full report is in [`docs/Final_Project_Report.pdf`](docs/Final_Project_Report.pdf) (editable version: [`docs/Final_Project_Report.docx`](docs/Final_Project_Report.docx)).

**Bonuses (all three):** Linear Regression from scratch with NumPy (Part A), soft voting and stacking ensembles
(Part B) and Arabic tweet sentiment classification (Part C). See [Bonus](#bonus).

## Quick start

```bat
git clone https://github.com/ShadyAbdo23/ML-PROJECT-2026.git
cd ML-PROJECT-2026
python -m pip install -r requirements.txt
python gui/main.py
```

Ready inputs for every GUI tab, with the expected result of each model, are in [`test_examples/`](test_examples/README.md).

## Objectives

1. Explore and clean real, raw datasets (missing values, duplicates, encoding, scaling).
2. Turn images (HOG + color histograms) and text (TF-IDF) into numerical features.
3. Split every dataset into training / validation / test sets (70% / 15% / 15%, `random_state=42`, stratified for classification).
4. Fit every scaler, encoder, PCA and vectorizer on the **training set only**.
5. Tune hyperparameters on the **validation set only**; use the test set once for the final evaluation.
6. Compare the models and explain the results.
7. Save the trained models and use them for predictions on new inputs in a GUI.

## Datasets

| Part | Dataset | Source | Size | In the repository? |
|---|---|---|---|---|
| A | Medical Cost Personal Datasets (`insurance.csv`) | [Kaggle: mirichoi0218/insurance](https://www.kaggle.com/datasets/mirichoi0218/insurance) | 1,338 rows (1,337 after removing 1 duplicate), 6 features + target | Yes: `part_a_numerical/data/insurance.csv` |
| B | Flowers Recognition | [Kaggle: alxmamaev/flowers-recognition](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition) | 4,317 images, 5 classes (daisy, dandelion, rose, sunflower, tulip) | No (about 240 MB). The extracted features are included. |
| C | SMS Spam Collection | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) | 5,572 messages (5,169 after removing 403 duplicates) | Yes: `part_c_text/data/SMSSpamCollection` |
| C (bonus) | ASTD: Arabic Sentiment Tweets Dataset | [GitHub: mahmoudnabil/ASTD](https://github.com/mahmoudnabil/ASTD) | 10,006 Egyptian tweets; POS vs NEG used: 2,483 (2,462 after cleaning) | Yes: `part_c_text/data/arabic/ASTD_Tweets.txt` |

**Flower images (only needed to re-run the feature extraction):** download the Kaggle dataset and place the five
class folders in `part_b_images/preprocessing/flowers/` (see [`part_b_images/data/README.md`](part_b_images/data/README.md)).
The saved features, scaler, PCA and label encoder are already in `part_b_images/preprocessing/artifacts/flowers/`,
so the Part B models notebook and the GUI work **without** downloading the images.

## Project structure

```text
ML-PROJECT-2026/
├── part_a_numerical/
│   ├── data/insurance.csv, data/processed/{train,val,test}.csv
│   ├── preprocessing/preprocessing.py        cleaning, split, imputation + one-hot + scaling pipeline
│   ├── insurance_data_preparation.ipynb      EDA, cleaning, split, fit the preprocessor
│   ├── insurance_models.ipynb                Linear Regression, KNN Regressor (tuning, evaluation)
│   ├── bonus_linear_regression_from_scratch.ipynb   NumPy gradient descent vs scikit-learn
│   ├── predict_insurance.py                  prediction function used by the GUI
│   ├── models/                               preprocessor.pkl, linear_regression.pkl, knn_regressor.pkl
│   ├── results/                              plots and CSV results
│   └── docs/member2_report.md
├── part_b_images/
│   ├── preprocessing/flowers_data_prep.py    resize, normalize, HOG + HSV histogram, split, scaler, PCA
│   ├── preprocessing/artifacts/flowers/      features (.npz), scaler, PCA, label encoder, plots
│   ├── flowers_models.ipynb                  Logistic Regression, KNN, K-Means (tuning, evaluation)
│   ├── bonus_ensemble.ipynb                  bonus: soft voting and stacking vs the base models
│   ├── predict_flower.py                     prediction function used by the GUI
│   ├── models/                               3 saved models + flowers_models_info.json
│   └── results/                              tuning results, confusion matrices, cluster mapping
├── part_c_text/
│   ├── data/SMSSpamCollection, data/arabic/ASTD_Tweets.txt
│   ├── preprocessing/preprocessing.py        text cleaning function
│   ├── preprocessing/arabic_preprocessing.py Arabic cleaning: normalization, diacritics, negation-aware stopwords
│   ├── SMS_Spam_Classification.ipynb         EDA, cleaning, TF-IDF, Logistic Regression, Linear SVM
│   ├── bonus_arabic_sentiment.ipynb          bonus: Arabic tweet sentiment (Logistic Regression, Linear SVM)
│   ├── predict_sms.py                        prediction function used by the GUI
│   ├── models/sms_spam_model.pkl             Linear SVM + fitted TF-IDF vectorizer
│   ├── models/arabic_sentiment_model.pkl     bonus: Linear SVM + character n-gram TF-IDF
│   └── results/                              plots and model_comparison.csv (validation + test)
├── gui/
│   ├── main.py                               main window with three tabs
│   ├── insurance_tab.py, flowers_tab.py, sms_tab.py
├── docs/
│   ├── Final_Project_Report.pdf / .docx
│   └── screenshots/                          screenshots of the running GUI
├── test_examples/                            ready inputs and expected results for the GUI demo
├── requirements.txt
└── README.md
```

## Requirements

* **Python 3.14** (tested with Python 3.14.4 on Windows 11).
* **Tkinter** for the GUI. It is part of the standard Windows Python installer (keep the "tcl/tk and IDLE" option checked); it is not installed with pip.
* The libraries in `requirements.txt`. The saved models were created with **scikit-learn 1.10.0**; use exactly this version, otherwise the model files may not load.
* **Internet once** for Part C: `part_c_text/preprocessing/preprocessing.py` downloads the NLTK English stopword list the first time it runs (it is then cached on the computer).

## Installation (Windows)

Open a terminal (Command Prompt or the VS Code terminal) in the project folder:

```bat
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Or, without a virtual environment:

```bat
python -m pip install -r requirements.txt
```

## Running the GUI

From the project root:

```bat
python gui/main.py
```

(With the virtual environment: `.venv\Scripts\python.exe gui/main.py`.)

The window has three tabs:

* **Insurance Prediction**: enter age, sex, BMI, children, smoker and region, choose Linear Regression (default) or KNN Regressor, and press *Predict Insurance Cost*.
* **Flower Classification**: press *Upload Image* (JPG, JPEG, PNG or BMP), choose Logistic Regression (default), KNN Classifier or K-Means, and press *Predict Flower*.
* **SMS Spam Detection**: type a message and press *Predict Message*. The result is shown as **SPAM** (red) or **HAM — Not Spam** (green).

The GUI only loads the saved files. It never trains a model or fits a scaler, PCA, TF-IDF vectorizer or label encoder.

**Test examples:** ready inputs for every tab (insurance cases, 11 new flower images, spam/ham messages, error cases)
with the expected result of each model are in [`test_examples/`](test_examples/README.md).

## Running the notebooks

Open a notebook in VS Code (with the Python and Jupyter extensions), choose the Python interpreter where the
requirements are installed as the kernel, and use **Run All**. Every notebook uses paths relative to its own folder,
so it must run with its own folder as the working directory (the VS Code default).

| Order | File | Notes |
|---|---|---|
| A1 | `part_a_numerical/insurance_data_preparation.ipynb` | writes the splits and `models/preprocessor.pkl` |
| A2 | `part_a_numerical/insurance_models.ipynb` | trains, tunes, evaluates and saves both regression models |
| A3 | `part_a_numerical/bonus_linear_regression_from_scratch.ipynb` | bonus |
| B1 | `part_b_images/preprocessing/flowers_data_prep.py` | optional, needs the images: run `python flowers_data_prep.py` inside `part_b_images/preprocessing/` |
| B2 | `part_b_images/flowers_models.ipynb` | uses the saved features; about 30 seconds |
| B3 | `part_b_images/bonus_ensemble.ipynb` | bonus; about 15 seconds |
| C1 | `part_c_text/SMS_Spam_Classification.ipynb` | needs internet the first time (NLTK stopwords) |
| C2 | `part_c_text/bonus_arabic_sentiment.ipynb` | bonus; needs NLTK stopwords (same as C1) |

All notebooks above (A1, A2, A3, B2, B3, C1, C2) were executed from top to bottom with the versions in `requirements.txt`
and reproduced the saved results.

## Saved models

| File | Content | Used by |
|---|---|---|
| `part_a_numerical/models/preprocessor.pkl` | `ColumnTransformer`: median imputer + `StandardScaler` (age, bmi, children), most-frequent imputer + `OneHotEncoder(drop="first")` (sex, smoker, region); fitted on train | Part A |
| `part_a_numerical/models/linear_regression.pkl` | `LinearRegression` (default model, lowest validation RMSE) | GUI |
| `part_a_numerical/models/knn_regressor.pkl` | `KNeighborsRegressor(n_neighbors=11, weights="distance", metric="manhattan")` | GUI |
| `part_b_images/preprocessing/artifacts/flowers/scaler.joblib`, `pca.joblib`, `label_encoder.joblib` | `StandardScaler` (1,812 features), `PCA` (95% variance, 498 components), `LabelEncoder` (5 classes); fitted on train | Part B |
| `part_b_images/models/flowers_logistic_regression.joblib` | `LogisticRegression(C=0.001)` on the 1,812 scaled features (default model, best validation accuracy) | GUI |
| `part_b_images/models/flowers_knn.joblib` | `KNeighborsClassifier(n_neighbors=7, weights="distance", metric="cosine")` on the 1,812 scaled features | GUI |
| `part_b_images/models/flowers_kmeans.joblib` | `KMeans(n_clusters=5)` on the PCA features + cluster-to-label mapping | GUI |
| `part_c_text/models/sms_spam_model.pkl` | dict with the `LinearSVC(C=10)` model and the `TfidfVectorizer(max_features=5000)` fitted on train | GUI |

Only the Linear SVM was saved for Part C (it had the best validation spam F1-score), so the SMS tab has no model choice.

## Evaluation summary (test sets)

All numbers below were recomputed from the saved models and the saved test data.

**Part A: Regression (201 test rows; MAE and RMSE in US dollars)**

| Model | Val RMSE | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|
| Linear Regression (selected) | 6,675.34 | 4,205.65 | 5,959.32 | 0.8004 |
| KNN Regressor (K=11, distance, manhattan) | 6,962.08 | 4,544.60 | 7,844.03 | 0.6541 |

**Part B: Images (648 test images, 5 classes)**

| Model | Val accuracy | Test accuracy | Test macro F1 |
|---|---|---|---|
| Logistic Regression (C=0.001, selected) | 0.4599 | 0.4923 | 0.4804 |
| KNN (k=7, distance, cosine) | 0.4444 | 0.4645 | 0.4457 |
| K-Means (5 clusters, mapped to labels) | 0.2932 | 0.2886 | 0.2410 |

K-Means silhouette score: 0.0138 (train) and 0.0140 (test).

**Part C: Text (776 test messages, 98 spam)**

| Model | Val spam F1 | Test accuracy | Test spam precision | Test spam recall | Test spam F1 |
|---|---|---|---|---|---|
| Logistic Regression (C=1000, balanced) | 0.9271 | 0.9820 | 0.9286 | 0.9286 | 0.9286 |
| Linear SVM (C=10, selected) | 0.9305 | 0.9832 | 0.9570 | 0.9082 | 0.9319 |

## Bonus

All three bonuses are implemented (details in Chapter 5 of the report).

**1. Linear Regression from scratch** (`part_a_numerical/bonus_linear_regression_from_scratch.ipynb`): batch gradient
descent written with NumPy only, learning rate tuned on the validation set (0.5, 229 iterations). It learns the same
coefficients as scikit-learn (largest difference 0.04) and reaches the same test results (MAE 4,205.65, RMSE 5,959.32, R² 0.8004).

**2. Ensemble methods** (`part_b_images/bonus_ensemble.ipynb`): Logistic Regression and KNN from Part B combined with
**soft voting** (weight tuned on validation) and **stacking** (5-fold out-of-fold probabilities + Logistic Regression
meta-model), compared on the same 648 test images:

| Model | Val accuracy | Test accuracy | Test macro F1 |
|---|---|---|---|
| Logistic Regression | 0.4599 | 0.4923 | 0.4804 |
| KNN | 0.4444 | 0.4645 | 0.4457 |
| Soft Voting (equal weights) | 0.4923 | 0.5108 | 0.4918 |
| Stacking (meta C=10) | 0.4938 | 0.5108 | 0.5026 |

The two models disagree on 55.6% of the validation images, so combining them helps (+1.9 points); the gain is limited
because both use the same hand-crafted features.

**3. Arabic text classification** (`part_c_text/bonus_arabic_sentiment.ipynb`): positive vs negative sentiment of
Egyptian tweets (ASTD). Arabic preprocessing: diacritics and tatweel removal, letter normalization (أ/إ/آ → ا, ى → ي,
ة → ه), elongation reduction, hashtag splitting, NLTK + Egyptian stopwords **keeping negation words** (لا، مش، ما، لم).
Features: character 2–5-gram TF-IDF (25,980 features, chosen on validation against words, bigrams and ISRI stems).

| Model | Val macro F1 | Test accuracy | Test macro F1 |
|---|---|---|---|
| Logistic Regression (C=1, balanced) | 0.7741 | 0.7811 | 0.7549 |
| Linear SVM (C=0.1, balanced, selected) | 0.7813 | 0.7838 | 0.7574 |

## Known limitations

* **Linear Regression can predict negative charges** for some young, low-BMI non-smokers (2 of the 201 test rows). The GUI shows the value and explains this limitation instead of hiding it.
* **Image accuracy is about 49%.** HOG and color histograms on 64×64 images cannot separate flowers with similar colors and shapes well (daisy/dandelion/sunflower, rose/tulip). K-Means never predicts *rose* because no cluster is mapped to it.
* **SMS cleaning removes numbers**, which also removes useful spam signals such as prices and short codes.
* The GUI accepts inputs outside the training range (for example age 70) but shows a warning that the prediction is an extrapolation.

## Team contributions

| Member | Name | Student ID | GitHub account | Work |
|---|---|---|---|---|
| 1 | شادي عبده محمد | 212400515 | ShadyAbdo23 | Part A data preparation (EDA, cleaning, split, preprocessing pipeline); bonuses: Linear Regression from scratch, ensemble methods, Arabic sentiment; GUI test examples |
| 2 | زياد محمد محمد الراوي | 212400451 | Ziad-Elrawy-16 | Part A models: Linear Regression, KNN Regressor, tuning, evaluation, `predict_insurance.py` |
| 3 | مصطفي محمود مصطفي | 212400798 | – | Part B data preparation: `flowers_data_prep.py` (HOG + color features, split, scaler, PCA) |
| 4 | علي محمد عبد السلام | 212400617 | Ali-Mohamed-Abdelsalam | Part B models: Logistic Regression, KNN, K-Means, evaluation |
| 5 | زياد عمرو جمال | 212400446 | zz(06) | Part C: SMS data cleaning, TF-IDF, Logistic Regression, Linear SVM, evaluation |
| 6 | خالد احمد حمدي | 212400404 | – | GUI and integration, prediction helpers, requirements, README, report |
