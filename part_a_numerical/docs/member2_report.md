# Part A — Medical Insurance Cost: Regression Models (Member 2)

**Scope:** Linear Regression and KNN Regressor (scikit-learn), KNN hyperparameter tuning, evaluation with MAE, RMSE and R², Predicted vs Actual plots, model comparison, saved models and the prediction function for the GUI.

**Files:** [`insurance_models.ipynb`](../insurance_models.ipynb) (all experiments, with saved outputs) and [`predict_insurance.py`](../predict_insurance.py) (prediction function for the GUI).

---

## 1. Project Objective

The aim is to predict the yearly medical insurance cost (`charges`, in US dollars) of a person from six personal attributes. The target is a continuous number, so this is a **supervised regression** problem. We train two models of different kinds: a parametric linear model and a non-parametric, distance-based model. We tune the second on a validation set, compare both on a held-out test set, and save them so the GUI can predict charges for new users.

## 2. Dataset Name and Source

* **Name:** Medical Cost Personal Datasets (`insurance.csv`)
* **Source:** Kaggle, [mirichoi0218/insurance](https://www.kaggle.com/datasets/mirichoi0218/insurance) (originally from *Machine Learning with R* by Brett Lantz)
* **Location in the project:** `part_a_numerical/data/insurance.csv` (the original file, unchanged)

## 3. Dataset Information

| Item | Value |
|---|---|
| Original samples | 1,338 rows × 7 columns |
| Missing values | 0 |
| Exact duplicate rows | 1 (removed) |
| Samples after cleaning | 1,337 |
| Target range | 1,121.87 $ to 63,770.43 $ (right-skewed, skewness ≈ 1.52) |

## 4. Input Features and Target

| Column | Type | Values |
|---|---|---|
| `age` | numerical | 18 to 64 |
| `sex` | categorical | female, male |
| `bmi` | numerical | 15.96 to 53.13 |
| `children` | numerical | 0 to 5 |
| `smoker` | categorical | no, yes |
| `region` | categorical | northeast, northwest, southeast, southwest |
| **`charges`** (target) | numerical | yearly medical cost in $ |

## 5. Existing Preprocessing (Member 1, reused unchanged)

The data preparation was done in `insurance_data_preparation.ipynb` and `preprocessing/preprocessing.py`. This part **reuses** it without changing it:

* **Cleaning** (`clean_data`): categorical text is normalised, impossible values are set to missing, and duplicates are dropped.
* **Split** (`split_data`): 70% / 15% / 15% with `random_state=42`. The splits are saved as `data/processed/train.csv`, `val.csv` and `test.csv`.
* **Preprocessor** (`build_preprocessor`, saved as `models/preprocessor.pkl`, **fitted on the training set only**):
  * `age`, `bmi`, `children`: `SimpleImputer(strategy="median")` then `StandardScaler`
  * `sex`, `smoker`, `region`: `SimpleImputer(strategy="most_frequent")` then `OneHotEncoder(drop="first", handle_unknown="ignore")`
* **The target `charges` is not scaled**, so MAE and RMSE are in dollars.

The modelling notebook loads the data with `load_processed_splits()`. It reads the three saved splits and only **transforms** them with the saved preprocessor. Nothing is fitted again, encoded twice or scaled twice, and no information from the validation or test sets reaches training.

## 6. Final Feature Dimensions

After preprocessing, each person is a vector of **8 features** in this order:

`age`, `bmi`, `children`, `sex_male`, `smoker_yes`, `region_northwest`, `region_southeast`, `region_southwest`

The reference categories, which are dropped by `drop="first"`, are `female`, `non-smoker` and `northeast`. All features are `float64` and contain no missing values. As a check that only the training set was used for scaling, the scaled training columns have mean 0 and standard deviation 1, while the validation and test columns have means between −0.19 and 0.13.

## 7. Training, Validation and Test Sizes

| Split | Rows | Share | Role |
|---|---|---|---|
| Train | 935 | 70% | fitting the models |
| Validation | 201 | 15% | KNN hyperparameter tuning and final model selection |
| Test | 201 | 15% | final evaluation only, after all decisions were fixed |

## 8. Linear Regression Methodology

`sklearn.linear_model.LinearRegression` with default settings is the **baseline**. It models the charges as

$$\hat{y} = b + \sum_{j=1}^{8} w_j x_j$$

and finds the coefficients $w_j$ and the intercept $b$ by ordinary least squares, minimising $\sum_i (y_i - \hat{y}_i)^2$ on the training set. It has no hyperparameters to tune.

**Learned parameters** (intercept = **9,174.94 $**, the predicted charge of a female non-smoker from the northeast with average age, BMI and number of children):

| Feature | Coefficient ($) | Interpretation |
|---|---|---|
| `smoker_yes` | +23,617.30 | smokers pay about 23.6k $ more than non-smokers, all else equal |
| `age` | +3,642.93 | per 1 std (14.05 years), i.e. **+259 $ per year** of age |
| `bmi` | +1,816.99 | per 1 std (5.98), i.e. **+304 $ per BMI point** |
| `region_southwest` | −1,303.02 | compared with northeast |
| `region_southeast` | −809.50 | compared with northeast |
| `region_northwest` | −687.96 | compared with northeast |
| `children` | +685.86 | per 1 std (1.20), i.e. **+573 $ per child** |
| `sex_male` | +132.62 | almost no effect |

Smoking is by far the most important feature, followed by age and BMI. This agrees with the correlations found in the EDA.

## 9. KNN Regression Methodology

`sklearn.neighbors.KNeighborsRegressor` predicts the charges of a person as the (weighted) average charges of the **K most similar training people**. "Similar" is measured by a distance in the 8-dimensional feature space. The model learns no parameters; fitting only stores the training set.

**Feature scaling is essential for KNN.** Without it, features with large numbers would dominate the distance: `age` spans about 46 units while `children` spans only 5. The `StandardScaler` in the existing preprocessor gives every numerical feature mean 0 and standard deviation 1, so each feature contributes on a comparable scale. Linear Regression does not need scaling to be correct, but KNN does.

## 10. Hyperparameters Tested

Every combination below (10 × 2 × 2 = **40 configurations**) was trained on the training set and scored on the validation set:

| Hyperparameter | Values tested |
|---|---|
| `n_neighbors` (K) | 1, 3, 5, 7, 9, 11, 15, 20, 25, 30 |
| `weights` | `uniform` (simple average), `distance` (weight = 1 / distance) |
| `metric` | `euclidean` $\sqrt{\sum_j (a_j-b_j)^2}$, `manhattan` $\sum_j \lvert a_j-b_j \rvert$ |

**Selection rule:** the lowest validation RMSE. All 40 results (validation MAE, RMSE and R², plus training RMSE) are saved in [`results/knn_tuning_results.csv`](../results/knn_tuning_results.csv).

![KNN tuning](../results/knn_tuning_plot.png)

## 11. Selected Hyperparameters

**`n_neighbors=11`, `weights="distance"`, `metric="manhattan"`**, with validation RMSE **6,962.08**.

Top 5 configurations by validation RMSE:

| K | weights | metric | Val MAE | Val RMSE | Val R² |
|---|---|---|---|---|---|
| **11** | **distance** | **manhattan** | **4,215.44** | **6,962.08** | **0.6613** |
| 9 | distance | manhattan | 4,240.06 | 7,027.90 | 0.6548 |
| 7 | distance | manhattan | 4,261.65 | 7,046.46 | 0.6530 |
| 15 | distance | manhattan | 4,302.11 | 7,069.94 | 0.6507 |
| 5 | uniform | manhattan | 4,343.38 | 7,095.36 | 0.6482 |

**Overfitting and underfitting:**

* **K = 1 overfits.** The model copies the single nearest training person. Its training RMSE is 0, but its validation RMSE is the worst of the small K values (8,031 with Euclidean and 9,014 with Manhattan).
* **Large K underfits.** At K = 30 many dissimilar people are averaged, so predictions shrink towards the mean and the validation RMSE rises again (up to 8,426).
* With `weights="distance"`, the training RMSE is 0 for every K, because each training point is its own neighbour at distance 0. The training error therefore cannot be used to choose K, and the validation set is required.
* Manhattan distance was better than Euclidean for every K ≥ 5. Euclidean was better only at K = 1 and K = 3. The distance-weighted Manhattan configurations around K = 7 to 15 were the most stable.

## 12. Evaluation Methodology

* The final KNN configuration and the deployment model were chosen **using only the validation set**.
* Both final models were then evaluated **once** on the same test set. The test results did not change any decision.
* Metrics (computed with `sklearn.metrics` on the actual predictions; the target is in original dollars):
  * **MAE** $= \frac{1}{n}\sum_i |y_i-\hat{y}_i|$: the average absolute error in $.
  * **RMSE** $= \sqrt{\frac{1}{n}\sum_i (y_i-\hat{y}_i)^2}$: in $, and penalises large errors more.
  * **R²** $= 1 - \frac{\sum_i (y_i-\hat{y}_i)^2}{\sum_i (y_i-\bar{y})^2}$: the share of variance explained (1 = perfect, 0 = no better than predicting the mean, and it can be negative).
* No classification metric (accuracy) is used, because the target is continuous.

## 13. Validation Results

| Model | Val MAE ($) | Val RMSE ($) | Val R² |
|---|---|---|---|
| Linear Regression | 4,568.99 | **6,675.34** | **0.6886** |
| KNN Regressor | **4,215.44** | 6,962.08 | 0.6613 |

**Selected deployment model: Linear Regression**, because its validation RMSE is lower. KNN has a lower validation MAE, but it makes some larger errors, and RMSE penalises those more.

## 14. Test Results

| Model | Test MAE ($) | Test RMSE ($) | Test R² |
|---|---|---|---|
| Linear Regression | **4,205.65** | **5,959.32** | **0.8004** |
| KNN Regressor | 4,544.60 | 7,844.03 | 0.6541 |

The full table, with hyperparameters, is in [`results/model_comparison.csv`](../results/model_comparison.csv). The Linear Regression test results are identical to the scikit-learn row of the bonus notebook (`results/bonus_scratch_vs_sklearn.csv`), which confirms that the same data and preprocessing were used.

## 15. Predicted vs Actual Plots (test set)

Each point is one test person, and the red dashed line marks a perfect prediction. Both plots use the same axis limits.

| Linear Regression | KNN Regressor |
|---|---|
| ![LR predicted vs actual](../results/linear_regression_predicted_vs_actual.png) | ![KNN predicted vs actual](../results/knn_predicted_vs_actual.png) |

* **Linear Regression:** non-smokers with low charges lie close to the line. The smokers form two clusters: those with high charges (35k to 47k $) are predicted reasonably well, while smokers with lower charges (about 17k to 25k $) are over-predicted. A few non-smokers with unusually high charges lie far below the line.
* **KNN:** it is accurate for typical low-charge people but clearly **under-predicts most high charges**. Most points above 35k $ actual fall well below the line.

## 16. Model Comparison

![Model comparison](../results/model_comparison.png)

| Question | Answer (from the results) |
|---|---|
| Lower MAE | Validation: KNN (4,215 vs 4,569). Test: Linear Regression (4,206 vs 4,545) |
| Lower RMSE | Linear Regression on both validation (6,675 vs 6,962) and test (5,959 vs 7,844) |
| Higher R² | Linear Regression on both validation (0.6886 vs 0.6613) and test (0.8004 vs 0.6541) |
| Better on validation (selection metric: RMSE) | Linear Regression |
| Better on test | Linear Regression, on all three metrics |

**Why the performance differs.** In this data, charges depend mostly on `smoker`, plus a steady increase with age and BMI. A linear model captures this with one large coefficient (+23,617 $ for `smoker_yes`). For KNN, `smoker_yes` is only one of 8 equally weighted distance dimensions: a smoker/non-smoker difference adds as much distance as one standard deviation of age. The notebook measures the effect on the test set:

| Test group | Rows | Smokers among KNN neighbours | RMSE Linear Regression | RMSE KNN |
|---|---|---|---|---|
| Smokers | 45 | 60.0% | 9,612 | 14,315 |
| Non-smokers | 156 | 2.2% | 4,371 | 4,491 |

The neighbours of a smoker include about 40% non-smokers, whose much lower charges pull the prediction down. This is why KNN has the lower MAE on validation (it is accurate for the many low-charge people) but the higher RMSE (it makes large errors on the expensive smokers).

**Why validation and test scores differ** (for example, Linear Regression R² is 0.69 on validation and 0.80 on test): each set has only 201 rows, and a handful of unusual high-charge people strongly affects RMSE and R². The test set was not used for any decision, so this is sampling variation, not leakage.

## 17. Strengths and Limitations

| | Linear Regression | KNN Regressor |
|---|---|---|
| Relationship | linear and additive only (no interactions unless engineered) | non-linear and local: can follow any shape, given enough data |
| Interpretability | high: one coefficient per feature, in $ | low: a prediction is "the average of 11 neighbours" |
| Feature scaling | not required for accuracy (only for comparing coefficients) | **essential**, because distances depend on feature scales |
| Overfitting risk | low (9 parameters for 935 rows), mainly underfitting | controlled by K: small K overfits, large K underfits |
| Training cost | one least-squares solve, very fast | none (only stores the 935 rows), so the model file is larger (~138 KB vs <1 KB) |
| Prediction cost | 8 multiplications | distance to all 935 training rows for every prediction |
| Weakness seen here | assumes the same smoker effect for everyone; can predict slightly negative charges (2 of 201 test rows) | equal feature weights hide the dominant `smoker` effect; poor on rare, expensive cases |

## 18. Final Conclusions

1. Both models were trained on the same splits and the same preprocessor, with no data leakage.
2. The best KNN configuration among 40 was **K = 11, distance weights, Manhattan distance** (validation RMSE 6,962.08).
3. **Linear Regression is the recommended model.** It has the lowest validation RMSE (6,675.34), and on the test set it reaches **MAE 4,205.65 $, RMSE 5,959.32 $, R² 0.8004**, better than KNN on every test metric (MAE 4,544.60 $, RMSE 7,844.03 $, R² 0.6541).
4. Neither model fully captures the interaction between smoking and BMI. Possible improvements are a `smoker × bmi` feature, a log-transformed target, or tree-based models.

## 19. Saved Model Information

| File | Content | Created by |
|---|---|---|
| `models/preprocessor.pkl` | fitted `ColumnTransformer` (8 output features) | Member 1 (reused, not overwritten) |
| `models/linear_regression.pkl` | fitted `LinearRegression` (`n_features_in_ = 8`) | Member 2 |
| `models/knn_regressor.pkl` | fitted `KNeighborsRegressor(n_neighbors=11, weights="distance", metric="manhattan")` | Member 2 |

Saved with `joblib`. After reloading, both models give **exactly the same** test predictions as before saving. Their input size matches the preprocessor output (8), and all predictions are finite. The models expect **preprocessed** input, so always apply `preprocessor.pkl` first, or use `predict_charges()`, which does this automatically.

**Environment used:** Python 3.14.4, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, Matplotlib 3.11.2, joblib 1.6.0. The saved preprocessor was created with scikit-learn 1.10.0, so the same scikit-learn version should be used to load the `.pkl` files. Other versions may show warnings or fail.

## 20. GUI Integration Instructions

`part_a_numerical/predict_insurance.py` is the only thing the GUI needs for Part A. It does not train or fit anything; it only loads the saved files.

1. Make `part_a_numerical` importable, then import the function. For a GUI script in `gui/`:
   ```python
   import os, sys
   sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "part_a_numerical"))
   from predict_insurance import predict_charges, MODEL_DISPLAY_NAMES, DEFAULT_MODEL
   ```
2. Input widgets:
   * `age`: whole number from 18 to 100
   * `bmi`: number from 10 to 70
   * `children`: whole number from 0 to 10
   * `sex`: female / male
   * `smoker`: no / yes
   * `region`: northeast / northwest / southeast / southwest
   * model choice: `MODEL_DISPLAY_NAMES` maps `"linear_regression"` to `"Linear Regression"` and `"knn_regressor"` to `"KNN Regressor"`
3. Convert text boxes to numbers before calling (`int(age_entry.get())`, `float(bmi_entry.get())`). Strings such as `"30"` are rejected on purpose.
4. Wrap the call in `try/except ValueError` and show the message to the user. Invalid values and unknown model names raise `ValueError` with a readable message.
5. Files are loaded once and cached, so repeated predictions are fast.
6. Note that the training data covers ages 18 to 64, BMI 15.96 to 53.13 and 0 to 5 children. Predictions outside these ranges are extrapolations.

## 21. Prediction Function Usage Example

```python
from predict_insurance import predict_charges

charges = predict_charges(age=45, sex="male", bmi=28.5, children=2,
                          smoker="no", region="northwest")        # default: Linear Regression
print(f"{charges:,.2f} $")                                          # 9,891.95 $

charges_knn = predict_charges(age=45, sex="male", bmi=28.5, children=2,
                              smoker="no", region="northwest",
                              model_name="knn_regressor")           # 9,216.97 $

try:
    predict_charges(age=10, sex="male", bmi=28.5, children=2, smoker="no", region="northwest")
except ValueError as error:
    print(error)                                                    # age must be between 18 and 100, got 10
```

From a terminal: `python predict_insurance.py` (run in `part_a_numerical/`) prints both predictions for this example.

## 22. Required Dependencies and Execution Instructions

```bash
pip install scikit-learn==1.10.0 numpy pandas matplotlib joblib nbconvert ipykernel
```

Run the notebook **from the `part_a_numerical` folder**, so that `preprocessing.preprocessing` and the relative `results/` and `models/` paths resolve:

* **VS Code / Jupyter:** open `part_a_numerical/insurance_models.ipynb`, select the Python kernel, then choose *Restart* and *Run All*.
* **Terminal:**
  ```bash
  cd part_a_numerical
  python -m jupyter nbconvert --to notebook --execute --inplace insurance_models.ipynb
  ```

Prerequisite: `models/preprocessor.pkl` and `data/processed/*.csv` must exist. They are produced by `insurance_data_preparation.ipynb` and are already in the repository. The notebook takes a few seconds to run and regenerates the 2 models, 2 CSV files and 4 plots listed below.

## 23. Member 2 Contribution Summary

| Task | Result |
|---|---|
| Linear Regression (scikit-learn) | trained, validated, coefficients interpreted, tested |
| KNN Regressor (scikit-learn) | 40 configurations tuned on validation; best K=11, distance, manhattan |
| Metrics | MAE, RMSE and R² on validation and test for both models |
| Plots | `knn_tuning_plot.png`, `linear_regression_predicted_vs_actual.png`, `knn_predicted_vs_actual.png`, `model_comparison.png` |
| Result tables | `knn_tuning_results.csv`, `model_comparison.csv` |
| Model comparison | Linear Regression selected (lowest validation RMSE) and best on all test metrics |
| Saved models | `linear_regression.pkl`, `knn_regressor.pkl`, verified after reload |
| GUI integration | `predict_insurance.py` with `predict_charges()`, input validation and both models |
| Report | this document |
