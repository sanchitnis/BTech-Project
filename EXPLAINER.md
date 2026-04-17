# Codebase Explainer: Rice Crop Production Prediction

## What this Codebase Does
This codebase is focused on predicting rice crop production (or yield) in India, particularly at the district level (e.g., Anantapur, Ambala). It establishes a machine learning pipeline to estimate rice yield using a variety of input features, including:
- **Historical Agricultural Data:** Past year's area and production (features X1, X2).
- **Environmental Data:** Rainfall data for the current and previous years (features X3, X4).
- **Soil Data:** Quantity of phosphorus in the soil.
- **Satellite/Remote Sensing Data:** Processed features from Google Earth/Landsat (e.g., B1, B2, B10 mean values) referenced in the `Satellite` directory.

The main goal is to explore which combination of these features and which regression algorithms provide the most accurate predictions of the crop yield.

## How it Works
The workflow is divided across several Jupyter Notebooks, such as `Baseline.ipynb`, `Baseline 2.ipynb`, and notebooks in the `Satellite` folder:

1. **Data Loading & Preparation:**
   - Loads raw CSVs (e.g., `rice_Xy.csv`, `ricep.csv`, `Ricex_prepared.csv`).
   - Cleans data by dropping nulls (`np.isfinite`) and aligns district names and seasons.
   - Calculates target variable: `Value = Production / Area`.

2. **Feature Engineering:**
   - Constructs lagging features (e.g., last year's production and area).
   - Incorporates weather data by merging historical rainfall records.
   - Normalizes numerical features using Z-score normalization to improve model performance.

3. **Modeling & Evaluation:**
   - Splits data into training and testing sets (80/20 split).
   - Trains multiple regression models from `scikit-learn`:
     - **Linear Models:** `LinearRegression`, `RidgeCV`, `LassoCV`
     - **Non-Linear Models:** Support Vector Regression (`SVR`) with RBF and Polynomial kernels.
   - Evaluates performance using Root Mean Squared Error (RMSE) and performs 5-fold cross-validation to get an average robust RMSE.
   - Iteratively adds/removes features (like phosphorus or rainfall) to assess their impact on the RMSE.

## Versioning and Code Issues Identified

There are several warnings and version-related issues present in the notebooks due to the usage of older library conventions (e.g., Pandas and Scikit-Learn in a Python 3.6 environment):

1. **Deprecated Pandas Methods:**
   - The code frequently uses `y_test.as_matrix()`. The `as_matrix()` method was deprecated in Pandas 0.23.0 and completely removed in Pandas 1.0.0.
   - *Fix:* Replace `as_matrix()` with `.to_numpy()` or `.values`.

2. **SettingWithCopyWarning (Pandas):**
   - Occurs when adding z-score features: `X[col_zscore] = ...`
   - This happens because `X` is a slice of another DataFrame.
   - *Fix:* Explicitly create a copy using `X = X.copy()` before modifying, or use `.loc` to avoid chained indexing.

3. **DataConversionWarning (Scikit-Learn):**
   - Scikit-Learn warns: `A column-vector y was passed when a 1d array was expected. Please change the shape of y to (n_samples, ), for example using ravel().`
   - *Fix:* Ensure the target variable is a 1D array by calling `.values.ravel()` before passing it to `fit()` (e.g., `reg.fit(X, y.values.ravel())`).

4. **LAPACK / SciPy RuntimeWarning:**
   - Warning encountered: `internal gelsd driver lwork query error, required iwork dimension not returned. This is likely the result of LAPACK bug 0038...`
   - This points to an underlying issue with the linear algebra libraries (LAPACK) linked to SciPy/NumPy in the environment where this notebook was run.
   - *Fix:* Updating to a newer version of SciPy, NumPy, and OpenBLAS/MKL would resolve this environment-specific error.