# EV Car Price Prediction in India Using Ridge Regression

**Author:** T. Bala Abinaya

## Project Overview

This machine learning project predicts the **price of an electric vehicle (EV) in India** using three vehicle specifications: **Range**, **Power**, and **Battery**. It trains a Ridge Regression model and evaluates predictions on separate training and testing sets.

## Objectives

- Explore EV pricing using vehicle specifications.
- Build a regression model to estimate EV prices.
- Measure prediction errors and model fit.
- Compare different Ridge regularization strengths (`alpha`).

## Technologies and Libraries

- **Python**: Programming language
- **Pandas**: Dataset loading, missing-value handling, and results tables
- **NumPy**: Numerical operations and RMSE calculation
- **scikit-learn**: Train-test split, feature scaling, Ridge Regression, and evaluation metrics

## Dataset

**Input file:** `ev_car_India_dataset (1).csv`

Required columns:

| Column | Purpose |
| --- | --- |
| `Range` | Input feature: EV driving range |
| `Power` | Input feature: EV power |
| `Battery` | Input feature: EV battery capacity |
| `Price` | Target: EV price |

> The original dataset was not provided with this README. Units, row counts, and actual model scores are therefore not stated. Check the CSV for exact units and data definitions.

## Workflow

1. Read the CSV file with Pandas.
2. Select `Range`, `Power`, and `Battery` as features (`X`) and `Price` as the target (`y`).
3. Replace missing feature values with column medians and missing target values with the target median.
4. Split the data into **80% training** and **20% testing** (`random_state=42`).
5. Fit `StandardScaler` on the training features, then transform training and testing features.
6. Train `Ridge(alpha=1.0)`.
7. Predict prices for both datasets.
8. Evaluate with **MAE**, **RMSE**, and **R²**.
9. Display actual versus predicted prices for test records.
10. Compare test MAE for `alpha` values `0.01`, `1`, `10`, `100`, and `1000`.

## Installation

Install Python and the required packages:

```bash
pip install pandas numpy scikit-learn
```

## How to Run

1. Download or prepare the CSV dataset with the required columns.
2. Place it in the project folder, alongside the Python script.
3. Save the script below as `ev_price_prediction.py`.
4. Run:

```bash
python ev_price_prediction.py
```

**Google Colab:** If you run in Colab, upload the CSV and use its Colab path, such as `/content/ev_car_India_dataset (1).csv`, instead of the local filename.

## Python Code

The code below follows the submitted project, with a local CSV path so it can run from the project folder.

```python
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load the dataset
df = pd.read_csv("ev_car_India_dataset (1).csv")
print(df.head())

# Select input features and target
X = df[['Range', 'Power', 'Battery']]
y = df['Price']

# Fill missing values
X = X.fillna(X.median())
y = y.fillna(y.median())

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Standardize input features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train Ridge Regression model
model = Ridge(alpha=1.0)
model.fit(X_train, y_train)

# Make predictions
train_prediction = model.predict(X_train)
test_prediction = model.predict(X_test)

# Evaluate training performance
print("\nTraining Performance")
print("MAE:", mean_absolute_error(y_train, train_prediction))
print("RMSE:", np.sqrt(mean_squared_error(y_train, train_prediction)))
print("R2 Score:", r2_score(y_train, train_prediction))

# Evaluate testing performance
print("\nTesting Performance")
print("MAE:", mean_absolute_error(y_test, test_prediction))
print("RMSE:", np.sqrt(mean_squared_error(y_test, test_prediction)))
print("R2 Score:", r2_score(y_test, test_prediction))

# Compare actual and predicted test prices
result = pd.DataFrame({
    'Actual Price': y_test.values,
    'Predicted Price': test_prediction
})
print("\nActual vs Predicted Prices:")
print(result.round(2))

# Compare different regularization strengths
for alpha in [0.01, 1, 10, 100, 1000]:
    model = Ridge(alpha=alpha)
    model.fit(X_train, y_train)
    prediction = model.predict(X_test)
    error = mean_absolute_error(y_test, prediction)
    print("Alpha:", alpha, "MAE:", round(error, 2))
```

## Code Explanation

- **`pd.read_csv()`** loads EV data into a DataFrame.
- **`X` and `y`** separate input specifications from the price to predict.
- **`fillna(...median())`** fills missing numerical values using the median of each selected column.
- **`train_test_split()`** reserves 20% of records for testing.
- **`StandardScaler()`** places features on comparable scales, using statistics learned from training data.
- **`Ridge(alpha=1.0)`** trains a linear regression model with L2 regularization to control coefficient size.
- **`predict()`** estimates prices for training and testing data.
- **`mean_absolute_error()`** measures average absolute prediction error; lower is better.
- **`mean_squared_error()` and `np.sqrt()`** calculate RMSE, which gives greater weight to large errors; lower is better.
- **`r2_score()`** measures how well predictions explain price variation; higher is generally better, with 1.0 representing perfect predictions.
- **The alpha loop** compares regularization strengths using test MAE.

## Expected Output Structure

Running the script prints:

1. The first five dataset rows.
2. Training MAE, RMSE, and R².
3. Testing MAE, RMSE, and R².
4. A table of actual and predicted test prices.
5. Test MAE for five `alpha` settings.

**Note:** Exact numerical outputs depend on the CSV dataset and cannot be calculated from the code alone.

## Advantages

- Simple and easy to understand.
- Uses multiple EV specifications for price prediction.
- Includes both training and testing evaluation.
- Standardizes input features before Ridge Regression.
- Demonstrates how regularization affects prediction error.

## Limitations and Possible Improvements

- Predictions depend on dataset quality and the available features.
- The model assumes an approximately linear relationship between features and price.
- The submitted code fills missing values **before** splitting; for more rigorous evaluation, learn imputation values from the training data only to avoid data leakage.
- Selecting the best `alpha` based on the test set can bias the final evaluation. Use cross-validation on the training set to tune `alpha`, and keep the test set for final evaluation.
- Future work could include more useful features, visualizations, and model comparisons.

## Conclusion

This project demonstrates an end-to-end machine learning workflow for predicting Indian EV prices with Ridge Regression. It covers data preparation, feature scaling, model training, evaluation, and comparison of regularization strengths.

---

**Developed by T. Bala Abinaya**
