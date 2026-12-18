import pandas as pd
import numpy as np

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error

# Load data
df = pd.read_csv("data/processed/cleaned_houses.csv")

X = df[["area", "bhk", "property_type", "location_clean"]]
y = df["price"]

# Same duplicate-aware split
groups = pd.util.hash_pandas_object(X, index=False)

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

# Preprocessing
preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), ["area", "bhk"]),
    ("cat", OneHotEncoder(handle_unknown="ignore"),
     ["property_type", "location_clean"])
])

# Original Extra Trees model
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", ExtraTreesRegressor(
        n_estimators=200,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=1
    ))
])

model = TransformedTargetRegressor(
    regressor=pipeline,
    func=np.log1p,
    inverse_func=np.expm1
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

# Build error analysis table
results = df.iloc[test_idx][
    ["area", "bhk", "property_type", "location_clean"]
].copy()

results["Actual Price"] = y_test.values
results["Predicted Price"] = predictions
results["Absolute Error"] = np.abs(
    results["Actual Price"] - results["Predicted Price"]
)

# Category-wise performance
print("\nERROR ANALYSIS BY PROPERTY TYPE")

category_results = results.groupby("property_type").agg(
    Records=("Absolute Error", "size"),
    MAE=("Absolute Error", "mean"),
    Average_Actual_Price=("Actual Price", "mean")
).round(2)

print(category_results)

# Largest prediction errors
print("\nTOP 15 LARGEST PREDICTION ERRORS")

print(
    results.sort_values(
        "Absolute Error",
        ascending=False
    ).head(15).to_string(index=False)
)

# Overall performance
print("\nOVERALL MAE:")
print(round(mean_absolute_error(y_test, predictions), 3))
