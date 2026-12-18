import pandas as pd
import numpy as np

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load data
df = pd.read_csv("data/processed/cleaned_houses.csv")

X = df[["area", "bhk", "property_type", "location_clean"]]
y = df["price"]

# Duplicate-aware split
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

# Random Forest
base_model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ))
])

# Log-transformed model
model = TransformedTargetRegressor(
    regressor=base_model,
    func=np.log1p,
    inverse_func=np.expm1
)

# Train and predict
model.fit(X_train, y_train)
predictions = model.predict(X_test)

# Build results
results = X_test.copy()
results["actual_price"] = y_test
results["predicted_price"] = predictions
results["absolute_error"] = abs(
    results["actual_price"] - results["predicted_price"]
)

# Evaluate each property category
summary = results.groupby("property_type").agg(
    records=("actual_price", "size"),
    MAE=("absolute_error", "mean"),
    RMSE=("absolute_error", lambda x: np.sqrt(np.mean(x ** 2))),
    average_actual_price=("actual_price", "mean")
).round(2)

print("\nLOG MODEL PERFORMANCE BY PROPERTY TYPE")
print(summary.sort_values("MAE", ascending=False).to_string())

