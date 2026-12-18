import pandas as pd
import numpy as np

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("data/processed/cleaned_houses.csv")

X = df[["area", "bhk", "property_type", "location_clean"]]
y = df["price"]

# Group identical feature combinations
groups = pd.util.hash_pandas_object(X, index=False)

# Create duplicate-aware split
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

# Random Forest pipeline
base_model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ))
])

# Model 1: Original target
original_model = base_model

# Model 2: Log-transformed target
log_model = TransformedTargetRegressor(
    regressor=base_model,
    func=np.log1p,
    inverse_func=np.expm1
)

# Train both models
original_model.fit(X_train, y_train)
log_model.fit(X_train, y_train)

# Predictions
original_predictions = original_model.predict(X_test)
log_predictions = log_model.predict(X_test)

# Evaluation
def evaluate(name, actual, predicted):
    print(f"\n{name}")
    print("MAE:", round(mean_absolute_error(actual, predicted), 3))
    print("RMSE:", round(mean_squared_error(actual, predicted) ** 0.5, 3))
    print("R2:", round(r2_score(actual, predicted), 3))

print("\nORIGINAL VS LOG-TRANSFORMED RANDOM FOREST")

evaluate("ORIGINAL MODEL", y_test, original_predictions)
evaluate("LOG-TRANSFORMED MODEL", y_test, log_predictions)
