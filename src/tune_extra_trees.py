import pandas as pd
import numpy as np

from sklearn.model_selection import GroupShuffleSplit, RandomizedSearchCV
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import ExtraTreesRegressor

# Load data
df = pd.read_csv("data/processed/cleaned_houses.csv")

X = df[["area", "bhk", "property_type", "location_clean"]]
y = df["price"]

# Duplicate-aware holdout split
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
    ("num", SimpleImputer(strategy="median"),
     ["area", "bhk"]),
    ("cat", OneHotEncoder(handle_unknown="ignore"),
     ["property_type", "location_clean"])
])

# Pipeline
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", ExtraTreesRegressor(
        random_state=42,
        n_jobs=1
    ))
])

model = TransformedTargetRegressor(
    regressor=pipeline,
    func=np.log1p,
    inverse_func=np.expm1
)

# Hyperparameter combinations
parameters = {
    "regressor__regressor__n_estimators": [100, 200],
    "regressor__regressor__max_depth": [None, 20],
    "regressor__regressor__min_samples_leaf": [2, 4],
    "regressor__regressor__max_features": [0.7, 1.0]
}

# Search using group-aware cross-validation
cv = GroupShuffleSplit(
    n_splits=2,
    test_size=0.2,
    random_state=123
)

search = RandomizedSearchCV(
    estimator=model,
    param_distributions=parameters,
    n_iter=4,
    scoring="neg_mean_absolute_error",
    cv=cv,
    random_state=42,
    n_jobs=1,
    verbose=2
)

search.fit(X_train, y_train, groups=groups.iloc[train_idx])

print("\nBEST HYPERPARAMETERS")
print(search.best_params_)

print("\nBEST CROSS-VALIDATION MAE")
print(round(-search.best_score_, 3))

print("\nFINAL HOLDOUT MAE")
print(round(
    np.mean(np.abs(y_test - search.best_estimator_.predict(X_test))),
    3
))
