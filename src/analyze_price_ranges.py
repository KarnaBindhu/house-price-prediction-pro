import pandas as pd
import numpy as np

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error

df = pd.read_csv("data/processed/cleaned_houses.csv")

X = df[["area", "bhk", "property_type", "location_clean"]]
y = df["price"]

groups = pd.util.hash_pandas_object(X, index=False)

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=groups)
)

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), ["area", "bhk"]),
    ("cat", OneHotEncoder(handle_unknown="ignore"),
     ["property_type", "location_clean"])
])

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

results = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": predictions
})

results["Absolute Error"] = abs(
    results["Actual Price"] - results["Predicted Price"]
)

results["Price Range"] = pd.cut(
    results["Actual Price"],
    bins=[0, 50, 100, 200, 500, float("inf")],
    labels=["0-50", "50-100", "100-200", "200-500", "Above 500"]
)

summary = results.groupby(
    "Price Range",
    observed=False
).agg(
    Records=("Absolute Error", "size"),
    MAE=("Absolute Error", "mean"),
    Average_Actual_Price=("Actual Price", "mean")
).round(2)

print("\nMODEL PERFORMANCE BY PRICE RANGE")
print(summary)

print("\nOVERALL MAE:", round(
    mean_absolute_error(y_test, predictions), 3
))
