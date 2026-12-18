import pandas as pd
import numpy as np

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("data/processed/cleaned_houses.csv")

X = df[["area", "bhk", "property_type", "location_clean"]]
y = df["price"]

groups = pd.util.hash_pandas_object(X, index=False)

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(splitter.split(X, y, groups=groups))

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

def create_preprocessor():
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), ["area", "bhk"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         ["property_type", "location_clean"])
    ])

models = {
    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=1
    ),
    "Original Extra Trees": ExtraTreesRegressor(
        n_estimators=200,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=1
    ),
    "Tuned Extra Trees": ExtraTreesRegressor(
        n_estimators=100,
        max_depth=20,
        min_samples_leaf=4,
        max_features=1.0,
        random_state=42,
        n_jobs=1
    )
}

results = []

print("\nMODEL COMPARISON")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

for name, algorithm in models.items():
    pipeline = Pipeline([
        ("preprocessor", create_preprocessor()),
        ("regressor", algorithm)
    ])

    model = TransformedTargetRegressor(
        regressor=pipeline,
        func=np.log1p,
        inverse_func=np.expm1
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    results.append({
        "Model": name,
        "MAE": round(mean_absolute_error(y_test, predictions), 3),
        "RMSE": round(np.sqrt(mean_squared_error(y_test, predictions)), 3),
        "R2": round(r2_score(y_test, predictions), 3)
    })

results_df = pd.DataFrame(results)

print("\nFINAL COMPARISON")
print(results_df.to_string(index=False))

print("\nBEST MODEL BASED ON HOLDOUT MAE")
print(results_df.loc[results_df["MAE"].idxmin()].to_string())
