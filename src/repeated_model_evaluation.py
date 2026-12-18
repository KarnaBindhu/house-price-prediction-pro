import pandas as pd
import numpy as np

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("data/processed/cleaned_houses.csv")

X = df[["area", "bhk", "property_type", "location_clean"]]
y = df["price"]

# Group identical feature combinations
groups = pd.util.hash_pandas_object(X, index=False)

# Five different duplicate-aware splits
splitter = GroupShuffleSplit(
    n_splits=5,
    test_size=0.2,
    random_state=42
)

results = []

for fold, (train_idx, test_idx) in enumerate(
    splitter.split(X, y, groups=groups), start=1
):

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    for name, algorithm in {
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=200,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
    }.items():

        preprocessor = ColumnTransformer([
            ("num", SimpleImputer(strategy="median"),
             ["area", "bhk"]),
            ("cat", OneHotEncoder(handle_unknown="ignore"),
             ["property_type", "location_clean"])
        ])

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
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
            "Fold": fold,
            "Model": name,
            "MAE": mean_absolute_error(y_test, predictions),
            "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
            "R2": r2_score(y_test, predictions)
        })

# Display individual fold results
results_df = pd.DataFrame(results)

print("\nRESULTS FOR EACH FOLD")
print(results_df.round(3).to_string(index=False))

# Display average performance
print("\nAVERAGE PERFORMANCE ACROSS FIVE SPLITS")

summary = results_df.groupby("Model").agg(
    MAE_mean=("MAE", "mean"),
    MAE_std=("MAE", "std"),
    RMSE_mean=("RMSE", "mean"),
    RMSE_std=("RMSE", "std"),
    R2_mean=("R2", "mean"),
    R2_std=("R2", "std")
)

print(summary.round(3).to_string())
