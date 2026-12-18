import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np


# 1. Load dataset
df = pd.read_csv("data/processed/cleaned_houses.csv")

features = ["area", "bhk", "property_type", "location_clean"]
target = "price"

X = df[features]
y = df[target]


# 2. Create duplicate-aware train-test split
groups = pd.util.hash_pandas_object(X, index=False)

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

X_train = X.iloc[train_idx].copy()
X_test = X.iloc[test_idx].copy()

y_train = y.iloc[train_idx].copy()
y_test = y.iloc[test_idx].copy()


# 3. Define model
numeric_features = ["area", "bhk"]

categorical_features = [
    "property_type",
    "location_clean"
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            SimpleImputer(strategy="median"),
            numeric_features
        ),
        (
            "cat",
            Pipeline([
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent")
                ),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore")
                )
            ]),
            categorical_features
        )
    ]
)


def create_model():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        (
            "regressor",
            ExtraTreesRegressor(
                n_estimators=200,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
        )
    ])

    return TransformedTargetRegressor(
        regressor=pipeline,
        func=np.log1p,
        inverse_func=np.expm1
    )


# 4. Model A: Original training data
model_original = create_model()

model_original.fit(X_train, y_train)

pred_original = model_original.predict(X_test)


# 5. Model B: Remove exact duplicates from training data
train_data = X_train.copy()
train_data[target] = y_train

deduplicated_train = train_data.drop_duplicates()

X_train_dedup = deduplicated_train[features]
y_train_dedup = deduplicated_train[target]

model_dedup = create_model()

model_dedup.fit(X_train_dedup, y_train_dedup)

pred_dedup = model_dedup.predict(X_test)


# 6. Evaluation function
def evaluate(name, actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    return {
        "Model": name,
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "R2": round(r2, 3)
    }


# 7. Display results
print("\nDUPLICATE REMOVAL EXPERIMENT")

print("Total records:", len(df))
print("Training records before:", len(X_train))
print("Training records after:", len(X_train_dedup))
print("Training duplicates removed:", len(X_train) - len(X_train_dedup))
print("Testing records:", len(X_test))

results = pd.DataFrame([
    evaluate("Original Extra Trees", y_test, pred_original),
    evaluate("Deduplicated Extra Trees", y_test, pred_dedup)
])

print("\nMODEL COMPARISON")
print(results.to_string(index=False))

print("\nEXPERIMENT COMPLETE")
