import pandas as pd
import numpy as np

from sklearn.model_selection import GroupShuffleSplit
from sklearn.dummy import DummyRegressor
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Load dataset
df = pd.read_csv("data/processed/cleaned_houses.csv")

features = ["area", "bhk", "property_type", "location_clean"]

X = df[features]
y = df["price"]

# Duplicate-aware split
groups = pd.util.hash_pandas_object(X, index=False)

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(splitter.split(X, y, groups))

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]


# Baseline model
baseline = DummyRegressor(strategy="median")
baseline.fit(X_train, y_train)

baseline_predictions = baseline.predict(X_test)


# Extra Trees preprocessing
preprocessor = ColumnTransformer([
    (
        "num",
        SimpleImputer(strategy="median"),
        ["area", "bhk"]
    ),
    (
        "cat",
        Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]),
        ["property_type", "location_clean"]
    )
])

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

model = TransformedTargetRegressor(
    regressor=pipeline,
    func=np.log1p,
    inverse_func=np.expm1
)

model.fit(X_train, y_train)

model_predictions = model.predict(X_test)


# Evaluation
def evaluate(name, actual, predicted):

    return {
        "Model": name,
        "MAE": round(mean_absolute_error(actual, predicted), 3),
        "RMSE": round(
            np.sqrt(mean_squared_error(actual, predicted)), 3
        ),
        "R2": round(r2_score(actual, predicted), 3)
    }


results = pd.DataFrame([
    evaluate("Median Baseline", y_test, baseline_predictions),
    evaluate("Extra Trees", y_test, model_predictions)
])

print("\nBASELINE VS MACHINE LEARNING MODEL")
print(results.to_string(index=False))

print("\nBaseline prediction:", round(baseline_predictions[0], 3))
