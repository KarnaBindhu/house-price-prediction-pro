import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Step 1: Load cleaned dataset
df = pd.read_csv("data/processed/cleaned_houses.csv")

# Step 2: Select features and target
X = df[
    ["area", "bhk", "property_type", "location_clean"]
]

y = df["price"]

# Step 3: Create groups using identical feature combinations
groups = pd.util.hash_pandas_object(X, index=False)

# Step 4: Split data without separating identical feature groups
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_indices]
X_test = X.iloc[test_indices]

y_train = y.iloc[train_indices]
y_test = y.iloc[test_indices]

# Step 5: Define feature types
numerical_features = ["area", "bhk"]

categorical_features = [
    "property_type",
    "location_clean"
]

# Step 6: Create preprocessing pipeline
numerical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# Step 7: Create Random Forest model
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            min_samples_leaf=2,
            n_jobs=-1
        ))
    ]
)

# Step 8: Train model using new training data
model.fit(X_train, y_train)

# Step 9: Predict unseen test data
predictions = model.predict(X_test)

# Step 10: Evaluate model
mae = mean_absolute_error(y_test, predictions)

rmse = mean_squared_error(
    y_test,
    predictions
) ** 0.5

r2 = r2_score(y_test, predictions)

print("\nDUPLICATE-AWARE MODEL EVALUATION")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("MAE:", round(mae, 3))
print("RMSE:", round(rmse, 3))
print("R2 SCORE:", round(r2, 3))

# Step 11: Verify there is no feature-group overlap
train_groups = set(groups.iloc[train_indices])
test_groups = set(groups.iloc[test_indices])

overlap = train_groups.intersection(test_groups)

print("\nDATA LEAKAGE CHECK")

print("Overlapping feature groups:", len(overlap))
