import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from sklearn.dummy import DummyRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Step 1: Load dataset
df = pd.read_csv("data/processed/cleaned_houses.csv")

# Step 2: Select features and target
X = df[
    ["area", "bhk", "property_type", "location_clean"]
]

y = df["price"]

# Step 3: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Step 4: Define features
numerical_features = ["area", "bhk"]

categorical_features = [
    "property_type",
    "location_clean"
]

# Step 5: Create preprocessing pipeline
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

# Step 6: Define models
models = {
    "Dummy Baseline": DummyRegressor(strategy="median"),

    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        min_samples_leaf=2,
        n_jobs=-1
    )
}

# Step 7: Train and evaluate each model
results = []

for name, regressor in models.items():

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor)
        ]
    )

    model.fit(X_train, y_train)

if name == "Random Forest":
    joblib.dump(
        model,
        "models/random_forest.pkl"
    )
    print("Random Forest model saved successfully!")
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)

    rmse = mean_squared_error(
        y_test,
        predictions
    ) ** 0.5

    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

# Step 8: Display comparison
results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON")

print(
    results_df.round(3).to_string(index=False)
)
