import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import ExtraTreesRegressor


def load_data():
    df = pd.read_csv("data/processed/cleaned_houses.csv")

    features = ["area", "bhk", "property_type", "location_clean"]

    X = df[features]
    y = df["price"]

    return X, y


def build_model():

    numeric_features = ["area", "bhk"]
    categorical_features = ["property_type", "location_clean"]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features)
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", ExtraTreesRegressor(
            n_estimators=200,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ))
    ])

    model = TransformedTargetRegressor(
        regressor=pipeline,
        func=np.log1p,
        inverse_func=np.expm1
    )

    return model


def train_model():

    X, y = load_data()

    model = build_model()

    model.fit(X, y)

    return model


if __name__ == "__main__":

    model = train_model()

    print("Model training completed successfully!")

    print("Model type:", type(model).__name__)
    print("Training records:", len(load_data()[0]))
