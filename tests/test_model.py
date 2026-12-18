import numpy as np
import pandas as pd

from src.train_model import load_data, build_model


def test_load_data():

    X, y = load_data()

    assert len(X) == len(y)
    assert len(X) > 0

    expected_features = [
        "area",
        "bhk",
        "property_type",
        "location_clean"
    ]

    assert list(X.columns) == expected_features
    assert y.notna().all()


def test_model_training_and_prediction():

    X, y = load_data()

    # Use a small sample to keep the test fast
    sample = X.sample(n=100, random_state=42)
    target = y.loc[sample.index]

    model = build_model()

    # Train the model
    model.fit(sample, target)

    # Test predictions
    predictions = model.predict(X.iloc[:10])

    assert len(predictions) == 10
    assert np.isfinite(predictions).all()
    assert (predictions > 0).all()


def test_prediction_input():

    X, y = load_data()

    sample = X.sample(n=100, random_state=42)
    target = y.loc[sample.index]

    model = build_model()
    model.fit(sample, target)

    new_property = pd.DataFrame([{
        "area": 1800,
        "bhk": 3,
        "property_type": "Apartment",
        "location_clean": "kokapet"
    }])

    prediction = model.predict(new_property)

    assert len(prediction) == 1
    assert np.isfinite(prediction[0])
    assert prediction[0] > 0
