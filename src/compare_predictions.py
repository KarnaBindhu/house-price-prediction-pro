import joblib
import pandas as pd

model = joblib.load("models/house_price_model.pkl")

properties = pd.DataFrame([
    {
        "area": 1200,
        "bhk": 2,
        "property_type": "Apartment",
        "location_clean": "ameenpur"
    },
    {
        "area": 1800,
        "bhk": 3,
        "property_type": "Apartment",
        "location_clean": "kokapet"
    },
    {
        "area": 2400,
        "bhk": 4,
        "property_type": "Apartment",
        "location_clean": "gachibowli"
    },
    {
        "area": 1800,
        "bhk": 3,
        "property_type": "Villa",
        "location_clean": "kokapet"
    },
    {
        "area": 1800,
        "bhk": None,
        "property_type": "Residential Plot",
        "location_clean": "kokapet"
    }
])

properties["predicted_price"] = model.predict(properties)

print("\nPROPERTY PRICE COMPARISON")
print(properties.to_string(index=False))
