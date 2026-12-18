import joblib
import pandas as pd

model = joblib.load("models/house_price_model.pkl")

locations = [
    "ameenpur",
    "bachupally",
    "gachibowli",
    "kokapet",
    "kondapur",
    "manikonda",
    "nizampet",
    "narsingi",
    "shadnagar",
    "mirkhanpet"
]

properties = pd.DataFrame({
    "area": [1800] * len(locations),
    "bhk": [3] * len(locations),
    "property_type": ["Apartment"] * len(locations),
    "location_clean": locations
})

properties["predicted_price"] = model.predict(properties)

print("\nEFFECT OF LOCATION ON PREDICTED PRICE")
print(
    properties.sort_values(
        "predicted_price",
        ascending=False
    ).to_string(index=False)
)
