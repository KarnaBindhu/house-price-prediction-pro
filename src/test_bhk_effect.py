import joblib
import pandas as pd

model = joblib.load("models/house_price_model.pkl")

bhk_values = [1, 2, 3, 4, 5, 6]

properties = pd.DataFrame({
    "area": [1800] * len(bhk_values),
    "bhk": bhk_values,
    "property_type": ["Apartment"] * len(bhk_values),
    "location_clean": ["kokapet"] * len(bhk_values)
})

properties["predicted_price"] = model.predict(properties)

print("\nEFFECT OF BHK ON PREDICTED PRICE")
print(properties.to_string(index=False))
