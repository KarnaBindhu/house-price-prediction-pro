import joblib
import pandas as pd

model = joblib.load("models/house_price_model.pkl")

areas = [800, 1000, 1200, 1500, 1800, 2000, 2500, 3000]

properties = pd.DataFrame({
    "area": areas,
    "bhk": [3] * len(areas),
    "property_type": ["Apartment"] * len(areas),
    "location_clean": ["kokapet"] * len(areas)
})

properties["predicted_price"] = model.predict(properties)

print("\nEFFECT OF AREA ON PREDICTED PRICE")
print(properties.to_string(index=False))
