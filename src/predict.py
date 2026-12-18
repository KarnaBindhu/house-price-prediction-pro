import joblib
import pandas as pd

# Load the saved model
model = joblib.load("models/house_price_model.pkl")

# Create details of a new property
new_property = pd.DataFrame([{
    "area": 1800,
    "bhk": 3,
    "property_type": "Apartment",
    "location_clean": "kokapet"
}])

# Predict property price
predicted_price = model.predict(new_property)

print("\nHOUSE PRICE PREDICTION")
print("----------------------")
print("Area:", new_property.loc[0, "area"])
print("BHK:", new_property.loc[0, "bhk"])
print("Property type:", new_property.loc[0, "property_type"])
print("Location:", new_property.loc[0, "location_clean"])
print("Predicted price:", round(predicted_price[0], 2))
