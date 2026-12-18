import joblib

from train_model import train_model


# Train the model
model = train_model()

# Save the trained model
joblib.dump(model, "models/house_price_model.pkl")

print("Model saved successfully!")
print("Location: models/house_price_model.pkl")
