import pandas as pd

# Load dataset
df = pd.read_json("data/raw/price.json")

# Count property categories
print("\nPROPERTY CATEGORIES")
print(df["bedrooms"].value_counts())

# Count unique locations
print("\nTOTAL UNIQUE LOCATIONS")
print(df["location"].nunique())

# Display most common locations
print("\nTOP 10 LOCATIONS")
print(df["location"].value_counts().head(10))
