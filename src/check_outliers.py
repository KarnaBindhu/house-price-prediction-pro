import pandas as pd

# Load dataset
df = pd.read_json("data/raw/price.json")

# Sort by price
print("\nTOP 10 MOST EXPENSIVE PROPERTIES")
print(df.nlargest(10, "price")[["bedrooms", "location", "price", "area"]])

# Sort by area
print("\nTOP 10 LARGEST PROPERTIES")
print(df.nlargest(10, "area")[["bedrooms", "location", "price", "area"]])

# Smallest properties
print("\nTOP 10 SMALLEST PROPERTIES")
print(df.nsmallest(10, "area")[["bedrooms", "location", "price", "area"]])
