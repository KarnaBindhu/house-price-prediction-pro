import pandas as pd

# Load dataset
df = pd.read_json("data/raw/price.json")

# Calculate price per square foot
df["price_per_sqft"] = (df["price"] * 100000) / df["area"]

# Display sample records
print("\nPRICE PER SQFT - FIRST 10 RECORDS")
print(df[["location", "price", "area", "price_per_sqft"]].head(10))

# Statistical summary
print("\nPRICE PER SQFT SUMMARY")
print(df["price_per_sqft"].describe())
