import pandas as pd

# Load cleaned dataset
df = pd.read_csv("data/processed/cleaned_houses.csv")

# Calculate price per area
df["price_per_area"] = df["price"] / df["area"]

# Group by property type
analysis = df.groupby("property_type").agg(
    property_count=("price", "count"),
    median_price=("price", "median"),
    average_price=("price", "mean"),
    median_area=("area", "median"),
    median_price_per_area=("price_per_area", "median")
)

# Sort by median price
analysis = analysis.sort_values(
    by="median_price",
    ascending=False
)

print("\nPRICE AND AREA ANALYSIS BY PROPERTY TYPE")

print(analysis.round(3))
