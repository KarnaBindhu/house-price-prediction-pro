import pandas as pd

df = pd.read_csv("data/processed/cleaned_houses.csv")

df["price_per_area"] = df["price"] / df["area"]

summary = df.groupby("property_type").agg(
    Records=("price_per_area", "count"),
    Median_Price_Per_Area=("price_per_area", "median"),
    Mean_Price_Per_Area=("price_per_area", "mean"),
    Minimum=("price_per_area", "min"),
    Maximum=("price_per_area", "max")
).round(4)

print("\nPRICE PER AREA BY PROPERTY TYPE")
print(summary.sort_values(
    "Median_Price_Per_Area",
    ascending=False
))
