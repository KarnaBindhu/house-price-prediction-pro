import pandas as pd

df = pd.read_csv("data/processed/cleaned_houses.csv")

plots = df[
    df["property_type"] == "Residential Plot"
].copy()

summary = plots.groupby(
    ["location_clean", "area"]
).agg(
    Records=("price", "count"),
    Unique_Prices=("price", "nunique"),
    Minimum_Price=("price", "min"),
    Maximum_Price=("price", "max"),
    Median_Price=("price", "median")
).reset_index()

repeated = summary[summary["Records"] >= 3].copy()

repeated["Price_Range"] = (
    repeated["Maximum_Price"] - repeated["Minimum_Price"]
)

repeated = repeated.sort_values(
    "Price_Range",
    ascending=False
)

print("\nREPEATED PLOT GROUPS WITH DIFFERENT PRICES")
print(repeated.head(20).round(2).to_string(index=False))

print("\nSUMMARY")
print("Total repeated groups:", len(repeated))
print(
    "Groups with different prices:",
    (repeated["Unique_Prices"] > 1).sum()
)
