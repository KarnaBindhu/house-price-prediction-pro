import pandas as pd

df = pd.read_csv("data/processed/cleaned_houses.csv")

features = [
    "area",
    "bhk",
    "property_type",
    "location_clean"
]

grouped = df.groupby(
    features,
    dropna=False
).agg(
    records=("price", "size"),
    average_price=("price", "mean"),
    minimum_price=("price", "min"),
    maximum_price=("price", "max"),
    price_std=("price", "std")
).reset_index()

grouped["price_range"] = (
    grouped["maximum_price"] - grouped["minimum_price"]
)

different_prices = grouped[
    (grouped["records"] > 1) &
    (grouped["price_range"] > 0)
]

print("\nPRICE VARIATION ANALYSIS")

print("Groups with different prices:", len(different_prices))

print("\nTOP 10 GROUPS WITH HIGHEST PRICE VARIATION")

print(
    different_prices.sort_values(
        "price_range",
        ascending=False
    ).head(10).to_string(index=False)
)
