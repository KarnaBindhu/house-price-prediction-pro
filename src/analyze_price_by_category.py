import pandas as pd

# Load dataset
df = pd.read_json("data/raw/price.json")

# Group properties by category
category_analysis = df.groupby("bedrooms")["price"].agg(
    ["count", "mean", "median", "min", "max"]
)

# Sort by median price
category_analysis = category_analysis.sort_values(
    by="median", ascending=False
)

print("\nPRICE ANALYSIS BY PROPERTY CATEGORY")
print(category_analysis.round(2))
