import pandas as pd

# Step 1: Load cleaned dataset
df = pd.read_csv("data/processed/cleaned_houses.csv")

# Step 2: Select property features
features = [
    "area",
    "bhk",
    "property_type",
    "location_clean"
]

# Step 3: Group identical feature combinations
grouped = df.groupby(
    features,
    dropna=False
).agg(
    records=("price", "size"),
    unique_prices=("price", "nunique"),
    minimum_price=("price", "min"),
    maximum_price=("price", "max")
).reset_index()

# Step 4: Identify repeated combinations
repeated = grouped[grouped["records"] > 1]

different_prices = repeated[
    repeated["unique_prices"] > 1
]

# Step 5: Display results
print("\nDUPLICATE FEATURE GROUP ANALYSIS")

print("Total dataset records:", len(df))
print("Unique feature combinations:", len(grouped))
print("Repeated feature combinations:", len(repeated))
print("Records belonging to repeated combinations:",
      repeated["records"].sum())

print("\nIDENTICAL FEATURES WITH DIFFERENT PRICES")
print("Number of combinations:", len(different_prices))

print("\nTOP 10 REPEATED FEATURE COMBINATIONS")
print(
    repeated.sort_values(
        "records",
        ascending=False
    ).head(10).to_string(index=False)
)

print("\nEXAMPLES WITH DIFFERENT PRICES")
print(
    different_prices.head(10).to_string(index=False)
)
