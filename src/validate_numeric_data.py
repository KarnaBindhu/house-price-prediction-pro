import pandas as pd

# Load cleaned dataset
df = pd.read_csv("data/processed/cleaned_houses.csv")

# Basic numerical statistics
print("\nPRICE STATISTICS")
print(df["price"].describe())

print("\nAREA STATISTICS")
print(df["area"].describe())

# Check invalid values
print("\nDATA VALIDATION")

print("Zero or negative prices:", (df["price"] <= 0).sum())

print("Zero or negative areas:", (df["area"] <= 0).sum())

print("Missing prices:", df["price"].isnull().sum())

print("Missing areas:", df["area"].isnull().sum())

# Calculate price per area unit for analysis
df["price_per_area"] = df["price"] / df["area"]

print("\nPRICE PER AREA STATISTICS")
print(df["price_per_area"].describe())

# Display unusual records
print("\nTOP 10 HIGHEST PRICE-PER-AREA RECORDS")

print(
    df.nlargest(10, "price_per_area")[
        ["location", "property_type", "price", "area", "price_per_area"]
    ]
)
