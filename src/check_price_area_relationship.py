import pandas as pd

df = pd.read_csv("data/processed/cleaned_houses.csv")

df["price_per_area"] = df["price"] / df["area"]

print("\nPRICE PER UNIT OF AREA")
print(df["price_per_area"].describe().round(3))

print("\nSAMPLE PROPERTY RECORDS")
print(
    df[["area", "bhk", "property_type", "location_clean",
        "price", "price_per_area"]]
    .sample(15, random_state=42)
    .to_string(index=False)
)

print("\nHIGHEST PRICE PER AREA")
print(
    df.nlargest(10, "price_per_area")[
        ["area", "property_type", "location_clean",
         "price", "price_per_area"]
    ].to_string(index=False)
)

print("\nLOWEST PRICE PER AREA")
print(
    df.nsmallest(10, "price_per_area")[
        ["area", "property_type", "location_clean",
         "price", "price_per_area"]
    ].to_string(index=False)
)
