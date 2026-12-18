import pandas as pd

df = pd.read_csv("data/processed/cleaned_houses.csv")

plots = df[df["property_type"] == "Residential Plot"].copy()

plots["price_per_area"] = plots["price"] / plots["area"]

print("\nPLOT AREA DISTRIBUTION")
print(plots["area"].describe().round(2))

print("\nPLOTS WITH AREA BELOW 300")
small = plots[plots["area"] < 300]

print("Number of records:", len(small))

print(
    small[
        ["area", "location_clean", "price", "price_per_area"]
    ].sort_values("area").to_string(index=False)
)

print("\nPLOTS WITH AREA BELOW 300 BY LOCATION")
print(
    small.groupby("location_clean").agg(
        Records=("area", "count"),
        Median_Area=("area", "median"),
        Median_Price=("price", "median")
    ).sort_values("Records", ascending=False)
)
